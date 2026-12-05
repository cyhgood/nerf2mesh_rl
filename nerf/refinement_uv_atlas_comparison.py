"""Rebuild fixed-resolution UV bootstraps and compare with one verified actor."""
import copy
from pathlib import Path
import time

import numpy as np
import torch

from nerf.refinement_experiment import _train_branch
from nerf.refinement_fft import FFT_FEATURE_VERSION, FFT_POLICY_VERSION, detail_versions
from nerf.refinement_multibranch import _save_json, load_trajectory_policy
from nerf.refinement_multiround import _save
from nerf.refinement_rl import file_sha256
from nerf.refinement_uv_evaluation import _live_state, _state_hash, run_uv_comparison
from nerf.refinement_gnn import RankedFFTFacePolicy
from nerf.stage1_topology_checkpoint import capture_topology, restore_topology
from nerf.uv_refinement import initialize_uv_joint, unwrap_initial_uv


def _rl_improvements(report):
    branches = report['branches']
    rl = branches['fft_ppo']['final']['metrics']['overall']
    control = branches['no_refine']['final']['metrics']['overall']
    metrics = ('rgb_error', 'silhouette_error', 'gradient_error', 'psnr', 'ssim', 'lpips_vgg')
    return {key: (None if rl[key] is None or control[key] is None else
                  rl[key] - control[key] if key in ('psnr', 'ssim') else control[key] - rl[key])
            for key in metrics if key in rl}


def run_atlas_comparison(trainer, train_data, val_data, source_checkpoint, *, started_at=None):
    opt, model = trainer.opt, trainer.model
    sizes = opt.refine_uv_atlas_compare
    steps = source_checkpoint.get('bootstrap_steps')
    if len(sizes) != 2 or len(set(sizes)) != 2 or min(sizes) < 2:
        raise ValueError('Atlas comparison requires two distinct fixed sizes of at least 2')
    if not isinstance(steps, int) or steps <= 0 or not len(train_data.poses):
        raise ValueError('Atlas comparison requires an originating bootstrap with a positive warmup step count')
    if trainer.global_step != 0 or getattr(model, 'uv_joint_enabled', False):
        raise ValueError('Atlas comparison requires a pristine Stage 1 model initialized from the original Stage 0')
    started = time.perf_counter() if started_at is None else started_at
    original = {key: getattr(opt, key) for key in ('refine_experiment_output', 'refine_fft_bootstrap',
                                                   'stage1_uv_atlas_size', 'refine')}
    mesh_hash, stage0_hash, actor_source_hash, policy_hash = map(
        file_sha256, (opt.mesh, opt.stage0_checkpoint, opt.refine_fft_bootstrap, opt.refine_multibranch_policy))
    if (source_checkpoint['stage0_sha256'], source_checkpoint['initial_mesh_sha256']) != (stage0_hash, mesh_hash):
        raise ValueError('Atlas comparison Stage 0 or mesh differs from the actor bootstrap provenance')
    # Validate the original checkpoint pair. Generated bootstraps are derived
    # here from the original Stage 0 and mesh and are never used as actor provenance.
    actor = load_trajectory_policy(opt.refine_multibranch_policy, actor_source_hash, mesh_hash)
    if not isinstance(actor, RankedFFTFacePolicy):
        raise ValueError('Atlas comparison requires a version-compatible FFT actor')
    actor_hash = _state_hash(actor.state_dict())
    feature, architecture = (detail_versions(actor.detail_window)[:2] if actor.fft_detail else
                             (FFT_FEATURE_VERSION, FFT_POLICY_VERSION))
    del actor
    root = Path(opt.refine_experiment_output)
    root.mkdir(parents=True, exist_ok=False)
    summary_path = str(root / 'uv_atlas_comparison.json')
    initial_model = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    initial_topology = capture_topology(model)
    initial_scaler = copy.deepcopy(trainer.scaler.state_dict())
    vertices = (model.vertices + model.vertices_offsets.detach()).cpu().numpy()
    uv, faces, _ = unwrap_initial_uv(vertices, model.triangles.cpu().numpy())
    family = {
        'actor_bootstrap_sha256': actor_source_hash, 'policy_checkpoint_sha256': policy_hash,
        'actor_weights_sha256': actor_hash, 'actor_feature_version': feature, 'actor_architecture': architecture,
        'initial_mesh_sha256': mesh_hash, 'stage0_sha256': stage0_hash,
        'initial_geometry_sha256': _state_hash((initial_topology['vertices'], initial_topology['triangles'],
                                                initial_model['vertices_offsets'])),
        'initial_model_sha256': _state_hash(initial_model), 'initial_uv_layout_sha256': _state_hash((uv, faces)),
        'warmup_steps': steps, 'warmup_seed': opt.seed,
        'warmup_indices': np.random.RandomState(opt.seed).choice(len(train_data.poses), steps).tolist(),
    }
    summary = {'atlas_sizes': list(sizes), 'provenance': family, 'resolutions': {},
               'rl_improvement_definition': 'positive means RL improved over no-refine at that resolution',
               'capacity_note': 'estimated texel area scales with atlas width times height; same weights can rank differently'}
    try:
        for size in sizes:
            trial_started = time.perf_counter()
            trial = dict(family, atlas_size=size)
            directory = root / str(size)
            directory.mkdir()
            stage = 'bake'
            try:
                # Drop the previous trial's optimizer references before allocating the next atlas.
                trainer.lr_scheduler = trainer.optimizer = None
                if hasattr(model, 'uv_appearance'):
                    del model.uv_appearance
                model.uv_joint_enabled = False
                restore_topology(model, copy.deepcopy(initial_topology), initial_model['vertices_offsets'], trainer.device)
                model.load_state_dict(initial_model, strict=True)
                trainer.global_step = 0
                trainer.scaler.load_state_dict(initial_scaler)
                opt.refine = False
                opt.stage1_uv_atlas_size = size
                initialization = initialize_uv_joint(model, size, uv_layout=(uv, faces))
                if tuple(model.uv_appearance.base_logits.shape[-2:]) != (size, size):
                    raise RuntimeError('UV bake produced an unexpected atlas size')
                trainer.optimizer = trainer.optimizer_fn(model)
                trainer.lr_scheduler = trainer.lr_scheduler_fn(trainer.optimizer)
                stage = 'warmup'
                if trainer.device.type == 'cuda':
                    torch.cuda.synchronize(trainer.device)
                warmup_started = time.perf_counter()
                _train_branch(trainer, train_data, family['warmup_indices'], opt.seed, reset_optimizer=False)
                if trainer.device.type == 'cuda':
                    torch.cuda.synchronize(trainer.device)
                warmup_seconds = time.perf_counter() - warmup_started
                bootstrap = dict(_live_state(trainer), stage=1, bootstrap_steps=steps,
                                 stage0_checkpoint=opt.stage0_checkpoint, stage0_sha256=stage0_hash,
                                 initial_mesh=opt.mesh, initial_mesh_sha256=mesh_hash,
                                 training_indices=family['warmup_indices'], uv_initialization=initialization,
                                 bootstrap_seconds=warmup_seconds, atlas_comparison=trial)
                bootstrap_path = directory / 'bootstrap_stage1.pt'
                _save(str(bootstrap_path), bootstrap)
                source = torch.load(bootstrap_path, map_location='cpu')
                del bootstrap
                stage = 'comparison'
                opt.refine_fft_bootstrap = str(bootstrap_path)
                opt.refine_experiment_output = str(directory / 'evaluation')
                report = run_uv_comparison(trainer, train_data, val_data, source, atlas_trial=trial)
                del source
                if report['policy_weights_sha256'] != actor_hash:
                    raise RuntimeError('Fixed actor weights changed between atlas trials')
                summary['resolutions'][str(size)] = {
                    'status': 'complete', 'atlas_size': size, 'bootstrap_sha256': report['bootstrap_sha256'],
                    'initial_metrics': report['initial_metrics'], 'final_metrics': {
                        key: value['final']['metrics'] for key, value in report['branches'].items()},
                    'rl_improvement_over_no_refine': _rl_improvements(report),
                    'warmup_training_seconds': warmup_seconds,
                    'branch_training_seconds': {key: value['total_training_seconds']
                                                for key, value in report['branches'].items()},
                    'elapsed_seconds': time.perf_counter() - trial_started,
                    'report': str(directory / 'evaluation' / 'uv_short_evaluation.json'),
                }
            except RuntimeError as error:
                if 'out of memory' in str(error).lower():
                    summary['resolutions'][str(size)] = {
                        'status': 'out_of_memory', 'atlas_size': size, 'stage': stage, 'error': str(error),
                    }
                    summary['elapsed_seconds'] = time.perf_counter() - started
                    _save_json(summary_path, summary)
                    raise RuntimeError('UV {}x{} atlas ran out of memory during {}; see {}'.format(
                        size, size, stage, summary_path)) from error
                raise
            summary['elapsed_seconds'] = time.perf_counter() - started
            _save_json(summary_path, summary)
    finally:
        for key, value in original.items():
            setattr(opt, key, value)
    return summary
