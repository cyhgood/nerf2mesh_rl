"""Warm up one consistent Stage 1 mesh/model before collecting PPO trajectories."""
import copy
import json
import os
import time

import numpy as np
import torch

from nerf.refinement_experiment import _train_branch
from nerf.refinement_multiround import run_multiround, _save
from nerf.stage0_initialization import sha256_file
from nerf.stage1_topology_checkpoint import capture_topology


def _validate_short_initialization(opt):
    """Reject incompatible parameter-only sources before the 1000-step warmup."""
    from nerf.refinement_candidates import FEATURE_VERSION
    from nerf.refinement_gnn import RankedTextureFacePolicy, RANK_POLICY_VERSION
    from nerf.refinement_multibranch import load_trajectory_policy
    from nerf.refinement_ppo import FaceValueGNN
    from nerf.refinement_texture import TEXTURE_FEATURE_VERSION
    actor_path = getattr(opt, 'refine_ppo_init_actor', '')
    if not actor_path and getattr(opt, 'refine_texture_observation', 'sobel') == 'fft':
        if getattr(opt, 'refine_ppo_init_critic', ''):
            raise ValueError('FFT from-scratch run cannot initialize an unrelated critic')
        return
    if not actor_path or not os.path.isfile(actor_path):
        raise ValueError('Short PPO requires an explicit existing actor initialization checkpoint')
    source = torch.load(actor_path, map_location='cpu')
    config = source.get('config', {})
    if not config.get('checkpoint_sha256') or not config.get('mesh_sha256'):
        raise ValueError('Short PPO actor source lacks its training provenance')
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        actor = load_trajectory_policy(actor_path, config['checkpoint_sha256'], config['mesh_sha256'])
        from nerf.refinement_gnn import RankedFFTFacePolicy
        if (getattr(opt, 'refine_texture_observation', 'sobel') == 'fft') != isinstance(actor, RankedFFTFacePolicy):
            raise ValueError('FFT and Sobel actor versions cannot be mixed')
        if isinstance(actor, RankedFFTFacePolicy) and (actor.fft_detail or actor.fft_cutoff != getattr(opt, 'refine_fft_cutoff', .08)):
            raise ValueError('FFT actor initialization observation version or cutoff mismatch')
        if not isinstance(actor, RankedTextureFacePolicy):
            raise ValueError('Short PPO requires a categorical texture GNN actor')
        expected = {'mode': getattr(opt, 'refine_candidate_mode', 'area'),
                    'fraction': getattr(opt, 'refine_candidate_fraction', .5),
                    'min_area': getattr(opt, 'refine_min_face_area', 1e-12),
                    'ema_beta': getattr(opt, 'refine_gradient_ema_beta', .9),
                    'area_fraction': getattr(opt, 'refine_area_fraction', .4),
                    'texture_fraction': getattr(opt, 'refine_texture_fraction', .1),
                    'self_loops': getattr(opt, 'refine_graph_self_loops', False)}
        if (bool(config.get('allow_stop', False)) != bool(getattr(opt, 'refine_rank_stop', False)) or
                bool(getattr(actor, 'stateful_stop', False)) != bool(getattr(opt, 'refine_rank_stop_state', False)) or
                any(actor.candidate_settings[key] != value for key, value in expected.items())):
            raise ValueError('Short PPO actor candidate, graph or stop settings differ from this run')
        critic_path = getattr(opt, 'refine_ppo_init_critic', '')
        if critic_path and getattr(opt, 'refine_ppo_baseline', 'critic') != 'critic':
            raise ValueError('Cannot initialize a critic in leave-one-out mode')
        if critic_path:
            critic_source = torch.load(critic_path, map_location='cpu')
            critic_config = critic_source.get('config', {})
            from nerf.refinement_fft import FFT_FEATURE_VERSION, FFT_POLICY_VERSION
            fft_mode = getattr(opt, 'refine_texture_observation', 'sobel') == 'fft'
            if ('ppo_critic' not in critic_source or 'ppo' not in critic_config or
                    critic_config.get('feature_version') != FEATURE_VERSION or
                    critic_config.get('texture_feature_version') != (FFT_FEATURE_VERSION if fft_mode else TEXTURE_FEATURE_VERSION) or
                    critic_config.get('policy_architecture') != (FFT_POLICY_VERSION if fft_mode else RANK_POLICY_VERSION) or
                    (fft_mode and critic_config.get('fft_config', {}).get('cutoff') != getattr(opt, 'refine_fft_cutoff', .08)) or
                    critic_config['ppo'].get('critic_architecture', 'texture_face_value_gnn_budget_v1') != 'texture_face_value_gnn_budget_v1'):
                raise ValueError('Short PPO critic source has incompatible graph features or architecture')
            try:
                if fft_mode:
                    from nerf.refinement_ppo import FFTFaceValueGNN
                    validator = FFTFaceValueGNN()
                else:
                    validator = FaceValueGNN()
                validator.load_state_dict(critic_source['ppo_critic'], strict=True)
            except RuntimeError as error:
                raise ValueError('Short PPO critic source has incompatible weights') from error
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def run_ppo_bootstrap(trainer, train_data, val_data):
    opt = trainer.opt
    steps = opt.refine_ppo_bootstrap_steps
    if (opt.stage != 1 or opt.refine_update_method != 'ppo' or not opt.refine_multiround or
            not opt.refine_rl or opt.refine_mode != 'local' or opt.bound > 1 or opt.ind_dim != 0 or opt.gui or
            steps < 1 or opt.refine_experiment_steps < 1 or getattr(opt, 'train_split', 'train') != 'train' or
            not opt.stage0_checkpoint or not opt.mesh or
            not opt.refine_experiment_output or not os.path.isfile(opt.stage0_checkpoint) or not os.path.isfile(opt.mesh)):
        raise ValueError('PPO bootstrap requires Stage 1 local categorical PPO, Stage 0 checkpoint, initial mesh, positive warmup and output')
    selection, evaluation = opt.refine_selection_views, opt.refine_evaluation_views
    if (not selection or not evaluation or len(set(selection)) != len(selection) or len(set(evaluation)) != len(evaluation) or
            any(i < 0 or i >= len(train_data.poses) for i in selection) or
            any(i < 0 or i >= len(val_data.poses) for i in evaluation)):
        raise ValueError('PPO bootstrap requires explicit unique train selection and validation evaluation views')
    if train_data.images is None or val_data.images is None:
        raise ValueError('PPO bootstrap requires ground-truth train and validation images')
    if getattr(opt, 'refine_ppo_episodes_per_update', 1) > 1:
        from nerf.refinement_uv_episodes import run_uv_episodes

        return run_uv_episodes(trainer, train_data, val_data, list(selection), list(evaluation))
    output = os.path.abspath(opt.refine_experiment_output)
    if (getattr(opt, 'refine_ppo_init_actor', '') and
            os.path.realpath(opt.refine_ppo_init_actor) == os.path.realpath(os.path.join(output, 'trajectory.pt'))):
        raise ValueError('PPO output trajectory must not overwrite the actor initialization checkpoint')
    if (getattr(opt, 'refine_ppo_init_critic', '') and
            os.path.realpath(opt.refine_ppo_init_critic) == os.path.realpath(os.path.join(output, 'trajectory.pt'))):
        raise ValueError('PPO output trajectory must not overwrite the critic initialization checkpoint')
    short_comparison = getattr(opt, 'stage1_short_compare', False)
    if short_comparison and not opt.refine_multiround_resume:
        protected = ('trajectory.pt', 'bootstrap_stage1.pt', 'short_stage1_report.json')
        if any(os.path.exists(os.path.join(output, name)) for name in protected):
            raise ValueError('Short PPO output already contains experiment files; use a new output directory')
    if short_comparison:
        _validate_short_initialization(opt)
    short_before = 0.
    if opt.refine_multiround_resume:
        saved = torch.load(opt.refine_multiround_resume, map_location='cpu')
        bootstrap_resume = saved.get('stage') == 1 and 'bootstrap_steps' in saved
        reference = opt.refine_multiround_resume if bootstrap_resume else saved.get('config', {}).get('checkpoint')
        if not reference or not os.path.isfile(reference):
            raise ValueError('PPO trajectory bootstrap checkpoint is unavailable')
        bootstrap = torch.load(reference, map_location='cpu')
        expected = {'bootstrap_steps': steps, 'stage0_sha256': sha256_file(opt.stage0_checkpoint),
                    'initial_mesh_sha256': sha256_file(opt.mesh)}
        differences = [key for key, value in expected.items() if bootstrap.get(key) != value]
        if differences:
            raise ValueError('PPO bootstrap source or warmup differs from the resumed trajectory: ' + ', '.join(differences))
        from nerf.refinement_scaler import validate_scaler_compatibility
        validate_scaler_compatibility(trainer, bootstrap, 'PPO bootstrap')
        if not bootstrap_resume:
            validate_scaler_compatibility(trainer, saved, 'PPO trajectory')
        if getattr(opt, 'refine_uv_resume_audit', False):
            trajectory = os.path.join(output, 'trajectory.pt')
            if bootstrap_resume:
                os.makedirs(output, exist_ok=False)
            elif (os.path.realpath(opt.refine_multiround_resume) != os.path.realpath(trajectory) or
                  saved.get('completed') or saved.get('history') or len(saved.get('transitions', [])) != 1 or
                  not os.path.isfile(os.path.join(output, 'audit_round_0001.pt'))):
                raise ValueError('UV audit must resume its own open round-1 trajectory in the same output directory')
        opt.ckpt = reference
        os.makedirs(output, exist_ok=True)
        if bootstrap_resume and os.path.exists(os.path.join(output, 'trajectory.pt')):
            raise ValueError('A PPO trajectory already exists in the output directory; resume it instead of overwriting it from bootstrap')
        if short_comparison:
            short_before = float(saved.get('short_elapsed_seconds', bootstrap.get('bootstrap_seconds', 0.)))
        if bootstrap_resume:
            if getattr(opt, 'stage1_uv_joint', False):
                from nerf.uv_refinement import restore_uv_bootstrap
                restore_uv_bootstrap(trainer, bootstrap, opt.stage1_uv_atlas_size)
            else:
                from nerf.stage1_topology_checkpoint import restore_topology
                if 'uv_state' in bootstrap:
                    raise ValueError('UV bootstrap requires --stage1_uv_joint')
                restore_topology(trainer.model, bootstrap['stage1_topology'], bootstrap['model']['vertices_offsets'], trainer.device)
                trainer.model.load_state_dict(bootstrap['model'], strict=True)
                trainer.optimizer = trainer.optimizer_fn(trainer.model)
                trainer.optimizer.load_state_dict(bootstrap['mesh_optimizer'])
                trainer.lr_scheduler = trainer.lr_scheduler_fn(trainer.optimizer)
                trainer.lr_scheduler.load_state_dict(bootstrap['mesh_scheduler'])
                from nerf.refinement_scaler import restore_scaler
                restore_scaler(trainer, bootstrap, 'PPO bootstrap')
                trainer.global_step = bootstrap['global_step']
            if short_comparison:
                trainer._ppo_bootstrap_vertex_state = bootstrap['vertex_gradient_state']
            opt.refine_multiround_resume = ''
    else:
        if opt.ckpt != 'scratch':
            raise ValueError('New PPO bootstrap requires --ckpt scratch; never combine an unrelated Stage 1 checkpoint and mesh')
        dataset_provenance = None
        if getattr(opt, 'refine_record_dataset_provenance', False):
            from nerf.refinement_uv_sources import dataset_provenance as capture_dataset_provenance
            train_root = os.path.realpath(getattr(train_data, 'root_path', ''))
            val_root = os.path.realpath(getattr(val_data, 'root_path', ''))
            if not getattr(opt, 'stage1_uv_joint', False) or train_root != os.path.realpath(opt.path) or val_root != train_root:
                raise ValueError('Dataset provenance requires joint UV and matching train/val dataset roots')
            dataset_provenance = capture_dataset_provenance(opt, train_root)
            if getattr(trainer, '_dataset_provenance_on_load', None) != dataset_provenance:
                raise ValueError('Dataset provenance was not captured consistently before and after data loading')
            assets_on_load = {'stage0_sha256': sha256_file(opt.stage0_checkpoint), 'initial_mesh_sha256': sha256_file(opt.mesh)}
            if getattr(trainer, '_asset_provenance_on_load', None) != assets_on_load:
                raise ValueError('Stage 0 and mesh provenance was not captured consistently during model loading')
        os.makedirs(output, exist_ok=False)
        if short_comparison:
            from nerf.stage1_short_comparison import training_indices
            indices = training_indices(opt.seed, len(train_data.poses), 0, steps)
            trainer._ppo_bootstrap_vertex_state = {'ema': np.zeros(len(trainer.model.vertices), dtype=np.float64),
                                                   'seen': np.zeros(len(trainer.model.vertices), dtype=bool)}
        else:
            indices = np.random.RandomState(opt.seed).choice(len(train_data.poses), steps).tolist()
        if short_comparison and getattr(opt, 'mark_untrained', False):
            trainer.model.mark_untrained_grid(train_data)
        started = time.perf_counter()
        before = opt.refine
        try:
            opt.refine = False
            if short_comparison:
                _train_branch(trainer, train_data, indices, opt.seed, trainer._ppo_bootstrap_vertex_state,
                              getattr(opt, 'refine_gradient_ema_beta', .9))
            elif getattr(opt, 'stage1_uv_joint', False):
                _train_branch(trainer, train_data, indices, opt.seed, reset_optimizer=False)
            else:
                _train_branch(trainer, train_data, indices, opt.seed)
        finally:
            opt.refine = before
        if dataset_provenance is not None and capture_dataset_provenance(opt, train_root) != dataset_provenance:
            raise ValueError('Train/validation dataset files changed during bootstrap warmup')
        if dataset_provenance is not None and ({'stage0_sha256': sha256_file(opt.stage0_checkpoint),
                                                'initial_mesh_sha256': sha256_file(opt.mesh)} != assets_on_load):
            raise ValueError('Stage 0 checkpoint or initial mesh changed during bootstrap warmup')
        topology = capture_topology(trainer.model)
        bootstrap = {'stage': 1, 'model': copy.deepcopy(trainer.model.state_dict()), 'stage1_topology': topology,
                     'global_step': trainer.global_step, 'bootstrap_steps': steps, 'training_indices': indices,
                     'stage0_checkpoint': os.path.abspath(opt.stage0_checkpoint), 'stage0_sha256': sha256_file(opt.stage0_checkpoint),
                     'initial_mesh': os.path.abspath(opt.mesh), 'initial_mesh_sha256': sha256_file(opt.mesh),
                     'mesh_optimizer': trainer.optimizer.state_dict(), 'mesh_scheduler': trainer.lr_scheduler.state_dict(),
                     'scaler': trainer.scaler.state_dict(), 'bootstrap_seconds': time.perf_counter() - started}
        from nerf.refinement_scaler import precision_info
        bootstrap['precision'] = precision_info(trainer)
        if dataset_provenance is not None:
            bootstrap['dataset_provenance'] = dataset_provenance
        if getattr(opt, 'stage1_uv_joint', False):
            from nerf.uv_refinement import capture_uv_state
            bootstrap['uv_state'] = capture_uv_state(trainer.model)
            bootstrap['uv_initialization'] = trainer.uv_joint_initialization
        if short_comparison:
            bootstrap['vertex_gradient_state'] = trainer._ppo_bootstrap_vertex_state
            short_before = bootstrap['bootstrap_seconds']
        opt.ckpt = os.path.join(output, 'bootstrap_stage1.pt')
        _save(opt.ckpt, bootstrap)
        trainer.log('[INFO] PPO bootstrap saved matching model, offsets and topology at step {}'.format(trainer.global_step))
    if not short_comparison:
        run_multiround(trainer, train_data, val_data, list(selection), list(evaluation))
        return
    trainer._short_seconds_before = short_before
    trainer._short_start = time.perf_counter()
    trajectory_path = os.path.join(output, 'trajectory.pt')
    while True:
        opt.refine = True
        run_multiround(trainer, train_data, val_data, list(selection), list(evaluation))
        state = torch.load(trajectory_path, map_location='cpu')
        completed_rounds = len(state['history']) + len(state['transitions'])
        if state['completed'] and completed_rounds == 8:
            break
        if completed_rounds > 8 or trainer.global_step >= 6000:
            raise ValueError('Short PPO trajectory exceeds the requested schedule')
        opt.refine_multiround_resume = trajectory_path
    if trainer.global_step != 6000:
        raise ValueError('Short PPO did not reach exactly 6000 steps')
    training_seconds = trainer._short_seconds_before + time.perf_counter() - trainer._short_start
    from nerf.utils import PSNRMeter, SSIMMeter, LPIPSMeter
    from nerf.stage1_short_comparison import INSPIRATION
    trainer.metrics = [PSNRMeter(), SSIMMeter(), LPIPSMeter(device=trainer.device)]
    trainer.evaluate(val_data.dataloader())
    records = state['history'] + state['transitions']
    from nerf.stage1_short_comparison import REFINEMENT_STEPS, TOTAL_BUDGET, PER_ROUND_BUDGET
    if ([item['refinement_step'] for item in records] != list(REFINEMENT_STEPS) or
            any(item['event']['added_faces'] > PER_ROUND_BUDGET for item in records) or
            sum(item['event']['added_faces'] for item in records) > TOTAL_BUDGET):
        raise ValueError('Short PPO refinement history does not match the schedule and budgets')
    if len(state['ppo_history']) != 4 or any(len(item['epochs']) != 2 and not
            (item['batch'].get('update_skipped_reason') == 'fewer_than_two_valid_decisions' and not item['epochs'])
            for item in state['ppo_history']):
        raise ValueError('Short PPO did not complete four batches with two update epochs each')
    refinement_seconds = sum(float(item.get('selection_seconds') or 0.) for item in records)
    policy_seconds = refinement_seconds + sum(float(item.get('update_seconds') or 0.) for item in state['ppo_history'])
    report = {'method': 'ppo', 'description': INSPIRATION,
              'ppo_baseline': state['config']['ppo'].get('baseline_mode', 'critic'),
              'baseline_note': 'Leave-one-out mode is inspired by methods without learned value prediction; it does not reproduce the LeGS advantage calculation and is not guaranteed unbiased for coupled sequential actions.', 'training_steps': trainer.global_step,
              'stage0_checkpoint': os.path.abspath(opt.stage0_checkpoint), 'stage0_sha256': sha256_file(opt.stage0_checkpoint),
              'initial_mesh': os.path.abspath(opt.mesh), 'initial_mesh_sha256': sha256_file(opt.mesh),
              'checkpoint': trajectory_path, 'bootstrap_checkpoint': opt.ckpt,
              'validation_image_count': len(val_data.poses), 'validation_metrics': trainer.last_evaluation_metrics,
              'metric_definition': 'mean per-image PSNR, torchmetrics SSIM and VGG LPIPS; white background; validation split',
              'faces': len(trainer.model.triangles), 'vertices': len(trainer.model.vertices),
              'training_seconds': training_seconds,
              'policy_seconds': policy_seconds, 'refinement_seconds': refinement_seconds,
              'policy_timing_definition': 'training-view selection, graph, topology and PPO replay/update; excludes reward and validation rendering',
              'refinement_events': [{'global_step': item['refinement_step'], 'faces_before': item['faces_before'],
                                     'faces_after': item['faces_after'], 'actual_added_faces': item['event']['added_faces'],
                                     'requested_count': len(item['event']['requested_faces']),
                                     'selection_seconds': item['selection_seconds']} for item in records],
              'ppo_batches': state['ppo_history'], 'configuration': vars(opt),
              'ppo_trajectory_rounds': len(records),
              'ppo_batch_count': len(state['ppo_history']),
              'ppo_actual_epoch_count': sum(len(item['epochs']) for item in state['ppo_history']),
              'ppo_batches_with_actor_samples': sum(item['batch']['valid_actor_samples'] > 0 for item in state['ppo_history']),
              'texture_observation': {'feature_version': state['config'].get('texture_feature_version'),
                                      'definition': state['config'].get('texture_definition'),
                                      'fft_config': state['config'].get('fft_config'),
                                      'reward_version': state['config'].get('reward_version'),
                                      'note': 'FFT is a training-view mesh-face observation; image-gradient evaluation is reporting only'},
              'policy_initialization': state['config']['ppo'],
              'policy_initialization_mode': 'actor and optional critic weights only; new mesh, mesh optimizer and PPO optimizer',
              'training_sample_order': 'shared seeded 6000-index sequence'}
    with open(os.path.join(output, 'short_stage1_report.json'), 'w') as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
    trainer.log('[INFO] Short PPO comparison completed on validation; test split was not used')
