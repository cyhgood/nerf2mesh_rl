"""Prepare an FFT policy comparison from its exact Stage 1 bootstrap."""
import copy
import json
import os
import numpy as np
import torch

from nerf.refinement_rl import file_sha256
from nerf.refinement_fft import (FFT_FEATURE_VERSION, FFT_POLICY_VERSION, FFT_REWARD_VERSION,
                                 FFT_CHECKPOINT_FEATURES, FFT_DETAIL_WINDOWS)
from nerf.stage1_topology_checkpoint import restore_topology

# Model/optimizer/loss settings must be reconstructed before Trainer is created.
COPIED_OPTIONS = ('iters', 'lr', 'lr_vert', 'pos_gradient_boost', 'fp16', 'preload',
                  'bound', 'scale', 'offset', 'contract', 'downscale', 'ssaa', 'color_space',
                  'background', 'ind_dim', 'ind_num', 'grid_size', 'enable_offset_nerf_grad',
                  'trainable_density_grid', 'random_image_batch', 'mark_untrained', 'adaptive_num_rays',
                  'mesh_visibility_culling', 'lambda_sil', 'lambda_image_grad', 'lambda_texture_weighted_grad',
                  'texture_gradient_gain', 'texture_gradient_weight_cap', 'lambda_lap', 'lambda_normal',
                  'lambda_edgelen', 'lambda_offsets', 'lambda_tv', 'lambda_lpips', 'lambda_stage1_depth',
                  'stage1_depth_manifest', 'wo_smooth', 'diffuse_step')


def prepare_options(opt):
    if not os.path.isfile(opt.refine_fft_bootstrap) or not os.path.isfile(opt.refine_multibranch_policy):
        raise ValueError('FFT evaluation requires existing bootstrap and trajectory files')
    checkpoint = torch.load(opt.refine_fft_bootstrap, map_location='cpu')
    trajectory = torch.load(opt.refine_multibranch_policy, map_location='cpu')
    if getattr(opt, 'refine_uv_episode_compare', False):
        from nerf.refinement_uv_episodes import EPISODE_VERSION
        from nerf.uv_refinement import validate_uv_checkpoint
        from pathlib import Path
        config = trajectory.get('config', {})
        registry = config.get('source_registry') or {}
        matches = [s for s in registry.get('sources', []) if Path(s['bootstrap']).resolve() == Path(opt.refine_fft_bootstrap).resolve()]
        if trajectory.get('version') != EPISODE_VERSION or len(matches) != 1:
            raise ValueError('Episode checkpoint does not identify the selected bootstrap')
        source = matches[0]
        for field, digest in (('bootstrap', 'bootstrap_sha256'), ('mesh', 'mesh_sha256'), ('stage0_checkpoint', 'stage0_sha256')):
            if file_sha256(source[field]) != source[digest]:
                raise ValueError('Episode source hash mismatch: ' + field)
        if os.path.realpath(opt.path) != source['dataset']:
            raise ValueError('Evaluation dataset does not match selected source')
        settings = config.get('options', {})
        for key in COPIED_OPTIONS:
            if key in settings:
                setattr(opt, key, copy.deepcopy(settings[key]))
        for key, value in source['dataset_provenance']['settings'].items():
            setattr(opt, key, copy.deepcopy(value))
        opt.refine_ppo_bootstrap_steps = settings['refine_ppo_bootstrap_steps']
        opt.stage1_uv_atlas_size = settings['stage1_uv_atlas_size']
        validate_uv_checkpoint(checkpoint, opt.stage1_uv_atlas_size)
        opt.stage1_uv_joint = True
        opt.mesh, opt.stage0_checkpoint = source['mesh'], source['stage0_checkpoint']
        opt.seed = int(settings['seed'])
        opt.ckpt, opt.stage, opt.train_split, opt.refine_mode = 'scratch', 1, 'train', 'local'
        opt.refine, opt.refine_multibranch_eval = True, True
        opt.refine_multibranch_policy_mode = 'rank'
        opt.refine_gradient_ema_warmup_steps = 0
        if opt.refine_selection_views is None:
            opt.refine_selection_views = list(source['selection_views'])
        if opt.refine_evaluation_views is None:
            opt.refine_evaluation_views = list(source['evaluation_views'])
        return checkpoint
    config = trajectory.get('config', {})
    uv_mode = getattr(opt, 'refine_uv_short_eval', False)
    versions = (config.get('policy_architecture'), config.get('texture_feature_version'))
    supported = set(FFT_CHECKPOINT_FEATURES.items()) if uv_mode else {(FFT_POLICY_VERSION, FFT_FEATURE_VERSION)}
    if (versions not in supported or config.get('reward_version') != FFT_REWARD_VERSION or
            config.get('action_mode') != 'categorical' or
            config.get('fft_config', {}).get('detail_window', 'same_face') != FFT_DETAIL_WINDOWS.get(versions[0], 'same_face')):
        raise ValueError('FFT trajectory architecture, observation or reward version mismatch')
    if file_sha256(opt.refine_fft_bootstrap) != config.get('checkpoint_sha256'):
        raise ValueError('Bootstrap hash does not match FFT policy training origin')
    mesh = config.get('mesh'); stage0 = checkpoint.get('stage0_checkpoint')
    if (not mesh or not os.path.isfile(mesh) or file_sha256(mesh) != config.get('mesh_sha256') or
            not stage0 or not os.path.isfile(stage0) or file_sha256(stage0) != checkpoint.get('stage0_sha256') or
            file_sha256(mesh) != checkpoint.get('initial_mesh_sha256')):
        raise ValueError('Original Stage 0 checkpoint or mesh path/hash does not match bootstrap')
    if checkpoint.get('stage') != 1 or any(k not in checkpoint for k in
            ('stage1_topology', 'model', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'global_step')):
        raise ValueError('Bootstrap lacks consistent model, topology, optimizer, scheduler or scaler')
    if uv_mode:
        from nerf.uv_refinement import UV_STATE_VERSION, _mesh_fingerprint, validate_uv_checkpoint
        uv_config = config.get('uv_joint', {})
        if (uv_config.get('version') != UV_STATE_VERSION or
                checkpoint.get('uv_state', {}).get('version') != UV_STATE_VERSION or
                trajectory.get('uv_state', {}).get('version') != UV_STATE_VERSION or
                not isinstance(uv_config.get('atlas_size'), int) or uv_config['atlas_size'] < 2):
            raise ValueError('Evaluation requires matching UV bootstrap and FFT PPO trajectory versions')
        if not trajectory.get('completed') or not config.get('ppo') or config.get('policy_objective') != 'categorical_ppo_face_lineage_v1':
            raise ValueError('Evaluation requires a completed FFT PPO trajectory')
        opt.stage1_uv_atlas_size = uv_config['atlas_size']
        validate_uv_checkpoint(checkpoint, opt.stage1_uv_atlas_size)
        validate_uv_checkpoint(trajectory, opt.stage1_uv_atlas_size)
        for source, topology in ((checkpoint, checkpoint['stage1_topology']), (trajectory, trajectory)):
            if (any(key not in topology for key in ('vertices', 'triangles')) or
                    source['uv_state']['mesh_sha256'] != _mesh_fingerprint(topology['vertices'], topology['triangles'])):
                raise ValueError('UV checkpoint geometry fingerprint mismatch')
    elif 'uv_state' in checkpoint or 'uv_joint' in config:
        raise ValueError('Use --refine_uv_short_eval for a UV bootstrap and trajectory')
    settings = config.get('options', {})
    if settings.get('path') and os.path.realpath(opt.path) != os.path.realpath(settings['path']):
        raise ValueError('Evaluation dataset path does not match policy training configuration')
    if settings.get('train_split', 'train') != 'train':
        raise ValueError('FFT evaluation selection requires the training split')
    if settings.get('refine_candidate_mode', 'area') != 'area' or settings.get('refine_candidate_fraction', .5) != .5:
        raise ValueError('FFT policy requires area 50% candidate rule')
    if len(config.get('weights', [])) < 4 or config['weights'][3] != 0:
        raise ValueError('FFT trajectory must use zero gradient reward')
    for key in COPIED_OPTIONS:
        if key in settings:
            setattr(opt, key, copy.deepcopy(settings[key]))
    if getattr(opt, 'lambda_image_grad', 0) != 0 or getattr(opt, 'lambda_texture_weighted_grad', 0) != 0:
        raise ValueError('FFT evaluation requires zero image-gradient optimization losses')
    if uv_mode:
        trained_format = settings.get('data_format', 'nerf')
        if opt.data_format != trained_format:
            raise ValueError('Evaluation data format must match the policy training configuration')
        if opt.bound > 1 or opt.ind_dim != 0 or opt.contract:
            raise ValueError('UV evaluation requires the bounded single-cascade model without individual codes')
        opt.stage1_uv_joint = True
        opt.refine_experiment_steps = opt.refine_experiment_steps or 100
        opt.refine_face_budget = opt.refine_face_budget or 750
    opt.seed = int(config['seed'])
    opt.ckpt = 'scratch'
    opt.stage = 1; opt.train_split = 'train'; opt.stage1_short_compare = False
    opt.stage0_checkpoint = stage0; opt.mesh = mesh
    opt.refine_mode = 'local'; opt.refine = True
    opt.refine_multiround_sil_weight, opt.refine_multiround_rgb_weight, opt.refine_multiround_face_cost, opt.refine_multiround_grad_weight = config['weights'][:4]
    if getattr(opt, 'refine_face_gradient_diagnostics', False):
        raise ValueError('FFT comparison does not support selection-view Sobel gradient diagnostics')
    opt.refine_multibranch_eval = True; opt.refine_multibranch_policy_mode = 'rank'
    opt.refine_gradient_ema_warmup_steps = 0
    selection_default = opt.refine_selection_views is None
    evaluation_default = opt.refine_evaluation_views is None
    if opt.refine_selection_views is None:
        opt.refine_selection_views = list(config['selection_views'])
    if opt.refine_evaluation_views is None:
        opt.refine_evaluation_views = list(config['evaluation_views'])
    reference_dir = getattr(opt, 'refine_fft_no_refine_reference', '')
    if reference_dir:
        reference_file = os.path.join(reference_dir, 'multibranch_comparison.json')
        mask_file = os.path.join(reference_dir, 'evaluation_gradient_masks.npz')
        if not os.path.isfile(reference_file) or not os.path.isfile(mask_file):
            raise ValueError('Reference comparison JSON and gradient mask file are required')
        with open(reference_file) as f:
            reference = json.load(f)
        if selection_default:
            opt.refine_selection_views = reference.get('selection_views')
        if evaluation_default:
            opt.refine_evaluation_views = reference.get('evaluation_views')
        if (reference.get('checkpoint_sha256') != file_sha256(opt.refine_fft_bootstrap) or
                reference.get('mesh_sha256') != file_sha256(mesh) or
                reference.get('policy_checkpoint_sha256') != file_sha256(opt.refine_multibranch_policy)):
            raise ValueError('Reference comparison has different bootstrap, mesh or policy hashes')
        if (reference.get('selection_dataset') != 'train' or reference.get('evaluation_dataset') != 'validation' or
                reference.get('selection_views') != opt.refine_selection_views or
                reference.get('evaluation_views') != opt.refine_evaluation_views or
                reference.get('rounds') != opt.refine_multibranch_rounds or
                reference.get('optimization_steps') != opt.refine_experiment_steps or
                reference.get('per_round_budget') != opt.refine_face_budget):
            raise ValueError('Reference comparison views, schedule or budget differ')
        if (len(reference.get('training_indices', [])) != opt.refine_multibranch_rounds or
                len(reference.get('training_seeds', [])) != opt.refine_multibranch_rounds or
                any(len(x) != opt.refine_experiment_steps for x in reference['training_indices'])):
            raise ValueError('Reference training sample sequence or seed history is missing')
        opt._fft_no_refine_reference = reference
        opt._fft_no_refine_reference_file = os.path.abspath(reference_file)
        opt._fft_no_refine_reference_mask = os.path.abspath(mask_file)
    return checkpoint


def validate_optimizer_shapes(optimizer):
    for parameter, state in optimizer.state.items():
        for name, value in state.items():
            if name != 'step' and torch.is_tensor(value) and value.ndim > 0 and value.shape != parameter.shape:
                raise ValueError('Bootstrap optimizer state {} shape does not match its parameter'.format(name))


def run_fft_comparison(trainer, train_data, val_data, checkpoint):
    from nerf.refinement_multibranch import run_multibranch
    opt = trainer.opt
    if train_data.images is None or val_data.images is None:
        raise ValueError('FFT comparison requires training and validation ground truth')
    if opt.refine_face_budget < 1 or opt.refine_experiment_steps < 1 or opt.refine_multibranch_rounds < 1:
        raise ValueError('FFT evaluation requires positive budget, optimization steps and rounds')
    if not opt.refine_experiment_output or os.path.exists(opt.refine_experiment_output):
        raise ValueError('FFT comparison output must be a new directory')
    model = trainer.model
    reference = getattr(opt, '_fft_no_refine_reference', None)
    if reference is not None and (reference.get('initial_global_step') != int(checkpoint['global_step']) or
                                  reference.get('initial_faces') != len(checkpoint['stage1_topology']['triangles'])):
        raise ValueError('Reference starting global step or face count differs from bootstrap')
    topology = checkpoint['stage1_topology']
    if 'vertices_offsets' not in checkpoint['model']:
        raise ValueError('Bootstrap is missing vertex offsets')
    restore_topology(model, topology, checkpoint['model']['vertices_offsets'], trainer.device)
    model.load_state_dict(checkpoint['model'], strict=True)
    trainer.optimizer = trainer.optimizer_fn(model)
    trainer.optimizer.load_state_dict(checkpoint['mesh_optimizer'])
    validate_optimizer_shapes(trainer.optimizer)
    trainer.lr_scheduler = trainer.lr_scheduler_fn(trainer.optimizer)
    trainer.lr_scheduler.load_state_dict(checkpoint['mesh_scheduler'])
    trainer.scaler.load_state_dict(checkpoint['scaler'])
    trainer.global_step = int(checkpoint['global_step'])
    ema = checkpoint.get('vertex_gradient_state')
    trainer._fft_bootstrap_ema_method = 'restored bootstrap vertex_gradient_state'
    if ema is None:
        trainer._fft_bootstrap_ema_method = 'zeros with unseen mask; bootstrap contains no vertex_gradient_state'
        ema = {'ema': np.zeros(len(model.vertices)), 'seen': np.zeros(len(model.vertices), dtype=bool)}
        trainer.log('[INFO] bootstrap has no vertex EMA: initialize zeros with unseen mask')
    ema = {'ema': np.asarray(ema['ema'], dtype=np.float64).copy(), 'seen': np.asarray(ema['seen'], dtype=bool).copy()}
    if (ema['ema'].shape != (len(model.vertices),) or ema['seen'].shape != (len(model.vertices),) or
            not np.isfinite(ema['ema']).all()):
        raise ValueError('Bootstrap vertex EMA does not match its mesh')
    trainer._fft_bootstrap_ema = ema
    trainer._fft_bootstrap_optimizer = copy.deepcopy(checkpoint['mesh_optimizer'])
    trainer._fft_bootstrap_scheduler = copy.deepcopy(checkpoint['mesh_scheduler'])
    opt.ckpt = os.path.abspath(opt.refine_fft_bootstrap)
    os.mkdir(opt.refine_experiment_output)
    run_multibranch(trainer, train_data, val_data, list(opt.refine_selection_views), list(opt.refine_evaluation_views),
                    copy.deepcopy(model.state_dict()), model.vertices.clone(), model.triangles.clone(),
                    model.v_cumsum.copy(), model.f_cumsum.copy(), copy.deepcopy(trainer.scaler.state_dict()), trainer.global_step)
