"""Warm up one consistent Stage 1 mesh/model before collecting PPO trajectories."""
import copy
import os

import numpy as np
import torch

from nerf.refinement_experiment import _train_branch
from nerf.refinement_multiround import run_multiround, _save
from nerf.stage0_initialization import sha256_file
from nerf.stage1_topology_checkpoint import capture_topology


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
    output = os.path.abspath(opt.refine_experiment_output)
    if (getattr(opt, 'refine_ppo_init_actor', '') and
            os.path.realpath(opt.refine_ppo_init_actor) == os.path.realpath(os.path.join(output, 'trajectory.pt'))):
        raise ValueError('PPO output trajectory must not overwrite the actor initialization checkpoint')
    if opt.refine_multiround_resume:
        saved = torch.load(opt.refine_multiround_resume, map_location='cpu')
        reference = saved.get('config', {}).get('checkpoint')
        if not reference or not os.path.isfile(reference):
            raise ValueError('PPO trajectory bootstrap checkpoint is unavailable')
        bootstrap = torch.load(reference, map_location='cpu')
        if (bootstrap.get('bootstrap_steps') != steps or bootstrap.get('stage0_sha256') != sha256_file(opt.stage0_checkpoint) or
                bootstrap.get('initial_mesh_sha256') != sha256_file(opt.mesh)):
            raise ValueError('PPO bootstrap source or warmup differs from the resumed trajectory')
        opt.ckpt = reference
        os.makedirs(output, exist_ok=True)
    else:
        if opt.ckpt != 'scratch':
            raise ValueError('New PPO bootstrap requires --ckpt scratch; never combine an unrelated Stage 1 checkpoint and mesh')
        os.makedirs(output, exist_ok=False)
        indices = np.random.RandomState(opt.seed).choice(len(train_data.poses), steps).tolist()
        before = opt.refine
        try:
            opt.refine = False
            _train_branch(trainer, train_data, indices, opt.seed)
        finally:
            opt.refine = before
        topology = capture_topology(trainer.model)
        bootstrap = {'stage': 1, 'model': copy.deepcopy(trainer.model.state_dict()), 'stage1_topology': topology,
                     'global_step': trainer.global_step, 'bootstrap_steps': steps, 'training_indices': indices,
                     'stage0_checkpoint': os.path.abspath(opt.stage0_checkpoint), 'stage0_sha256': sha256_file(opt.stage0_checkpoint),
                     'initial_mesh': os.path.abspath(opt.mesh), 'initial_mesh_sha256': sha256_file(opt.mesh),
                     'mesh_optimizer': trainer.optimizer.state_dict(), 'mesh_scheduler': trainer.lr_scheduler.state_dict(),
                     'scaler': trainer.scaler.state_dict()}
        opt.ckpt = os.path.join(output, 'bootstrap_stage1.pt')
        _save(opt.ckpt, bootstrap)
        trainer.log('[INFO] PPO bootstrap saved matching model, offsets and topology at step {}'.format(trainer.global_step))
    run_multiround(trainer, train_data, val_data, list(selection), list(evaluation))
