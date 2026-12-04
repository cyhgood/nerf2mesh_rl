import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
from nerf.stage0_initialization import sha256_file


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vertices = torch.zeros(3, 3)
        self.vertices_offsets = torch.nn.Parameter(torch.zeros(3, 3))
        self.triangles = torch.tensor([[0, 1, 2]], dtype=torch.int32)
        self.v_cumsum = np.array([0, 3]); self.f_cumsum = np.array([0, 1])
        self.triangles_errors = torch.zeros(1); self.triangles_errors_cnt = torch.zeros(1)
        self.parent_face_id = None


class BootstrapTest(unittest.TestCase):
    def test_same_time_model_mesh_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            stage0 = os.path.join(root, 'stage0.pth'); mesh = os.path.join(root, 'mesh.ply')
            for path in (stage0, mesh):
                with open(path, 'w') as f: f.write('source')
            stage0_hash, mesh_hash = sha256_file(stage0), sha256_file(mesh)
            output = os.path.join(root, 'ppo')
            opt = SimpleNamespace(stage=1, refine_update_method='ppo', refine_multiround=True, refine_rl=True,
                                  refine_mode='local', bound=1, ind_dim=0, gui=False, refine_ppo_bootstrap_steps=3,
                                  refine_experiment_steps=2, stage0_checkpoint=stage0, mesh=mesh,
                                  refine_experiment_output=output, refine_selection_views=[0], refine_evaluation_views=[0],
                                  refine_multiround_resume='', ckpt='scratch', seed=4, refine=True)
            model = Model(); optimizer = torch.optim.Adam(model.parameters(), lr=.1)
            trainer = SimpleNamespace(opt=opt, model=model, optimizer=optimizer, global_step=0,
                                      lr_scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.),
                                      scaler=torch.cuda.amp.GradScaler(enabled=False), log=lambda *a: None)
            dataset = SimpleNamespace(poses=[0], images=torch.ones(1))
            calls = []
            def warmup(tr, data, indices, seed):
                self.assertFalse(tr.opt.refine)
                tr.model.vertices_offsets.data.fill_(.5)
                tr.global_step += len(indices)
            def rollout(tr, train, val, selection, evaluation):
                checkpoint = torch.load(tr.opt.ckpt, map_location='cpu')
                torch.testing.assert_close(checkpoint['stage1_topology']['vertices'], tr.model.vertices)
                torch.testing.assert_close(checkpoint['model']['vertices_offsets'], tr.model.vertices_offsets)
                self.assertEqual(checkpoint['global_step'], 3)
                calls.append(selection)
            with patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=warmup), \
                    patch('nerf.refinement_ppo_bootstrap.run_multiround', side_effect=rollout):
                run_ppo_bootstrap(trainer, dataset, dataset)
            self.assertTrue(opt.refine)
            self.assertEqual(calls, [[0]])
            self.assertEqual(sha256_file(stage0), stage0_hash); self.assertEqual(sha256_file(mesh), mesh_hash)
            bootstrap_path = opt.ckpt
            opt.refine_multiround_resume = bootstrap_path
            opt.refine_experiment_output = os.path.join(root, 'incompatible')
            trainer.fp16 = opt.fp16 = True
            trainer.scaler = torch.amp.GradScaler('cpu', enabled=True)
            with patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=AssertionError('must not train')), \
                    patch('nerf.refinement_ppo_bootstrap.run_multiround', side_effect=AssertionError('must not roll out')):
                with self.assertRaisesRegex(ValueError, 'PPO bootstrap precision/GradScaler mismatch'):
                    run_ppo_bootstrap(trainer, dataset, dataset)
            self.assertFalse(os.path.exists(opt.refine_experiment_output))
            trainer.fp16 = opt.fp16 = False
            trainer.scaler = torch.amp.GradScaler('cpu', enabled=False)
            opt.refine_experiment_output = output
            trajectory = os.path.join(root, 'trajectory.pt')
            torch.save({'config': {'checkpoint': opt.ckpt}, 'scaler': trainer.scaler.state_dict()}, trajectory)
            opt.refine_multiround_resume = trajectory
            with patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=AssertionError('must not warm up again')), \
                    patch('nerf.refinement_ppo_bootstrap.run_multiround', side_effect=rollout):
                run_ppo_bootstrap(trainer, dataset, dataset)
            self.assertEqual(len(calls), 2)
            opt.refine_ppo_bootstrap_steps = 4
            with self.assertRaisesRegex(ValueError, 'warmup differs'):
                run_ppo_bootstrap(trainer, dataset, dataset)
            opt.train_split = 'all'
            with self.assertRaisesRegex(ValueError, 'PPO bootstrap requires'):
                run_ppo_bootstrap(trainer, dataset, dataset)


if __name__ == '__main__': unittest.main()
