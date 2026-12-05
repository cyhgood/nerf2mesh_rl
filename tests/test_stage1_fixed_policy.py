import os
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from meshutils import subdivide_longest_edges
from nerf.refinement_candidates import FEATURE_VERSION
from nerf.refinement_gnn import RankedTextureFacePolicy, RANK_POLICY_VERSION
from nerf.refinement_texture import TEXTURE_FEATURE_VERSION
from nerf.stage1_fixed_policy import FixedStage1Policy
from nerf.refinement_candidates import update_vertex_ema
from test_stage1_silhouette import load_methods


class PolicyTest(unittest.TestCase):
    def test_early_mesh_opt_in_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'trajectory.pt')
            policy = RankedTextureFacePolicy()
            trajectory = {'config': {'policy_type': 'gnn', 'policy_architecture': RANK_POLICY_VERSION,
                          'feature_version': FEATURE_VERSION, 'texture_feature_version': TEXTURE_FEATURE_VERSION,
                          'action_mode': 'categorical', 'checkpoint_sha256': 'a', 'mesh_sha256': 'b',
                          'steps': 1, 'options': {'refine_candidate_mode': 'hybrid'}},
                          'policy': policy.state_dict(),
                          'history': [{'round': 1, 'faces_before': 3, 'global_step': 11}]}
            torch.save(trajectory, path)
            model = self.model()
            strict = FixedStage1Policy(model, path, [0], 2, 2)
            dataset = SimpleNamespace(poses=[0])
            for step in (0, 10):  # Both dimensions are early; then only face count is early.
                with self.assertRaisesRegex(ValueError, 'early mesh'):
                    strict.refine(SimpleNamespace(model=model, global_step=step), dataset)
            trajectory['history'][0]['faces_before'] = 2
            torch.save(trajectory, path)
            strict = FixedStage1Policy(model, path, [0], 2, 2)
            with self.assertRaisesRegex(ValueError, 'early mesh'):
                strict.refine(SimpleNamespace(model=model, global_step=0), dataset)
            trajectory['history'][0]['faces_before'] = 3
            torch.save(trajectory, path)
            enabled = FixedStage1Policy(model, path, [0], 2, 2, allow_early_mesh=True)
            self.assertFalse(enabled.ema['seen'].any())
            face = np.array([0, 1]); pixels = np.ones(2); mask = np.ones(2, dtype=bool)
            observation = (face, pixels, pixels, pixels, (1, 2), pixels, pixels, mask, mask)
            with patch('nerf.stage1_fixed_policy._observe_silhouette', return_value=[observation]):
                record = enabled.refine(SimpleNamespace(model=model, global_step=0), dataset)
            self.assertEqual(record['policy_training_step'], 10)
            self.assertEqual(record['policy_training_faces'], 3)
            self.assertEqual(record['application_step'], 0)
            self.assertEqual(record['application_faces'], 2)
            self.assertTrue(record['early_mesh_experiment'])
            self.assertTrue(record['below_policy_training_range'])
            self.assertGreater(record['candidate_info']['gradient_missing'], 0)
            json.dumps(record, allow_nan=False)
            self.assertFalse(enabled.ema['seen'].any())
            self.assertEqual(record['actual_added_faces'], 2)
            FixedStage1Policy(model, path, [0], 2, 2, enabled.snapshot(), allow_early_mesh=True)
            with self.assertRaisesRegex(ValueError, 'do not match'):
                FixedStage1Policy(model, path, [0], 2, 2, enabled.snapshot())
            with self.assertRaisesRegex(ValueError, 'budgets'):
                FixedStage1Policy(model, path, [0], 0, 2, allow_early_mesh=True)
            broken_mesh = self.model()
            broken_mesh.triangles[0, 2] = 99
            malformed = FixedStage1Policy(broken_mesh, path, [0], 2, 2, allow_early_mesh=True)
            with patch('nerf.stage1_fixed_policy._observe_silhouette', return_value=[observation]):
                with self.assertRaisesRegex(ValueError, 'index out of range'):
                    malformed.refine(SimpleNamespace(model=broken_mesh, global_step=0), dataset)
            trajectory['config']['texture_feature_version'] = 'incompatible'
            torch.save(trajectory, path)
            with self.assertRaisesRegex(ValueError, 'version mismatch'):
                FixedStage1Policy(model, path, [0], 2, 2, allow_early_mesh=True)

    def test_normal_training_updates_unscaled_ema(self):
        train_epoch, = load_methods('nerf/utils.py', 'Trainer', ['train_one_epoch'], {'torch': torch, 'np': np})
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.vertices_offsets = torch.nn.Parameter(torch.ones(2, 3))
                self.other = torch.nn.Parameter(torch.ones(1))
                self.cuda_ray = False
        class FakeScaledAMP:
            def get_scale(self): return 128.
            def is_enabled(self): return True
            def scale(self, loss): return loss * self.get_scale()
            def unscale_(self, optimizer):
                for group in optimizer.param_groups:
                    for param in group['params']:
                        if param.grad is not None:
                            param.grad.div_(self.get_scale())
            def step(self, optimizer): optimizer.step()
            def update(self): pass
        for kind in ('observed', 'observed_scaled', 'missing', 'nonfinite'):
            model = Model()
            state = {'ema': np.zeros(2), 'seen': np.zeros(2, dtype=bool)}
            policy = SimpleNamespace(update_ema=lambda norms, succeeded: update_vertex_ema(state, norms, .9, succeeded))
            opt = SimpleNamespace(stage=1, refine=False, update_extra_interval=16, stage1_full_report=False)
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            scaler = FakeScaledAMP() if kind == 'observed_scaled' else torch.cuda.amp.GradScaler(enabled=False)
            trainer = SimpleNamespace(model=model, fixed_stage1_policy=policy, opt=opt, optimizer=optimizer,
                                      scaler=scaler, global_step=0, epoch=1,
                                      local_rank=1, world_size=1, report_metric_at_train=False, ema=None,
                                      stats={'loss': []}, scheduler_update_every_step=True,
                                      lr_scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.),
                                      post_train_step=lambda: None, log=lambda *args, **kw: None)
            def step(_):
                loss = model.other.sum() if kind == 'missing' else model.vertices_offsets.sum()
                if kind == 'nonfinite':
                    loss = loss * float('nan')
                return None, None, loss
            trainer.train_step = step
            train_epoch(trainer, [None])
            self.assertEqual(state['seen'].tolist(), [kind in ('observed', 'observed_scaled')] * 2)
            if kind in ('observed', 'observed_scaled'):
                np.testing.assert_allclose(state['ema'], np.sqrt(3) * .1, rtol=1e-6)

    def model(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
                self.triangles = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
                self.vertices_offsets = torch.nn.Parameter(torch.zeros_like(self.vertices))
            def refine_and_decimate(self, export_mesh, candidate_order, max_added_faces, decision_fn):
                candidate = np.isin(np.arange(len(self.triangles)), candidate_order)
                v, f, parents, event = subdivide_longest_edges(self.vertices.numpy(), self.triangles.numpy(), candidate,
                                                                 True, candidate_order, max_added_faces, decision_fn)
                self.vertices = torch.tensor(v, dtype=torch.float32)
                self.triangles = torch.tensor(f, dtype=torch.int32)
                self.vertices_offsets = torch.nn.Parameter(torch.zeros_like(self.vertices))
                self.refinement_event = event
                self.parent_face_id = torch.as_tensor(parents)
        return Model()

    def test_fixed_policy_budget_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'trajectory.pt')
            policy = RankedTextureFacePolicy()
            torch.save({'config': {'policy_type': 'gnn', 'policy_architecture': RANK_POLICY_VERSION,
                                   'feature_version': FEATURE_VERSION, 'texture_feature_version': TEXTURE_FEATURE_VERSION,
                                   'action_mode': 'categorical', 'checkpoint_sha256': 'a', 'mesh_sha256': 'b',
                                   'steps': 1, 'options': {'refine_candidate_mode': 'hybrid'}},
                        'policy': policy.state_dict(),
                        'history': [{'round': 1, 'faces_before': 2, 'global_step': 2}]}, path)
            model = self.model()
            controller = FixedStage1Policy(model, path, [0], 2, 2)
            trainer = SimpleNamespace(model=model, global_step=0)
            with self.assertRaisesRegex(ValueError, 'early mesh'):
                controller.refine(trainer, SimpleNamespace(poses=[0]))
            face = np.array([0, 1]); pixels = np.ones(2); mask = np.ones(2, dtype=bool)
            observation = (face, pixels, pixels, pixels, (1, 2), pixels, pixels, mask, mask)
            trainer.global_step = 1
            with patch('nerf.stage1_fixed_policy._observe_silhouette', return_value=[observation]):
                record = controller.refine(trainer, SimpleNamespace(poses=[0]))
            self.assertEqual(record['actual_added_faces'], 2)
            self.assertEqual(record['faces_after'], 4)
            self.assertEqual(len(record['parent_face_id']), 4)
            self.assertEqual(controller.cumulative, 2)
            resumed = FixedStage1Policy(model, path, [0], 2, 2, controller.snapshot())
            self.assertEqual(resumed.cumulative, 2)
            self.assertEqual(len(resumed.ema['ema']), 5)
            old_snapshot = controller.snapshot()
            del old_snapshot['identity']['early_mesh_experiment']
            FixedStage1Policy(model, path, [0], 2, 2, old_snapshot)
            self.assertIsNone(resumed.refine(trainer, SimpleNamespace(poses=[0])))
            with self.assertRaisesRegex(ValueError, 'do not match'):
                FixedStage1Policy(model, path, [0], 1, 2, controller.snapshot())


if __name__ == '__main__':
    unittest.main()
