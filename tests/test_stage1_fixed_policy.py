import os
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


class PolicyTest(unittest.TestCase):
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
            self.assertIsNone(resumed.refine(trainer, SimpleNamespace(poses=[0])))
            with self.assertRaisesRegex(ValueError, 'do not match'):
                FixedStage1Policy(model, path, [0], 1, 2, controller.snapshot())


if __name__ == '__main__':
    unittest.main()
