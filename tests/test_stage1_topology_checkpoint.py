import unittest
import os
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from nerf.stage1_topology_checkpoint import capture_topology, restore_topology
from test_stage1_silhouette import load_methods


class TopologyCheckpointTest(unittest.TestCase):
    def test_trainer_restores_topology_before_optimizer(self):
        class Model(torch.nn.Module):
            def __init__(self, size):
                super().__init__()
                self.vertices = torch.zeros(size, 3)
                self.vertices_offsets = torch.nn.Parameter(torch.full((size, 3), .25))
                self.triangles = torch.tensor([[0, 1, 2]], dtype=torch.int32)
                self.v_cumsum, self.f_cumsum = np.array([0, size]), np.array([0, 1])
                self.triangles_errors, self.triangles_errors_cnt = torch.tensor([3.]), torch.tensor([2.])
                self.parent_face_id, self.cuda_ray = torch.tensor([0]), False
        save, load = load_methods('nerf/utils.py', 'Trainer', ['save_checkpoint', 'load_checkpoint'],
                                  {'torch': torch, 'os': os})
        with tempfile.TemporaryDirectory() as root:
            def make(size):
                model = Model(size)
                tr = SimpleNamespace(model=model, opt=SimpleNamespace(stage=1), device=torch.device('cpu'),
                                     name='ngp_stage1', epoch=1, global_step=3, stats={'checkpoints': []},
                                     ckpt_path=root, ema=None, max_keep_ckpt=2, log=lambda *a, **kw: None,
                                     scaler=torch.cuda.amp.GradScaler(enabled=False))
                tr.optimizer_fn = lambda m: torch.optim.Adam(m.parameters(), lr=.01)
                tr.lr_scheduler_fn = lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda _: 1.)
                tr.optimizer = tr.optimizer_fn(model)
                tr.lr_scheduler = tr.lr_scheduler_fn(tr.optimizer)
                return tr
            first = make(4)
            first.model.vertices_offsets.sum().backward()
            first.optimizer.step()
            save(first, name='snapshot', full=True)
            second = make(3)
            load(second, os.path.join(root, 'snapshot.pth'))
            torch.testing.assert_close(second.model.vertices_offsets, first.model.vertices_offsets)
            self.assertEqual(len(second.model.vertices), 4)
            self.assertIs(second.optimizer.param_groups[0]['params'][0], second.model.vertices_offsets)
            torch.testing.assert_close(second.optimizer.state[second.model.vertices_offsets]['exp_avg'],
                                       first.optimizer.state[first.model.vertices_offsets]['exp_avg'])
            first.opt.stage1_short_compare = True
            first.short_refinement_events = [{'global_step': 1, 'faces_before': 1, 'faces_after': 2}]
            first.short_refinement_seconds = .25
            save(first, name='short_snapshot', full=True)
            short_resumed = make(3)
            short_resumed.opt.stage1_short_compare = True
            load(short_resumed, os.path.join(root, 'short_snapshot.pth'))
            self.assertEqual(short_resumed.short_refinement_events, first.short_refinement_events)
            self.assertEqual(short_resumed.short_refinement_seconds, .25)

    def test_round_trip_and_corruption(self):
        model = SimpleNamespace(vertices=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                                triangles=torch.tensor([[0, 1, 2]], dtype=torch.int32),
                                v_cumsum=np.array([0, 3]), f_cumsum=np.array([0, 1]),
                                triangles_errors=torch.tensor([4.]), triangles_errors_cnt=torch.tensor([2.]),
                                vertices_offsets=torch.nn.Parameter(torch.full((3, 3), .1)),
                                parent_face_id=torch.tensor([5]))
        saved = capture_topology(model)
        target = SimpleNamespace()
        restore_topology(target, saved, model.vertices_offsets, 'cpu')
        torch.testing.assert_close(target.vertices, model.vertices)
        torch.testing.assert_close(target.triangles, model.triangles)
        torch.testing.assert_close(target.triangles_errors, model.triangles_errors)
        self.assertEqual(target.parent_face_id.tolist(), [5])
        self.assertEqual(tuple(target.vertices_offsets.shape), (3, 3))
        saved['triangles'][0, 2] = 9
        with self.assertRaisesRegex(ValueError, 'topology'):
            restore_topology(target, saved, model.vertices_offsets, 'cpu')


if __name__ == '__main__':
    unittest.main()
