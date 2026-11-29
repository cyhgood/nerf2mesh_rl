import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from meshutils import subdivide_longest_edges
from nerf.refinement_candidates import FEATURE_VERSION
from nerf.refinement_gnn import RankedTextureFacePolicy, RANK_POLICY_VERSION
from nerf.refinement_multiround import _observe_silhouette
from nerf.refinement_texture import TEXTURE_FEATURE_VERSION
from nerf.stage1_fixed_policy import FixedStage1Policy
from test_stage1_silhouette import load_methods


class Raster:
    def rasterize(self, ctx, vertices, triangles, shape):
        view = int(vertices[0, 0, 0].item() > 5)
        rast = torch.ones(1, *shape, 4)
        rast[..., -1] = view + 1
        return rast, None
    def interpolate(self, attr, rast, triangles):
        return torch.ones(1, *rast.shape[1:3], attr.shape[-1]), None
    def antialias(self, value, rast, vertices, triangles, **kwargs):
        return value * (.25 if rast[0, 0, 0, -1] == 1 else .75)


def resize(value, size, mag='bilinear', min='bilinear'):
    mode = mag if size[0] >= value.shape[0] else min
    return F.interpolate(value.permute(2, 0, 1)[None], size=size, mode=mode)[0].permute(1, 2, 0)


class ObservationChainTest(unittest.TestCase):
    def test_first_training_refinement_real_observation_chain(self):
        render, = load_methods('nerf/renderer.py', 'NeRFRenderer', ['render_stage1'],
                               {'torch': torch, 'F': F, 'dr': Raster(), 'scale_img_hwc': resize,
                                'scale_img_hw': lambda value, size, **kw: F.interpolate(value[None, None], size=size, mode='nearest')[0, 0]})
        eval_step, = load_methods('nerf/utils.py', 'Trainer', ['eval_step'], {'torch': torch})
        train_epoch, = load_methods('nerf/utils.py', 'Trainer', ['train_one_epoch'], {'torch': torch, 'np': np, 'os': os})
        class Model(torch.nn.Module):
            def __init__(self, opt):
                super().__init__()
                self.opt = opt
                self.vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
                self.triangles = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
                self.vertices_offsets = torch.nn.Parameter(torch.zeros_like(self.vertices))
                self.individual_dim = 0; self.glctx = None; self.cuda_ray = False
            def rgb(self, xyz, dirs, code, shading):
                return torch.full_like(xyz, .3), None
            def render_stage1(self, *args, **kwargs):
                return render(self, *args, **kwargs)
            def refine_and_decimate(self, export_mesh, candidate_order, max_added_faces, decision_fn):
                candidate = np.isin(np.arange(len(self.triangles)), candidate_order)
                vertices, faces, parents, event = subdivide_longest_edges(
                    (self.vertices + self.vertices_offsets).detach().numpy(), self.triangles.numpy(), candidate,
                    True, candidate_order, max_added_faces, decision_fn)
                self.vertices = torch.tensor(vertices, dtype=torch.float32)
                self.triangles = torch.tensor(faces, dtype=torch.int32)
                self.vertices_offsets = torch.nn.Parameter(torch.zeros_like(self.vertices))
                self.parent_face_id = torch.as_tensor(parents)
                self.refinement_event = event
        class Dataset:
            poses = [0, 1]
            def collate(self, indices):
                view = int(indices[0]); mvp = torch.eye(4); mvp[0, 3] = 10 * view
                images = torch.zeros(25, 4); images[:, 3] = 1
                return {'rays_o': torch.zeros(25, 3), 'rays_d': torch.ones(25, 3),
                        'index': [view], 'mvp': mvp[None], 'H': 5, 'W': 5, 'images': images}
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'policy.pt')
            policy = RankedTextureFacePolicy()
            torch.save({'config': {'policy_type': 'gnn', 'policy_architecture': RANK_POLICY_VERSION,
                                   'feature_version': FEATURE_VERSION, 'texture_feature_version': TEXTURE_FEATURE_VERSION,
                                   'action_mode': 'categorical', 'checkpoint_sha256': 'a', 'mesh_sha256': 'b',
                                   'steps': 1, 'options': {'refine_candidate_mode': 'hybrid'}},
                        'policy': policy.state_dict(), 'history': [{'round': 1, 'faces_before': 2, 'global_step': 2}]}, path)
            for ssaa in (1, 2):
                opt = SimpleNamespace(stage=1, ssaa=ssaa, fp16=False, pos_gradient_boost=1,
                                      enable_offset_nerf_grad=False, color_space='srgb', refine=True,
                                      refine_multiround=False, refine_multibranch_eval=False,
                                      stage1_fixed_policy=path, update_extra_interval=16, stage1_full_report=False,
                                      refine_steps=[1], stage1_policy_start_step=0)
                model = Model(opt)
                rays = torch.ones(25, 3)
                render(model, rays, rays, torch.eye(4), 5, 5)
                self.assertFalse(hasattr(model, 'refinement_alpha'))
                self.assertEqual(model.triangles_errors_id.numel(), 25)
                for flag in ('refine_multiround', 'refine_multibranch_eval'):
                    setattr(opt, flag, True)
                    render(model, rays, rays, torch.eye(4), 5, 5)
                    self.assertEqual(model.refinement_alpha.numel(), 25)
                    setattr(opt, flag, False)
                controller = FixedStage1Policy(model, path, [0, 1], 2, 4)
                optimizer_fn = lambda m: torch.optim.SGD(m.parameters(), lr=.01)
                scheduler_fn = lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda _: 1.)
                optimizer = optimizer_fn(model)
                trainer = SimpleNamespace(model=model, opt=opt, fixed_stage1_policy=controller, global_step=0,
                                          epoch=1, local_rank=1, world_size=1, report_metric_at_train=False, ema=None,
                                          stats={'loss': []}, scheduler_update_every_step=True, optimizer=optimizer,
                                          optimizer_fn=optimizer_fn, lr_scheduler_fn=scheduler_fn,
                                          lr_scheduler=scheduler_fn(optimizer), scaler=torch.cuda.amp.GradScaler(enabled=False),
                                          criterion=torch.nn.SmoothL1Loss(reduction='none'), workspace=directory,
                                          post_train_step=lambda: None, log=lambda *args, **kw: None)
                trainer.eval_step = lambda data: eval_step(trainer, data)
                dataset = Dataset()
                # Seed deliberately wrong stale values; each observation must replace them.
                model.refinement_alpha = torch.ones(25); model.triangles_errors_id = torch.zeros(25, dtype=torch.long)
                observations = _observe_silhouette(trainer, dataset, [0, 1], training_dataset=True, texture=True)
                self.assertTrue(np.all(observations[0][0] == 0))
                self.assertTrue(np.all(observations[1][0] == 1))
                np.testing.assert_allclose(observations[0][2], .75)
                np.testing.assert_allclose(observations[1][2], .25)
                self.assertFalse(model._capture_refinement_observation)
                self.assertEqual([x[4] for x in observations], [(5, 5), (5, 5)])
                class Loader(list): pass
                loader = Loader([None]); loader._data = dataset
                trainer.train_step = lambda data: (None, None, (model.vertices_offsets - .1).square().sum())
                train_epoch(trainer, loader)
                self.assertEqual(len(model.vertices), 5)
                self.assertEqual(len(model.triangles), 4)
                self.assertEqual(len(controller.events), 1)
                self.assertEqual(controller.events[0]['global_step'], 1)
                self.assertEqual(controller.events[0]['actual_added_faces'], 2)
                with open(os.path.join(directory, 'policy_refinement_events', 'step_000000001.json')) as source:
                    self.assertEqual(json.load(source)['actual_added_faces'], 2)
                self.assertTrue(controller.ema['seen'].all())
                resumed = FixedStage1Policy(model, path, [0, 1], 2, 4, controller.snapshot())
                with self.assertRaisesRegex(ValueError, 'repeat or reorder'):
                    resumed.refine(trainer, dataset)
                trainer.global_step = 2
                resumed.refine(trainer, dataset)
                self.assertEqual([event['global_step'] for event in resumed.events], [1, 2])

    def test_missing_or_wrong_observation_cannot_reuse_previous_view(self):
        class Model:
            refinement_alpha = torch.ones(25)
            triangles_errors_id = torch.zeros(25)
            def eval(self): pass
        model = Model()
        trainer = SimpleNamespace(model=model, criterion=torch.nn.SmoothL1Loss(reduction='none'))
        dataset = SimpleNamespace(collate=lambda _: {'H': 5, 'W': 5, 'images': torch.ones(5, 5, 4)})
        trainer.eval_step = lambda data: (torch.ones(5, 5, 3), None, torch.ones(5, 5, 3), None)
        with self.assertRaisesRegex(RuntimeError, 'current-view'):
            _observe_silhouette(trainer, dataset, [0])
        def wrong(data):
            model.refinement_alpha = torch.ones(24)
            model.triangles_errors_id = torch.zeros(25)
            return torch.ones(5, 5, 3), None, torch.ones(5, 5, 3), None
        trainer.eval_step = wrong
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            _observe_silhouette(trainer, dataset, [0])
        calls = []
        def missing_second(data):
            calls.append(1)
            model.triangles_errors_id = torch.zeros(25)
            if len(calls) == 1:
                model.refinement_alpha = torch.ones(25)
            return torch.ones(5, 5, 3), None, torch.ones(5, 5, 3), None
        trainer.eval_step = missing_second
        with self.assertRaisesRegex(RuntimeError, 'current-view'):
            _observe_silhouette(trainer, dataset, [0, 1])


if __name__ == '__main__':
    unittest.main()
