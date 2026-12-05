import copy
import unittest
import numpy as np
import torch
from meshutils import subdivide_longest_edges
from nerf.uv_refinement import remap_split_uv, validate_split_vertex_mapping, migrate_adam_vertex_parameter, UVAppearance, shade_uv_fragments, refine_uv_transaction, capture_uv_state, restore_uv_state


class UVRefinementTest(unittest.TestCase):
    def fixture(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
        new_v, new_f, parents, event = subdivide_longest_edges(vertices, faces, np.array([True, False]), True)
        return vertices, faces, new_v, new_f, parents, event

    def test_shared_edge_uv_seam_and_parent_mapping(self):
        old_v, faces, new_v, new_f, parents, event = self.fixture()
        mapping = validate_split_vertex_mapping(old_v, new_v, event)
        np.testing.assert_array_equal(mapping[-1], [0, 2])
        uvs = np.array([[0., 0.], [1., 0.], [1., 1.], [.1, .1], [.8, .8], [0., 1.]], np.float32)
        uv_faces = np.array([[0, 1, 2], [3, 4, 5]])
        out_uv, out_faces = remap_split_uv(faces, uvs, uv_faces, new_f, parents, event)
        self.assertEqual((len(new_v), len(new_f), len(out_uv)), (5, 4, 8))
        self.assertEqual(set(out_faces[:2].ravel()) & set(out_faces[2:].ravel()), set())
        np.testing.assert_allclose(out_uv[6], (uvs[0] + uvs[2]) / 2)
        np.testing.assert_allclose(out_uv[7], (uvs[3] + uvs[4]) / 2)
        np.testing.assert_array_equal(np.bincount(parents), [2, 2])
        # Reordered child faces remain mapped using their actual geometry and parents.
        order = [2, 0, 3, 1]
        perm_uv, perm_faces = remap_split_uv(faces, uvs, uv_faces, new_f[order], parents[order], event)
        for j, i in enumerate(order):
            np.testing.assert_allclose(perm_uv[perm_faces[j]], out_uv[out_faces[i]])
        shared_faces = np.array([[0, 1, 2], [0, 2, 5]])
        shared_uv, shared_index = remap_split_uv(faces, uvs, shared_faces, new_f, parents, event)
        from nerf.uv_refinement import validate_uv_area_partition, uv_triangle_areas
        validate_uv_area_partition(uvs, uv_faces, out_uv, out_faces, parents)
        validate_uv_area_partition(uvs, shared_faces, shared_uv, shared_index, parents)
        degenerate = uvs.copy()
        degenerate[:3] = [[0, 0], [.25, .25], [.5, .5]]
        deg_uv, deg_faces = remap_split_uv(faces, degenerate, uv_faces, new_f, parents, event)
        validate_uv_area_partition(degenerate, uv_faces, deg_uv, deg_faces, parents)
        self.assertTrue((uv_triangle_areas(deg_uv, deg_faces)[parents == 0] == 0).all())
        bad = out_uv.copy()
        bad[6] = [0, 1]
        with self.assertRaisesRegex(ValueError, 'sum to parent'):
            validate_uv_area_partition(uvs, uv_faces, bad, out_faces, parents)
        self.assertEqual(len(shared_uv), 7)
        self.assertIn(6, set(shared_index[:2].ravel()) & set(shared_index[2:].ravel()))

    def test_identity_and_invalid_mapping(self):
        old_v, faces, new_v, new_f, parents, event = self.fixture()
        uvs = old_v[:, :2].copy()
        kept_uv, kept_f = remap_split_uv(faces, uvs, faces, faces, np.arange(2), {'edge_events': []})
        np.testing.assert_array_equal(kept_uv, uvs)
        np.testing.assert_array_equal(kept_f, faces)
        bad = new_v.copy(); bad[0, 0] += .1
        with self.assertRaisesRegex(ValueError, 'order or positions'):
            validate_split_vertex_mapping(old_v, bad, event)
        bad = new_v.copy(); bad[-1, 0] += .1
        with self.assertRaisesRegex(ValueError, 'midpoint'):
            validate_split_vertex_mapping(old_v, bad, event)
        broken = copy.deepcopy(event); broken['edge_events'] = []
        with self.assertRaisesRegex(ValueError, 'disagree'):
            remap_split_uv(faces, uvs, faces, new_f, parents, broken)

    def test_adam_preserves_atlas_and_moments(self):
        old = torch.nn.Parameter(torch.tensor([[1., 2., 3.], [2., 3., 4.]]))
        atlas = torch.nn.Parameter(torch.ones(2, 2))
        optimizer = torch.optim.Adam([{'params': [old], 'lr': .01}, {'params': [atlas], 'lr': .03}])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda x: .9 ** x)
        (old.square().sum() + atlas.square().sum()).backward(); optimizer.step(); scheduler.step()
        old_avg = optimizer.state[old]['exp_avg'].clone(); atlas_avg = optimizer.state[atlas]['exp_avg'].clone()
        old_step = optimizer.state[old]['step'].clone(); scheduler_epoch = scheduler.last_epoch
        new = torch.nn.Parameter(torch.zeros(3, 3))
        info = migrate_adam_vertex_parameter(optimizer, old, new, np.array([[0, 0], [1, 1], [0, 1]]))
        torch.testing.assert_close(optimizer.state[new]['exp_avg'][:2], old_avg)
        torch.testing.assert_close(optimizer.state[new]['exp_avg'][2], torch.zeros(3))
        torch.testing.assert_close(optimizer.state[atlas]['exp_avg'], atlas_avg)
        torch.testing.assert_close(optimizer.state[new]['step'], old_step)
        self.assertEqual(scheduler.last_epoch, scheduler_epoch)
        self.assertIn('bias correction', info['adam_step'])
        optimizer.zero_grad(); (new.square().sum() + atlas.square().sum()).backward(); optimizer.step(); scheduler.step()
        self.assertEqual(int(optimizer.state[new]['step']), 2)
        self.assertEqual(int(optimizer.state[atlas]['step']), 2)

    def test_float_atlas_and_direction_gradients(self):
        atlas = UVAppearance(4, 4)
        with torch.no_grad():
            atlas.direction_coefficients[:, 0].fill_(1.)
        uv = torch.tensor([[.25, .25], [.75, .75]], requires_grad=True)
        direction = torch.tensor([[1., 0., 0.], [-1., 0., 0.]])
        rgb = atlas(uv, direction)
        self.assertGreater(float(rgb[0, 0]), float(rgb[1, 0]))
        rgb.sum().backward()
        self.assertTrue(torch.isfinite(atlas.base_logits.grad).all())
        self.assertGreater(float(atlas.direction_coefficients.grad.abs().sum()), 0.)
        self.assertTrue(torch.isfinite(uv.grad).all())
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            atlas(uv.detach(), torch.zeros(2, 3))

    def test_fragment_gradient_and_continuity(self):
        atlas = UVAppearance(4, 4)
        with torch.no_grad():
            atlas.base_logits[0, 0] = torch.arange(4.).repeat(4, 1)
        uv = torch.tensor([[0., 0.], [1., 0.], [1., 1.]])
        faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
        raster = torch.tensor([[[[.2, .3, 0., 1.]]]], requires_grad=True)
        def fake_interpolate(attrs, rast, triangles):
            bary = rast[..., :2]
            xyz = (attrs[0, triangles[0, 0].long()] * bary[..., :1] +
                   attrs[0, triangles[0, 1].long()] * bary[..., 1:2] +
                   attrs[0, triangles[0, 2].long()] * (1 - bary.sum(-1, keepdim=True)))
            return xyz, None
        rgb = shade_uv_fragments(atlas, uv, faces, raster, torch.ones(1, 1, 3), fake_interpolate)
        rgb.sum().backward()
        self.assertTrue(torch.isfinite(raster.grad).all())
        self.assertGreater(float(raster.grad.abs().sum()), 0.)
        self.assertGreater(float(atlas.base_logits.grad.abs().sum()), 0.)

    def test_transaction_preserves_atlas_state_and_rolls_back(self):
        from types import SimpleNamespace
        vertices, faces, _, _, _, _ = self.fixture()
        atlas = UVAppearance(4, 4)
        offsets = torch.nn.Parameter(torch.zeros(4, 3))
        model = SimpleNamespace(vertices=torch.tensor(vertices), triangles=torch.tensor(faces),
            vertices_offsets=offsets, v_cumsum=np.array([0, 4]), f_cumsum=np.array([0, 2]),
            triangles_errors=torch.zeros(2), triangles_errors_cnt=torch.zeros(2),
            parent_face_id=None, refinement_event=None, uv_vertices=torch.tensor(vertices[:, :2]),
            uv_faces=torch.tensor(faces), uv_appearance=atlas)
        optimizer = torch.optim.Adam([offsets] + list(atlas.parameters()), lr=.01)
        (offsets.square().sum() + atlas.base_logits.square().sum()).backward(); optimizer.step()
        step_before = optimizer.state[offsets]['step'].clone()
        atlas_state = optimizer.state[atlas.base_logits]['exp_avg'].clone()
        old_optimizer = optimizer; old_atlas = atlas.base_logits
        result = refine_uv_transaction(model, optimizer, np.array([True, False]), max_added_faces=2)
        self.assertEqual(len(model.vertices), 5); self.assertEqual(len(model.triangles), 4)
        self.assertEqual(len(model.uv_vertices), 5)
        np.testing.assert_array_equal(np.bincount(result['parent_face_id']), [2, 2])
        self.assertIs(optimizer, old_optimizer); self.assertIs(atlas.base_logits, old_atlas)
        torch.testing.assert_close(optimizer.state[atlas.base_logits]['exp_avg'], atlas_state)
        torch.testing.assert_close(optimizer.state[model.vertices_offsets]['step'], step_before)
        before_v = model.vertices.clone(); before_uv = model.uv_faces.clone()
        before_param = model.vertices_offsets
        with self.assertRaisesRegex(ValueError, 'boolean per face'):
            refine_uv_transaction(model, optimizer, np.array([True]))
        torch.testing.assert_close(model.vertices, before_v); torch.testing.assert_close(model.uv_faces, before_uv)
        self.assertIs(model.vertices_offsets, before_param)
        self.assertTrue(any(p is before_param for g in optimizer.param_groups for p in g['params']))

    def test_transaction_rolls_back_after_commit_error(self):
        from types import SimpleNamespace
        class Model(SimpleNamespace):
            def __setattr__(self, name, value):
                if name == 'uv_faces' and self.__dict__.get('fail_once', False):
                    self.__dict__['fail_once'] = False
                    raise RuntimeError('injected commit failure')
                return super().__setattr__(name, value)
        vertices, faces, _, _, _, _ = self.fixture()
        atlas = UVAppearance(2, 2); offset = torch.nn.Parameter(torch.zeros(4, 3))
        model = Model(vertices=torch.tensor(vertices), triangles=torch.tensor(faces), vertices_offsets=offset,
                      v_cumsum=np.array([0, 4]), f_cumsum=np.array([0, 2]),
                      triangles_errors=torch.zeros(2), triangles_errors_cnt=torch.zeros(2),
                      parent_face_id=None, refinement_event=None, uv_vertices=torch.tensor(vertices[:, :2]),
                      uv_faces=torch.tensor(faces), uv_appearance=atlas)
        optimizer = torch.optim.Adam([offset] + list(atlas.parameters()), lr=.01)
        (offset.square().sum() + atlas.base_logits.square().sum()).backward(); optimizer.step()
        moment = optimizer.state[offset]['exp_avg'].clone()
        model.fail_once = True
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            refine_uv_transaction(model, optimizer, np.array([True, False]), max_added_faces=2)
        self.assertIs(model.vertices_offsets, offset)
        self.assertTrue(any(p is offset for g in optimizer.param_groups for p in g['params']))
        torch.testing.assert_close(optimizer.state[offset]['exp_avg'], moment)
        torch.testing.assert_close(model.vertices, torch.tensor(vertices))
        torch.testing.assert_close(model.triangles, torch.tensor(faces))
        torch.testing.assert_close(model.uv_faces, torch.tensor(faces))

    def test_initialization_bakes_and_freezes(self):
        import sys
        import types
        from types import SimpleNamespace
        from unittest import mock
        from nerf.uv_refinement import initialize_uv_joint
        vertices, faces, _, _, _, _ = self.fixture()
        fake_dr = types.ModuleType('nvdiffrast.torch')
        def rasterize(ctx, clip, faces, shape):
            rast = torch.zeros((1, *shape, 4)); rast[:, 1:-1, 1:-1, 3] = 1
            return rast, None
        fake_dr.rasterize = rasterize
        fake_dr.interpolate = lambda vertices, rast, faces: (torch.zeros((1, *rast.shape[1:3], 3)), None)
        fake_package = types.ModuleType('nvdiffrast'); fake_package.torch = fake_dr
        model = SimpleNamespace(bound=1, v_cumsum=np.array([0, 4]), f_cumsum=np.array([0, 2]),
            vertices=torch.tensor(vertices), vertices_offsets=torch.nn.Parameter(torch.zeros(4, 3)),
            triangles=torch.tensor(faces, dtype=torch.int32), glctx=None,
            encoder_color=torch.nn.Linear(1, 1), color_net=torch.nn.Linear(1, 1), specular_net=torch.nn.Linear(1, 1),
            geo_feat=lambda x: torch.cat((torch.full_like(x, .7), torch.zeros_like(x)), -1))
        with mock.patch.dict(sys.modules, {'nvdiffrast': fake_package, 'nvdiffrast.torch': fake_dr}), \
             mock.patch('nerf.uv_refinement.unwrap_initial_uv', return_value=(vertices[:, :2], faces, np.arange(4))):
            info = initialize_uv_joint(model, 4)
        self.assertEqual(info['valid_texels'], 4)
        self.assertTrue(model.uv_joint_enabled)
        torch.testing.assert_close(model.uv_appearance.base_logits.sigmoid(), torch.full((1, 3, 4, 4), .7))
        self.assertTrue(all(not p.requires_grad for p in model.encoder_color.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.color_net.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.specular_net.parameters()))

    def test_uv_checkpoint_validation_and_roundtrip(self):
        import io
        from types import SimpleNamespace
        vertices, faces, _, _, _, _ = self.fixture()
        model = SimpleNamespace(vertices=torch.tensor(vertices), triangles=torch.tensor(faces),
                                uv_vertices=torch.tensor(vertices[:, :2]), uv_faces=torch.tensor(faces),
                                uv_appearance=UVAppearance(3, 4))
        with torch.no_grad(): model.uv_appearance.base_logits.fill_(.4)
        data = capture_uv_state(model)
        buf = io.BytesIO(); torch.save(data, buf); buf.seek(0)
        restored = SimpleNamespace(vertices=model.vertices.clone(), triangles=model.triangles.clone())
        restore_uv_state(restored, torch.load(buf, weights_only=False))
        torch.testing.assert_close(restored.uv_appearance.base_logits, model.uv_appearance.base_logits)
        torch.testing.assert_close(restored.uv_faces, model.uv_faces)
        restored.triangles = restored.triangles.flip(0)
        with self.assertRaisesRegex(ValueError, 'does not match geometry'):
            restore_uv_state(restored, data)
        restored.triangles = model.triangles.clone()
        wrong = copy.deepcopy(data); wrong['version'] = 'legacy'
        with self.assertRaisesRegex(ValueError, 'version'):
            restore_uv_state(restored, wrong)

    def test_adam_invalid_is_transactional(self):
        old = torch.nn.Parameter(torch.ones(2, 3)); new = torch.nn.Parameter(torch.ones(3, 3))
        optimizer = torch.optim.Adam([old])
        with self.assertRaisesRegex(ValueError, 'mapping'):
            migrate_adam_vertex_parameter(optimizer, old, new, np.array([[0, 0], [1, 1], [4, 1]]))
        self.assertIs(optimizer.param_groups[0]['params'][0], old)
        self.assertNotIn(new, optimizer.state)


if __name__ == '__main__': unittest.main()
