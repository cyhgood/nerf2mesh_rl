import copy
import unittest
import numpy as np
import torch
from meshutils import subdivide_longest_edges
from nerf.uv_refinement import remap_split_uv, validate_split_vertex_mapping, migrate_adam_vertex_parameter, UVAppearance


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

    def test_adam_invalid_is_transactional(self):
        old = torch.nn.Parameter(torch.ones(2, 3)); new = torch.nn.Parameter(torch.ones(3, 3))
        optimizer = torch.optim.Adam([old])
        with self.assertRaisesRegex(ValueError, 'mapping'):
            migrate_adam_vertex_parameter(optimizer, old, new, np.array([[0, 0], [1, 1], [4, 1]]))
        self.assertIs(optimizer.param_groups[0]['params'][0], old)
        self.assertNotIn(new, optimizer.state)


if __name__ == '__main__': unittest.main()
