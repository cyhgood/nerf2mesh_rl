import unittest
import numpy as np
import torch
from nerf.refinement_fft import target_fft, add_fft_features, FFT_FEATURE_VERSION
from nerf.refinement_gnn import RankedFFTFacePolicy, RankedTextureFacePolicy, policy_graph_state
from test_refinement_graph import graph as make_graph


class FFTTests(unittest.TestCase):
    def test_constant_checkerboard_and_background(self):
        a = torch.ones(16, 16)
        constant = torch.full((16, 16, 3), .4)
        flat, mask = target_fft(constant, a)
        self.assertLess(float(flat.max()), 1e-5)
        checker = (torch.arange(16)[:, None] + torch.arange(16)[None, :]) % 2
        edge, _ = target_fft(checker[..., None].repeat(1, 1, 3).float(), a)
        # A perfect checkerboard can have constant inverse FFT magnitude; use a localized texture.
        pattern = constant.clone(); pattern[5:10, 5:10] = checker[5:10, 5:10, None].float()
        energy, _ = target_fft(pattern, a)
        self.assertGreater(float(energy.max()), .9)
        self.assertFalse(mask[0].any())
        alpha = torch.zeros(16, 16); alpha[3:13, 3:13] = 1
        first = constant.clone(); second = constant.clone(); second[alpha == 0] = 20.
        v1, m1 = target_fft(first, alpha); v2, m2 = target_fft(second, alpha)
        np.testing.assert_array_equal(m1, m2)
        np.testing.assert_allclose(v1, v2)
        self.assertEqual(int(target_fft(first, torch.zeros_like(alpha))[1].sum()), 0)

    def test_multiview_mapping_and_versions(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        graph, _, _, _ = make_graph(vertices, faces)
        ids = np.array([0, 0, 1, -1]); valid = np.array([True, True, False, True])
        obs = [(ids, None, None, None, None, np.array([.2, .4, .9, 1.]), valid),
               (ids, None, None, None, None, np.array([.8, .6, .9, 1.]), valid)]
        add_fft_features(graph, obs, .08)
        self.assertAlmostEqual(float(graph['texture_raw'][0, 0]), .5)
        self.assertEqual(int(graph['texture_pixel_count'][0]), 4)
        self.assertFalse(graph['texture_valid'][1])
        state = policy_graph_state(graph)
        self.assertEqual(state['texture_feature_version'], FFT_FEATURE_VERSION)
        actor = RankedFFTFacePolicy()
        self.assertEqual(tuple(actor.encode(state).shape), (2, 32))
        with self.assertRaisesRegex(ValueError, 'Texture GNN'):
            RankedTextureFacePolicy().encode(state)
        self.assertTrue(np.isfinite(state['node_features']).all())


    def test_policy_feature_and_topology_remap(self):
        import copy
        from meshutils import subdivide_longest_edges
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        graph, _, _, _ = make_graph(vertices, faces)
        obs = [(np.array([0, 1]), None, None, None, None,
                np.array([.9, .1]), np.array([True, True]))]
        add_fft_features(graph, obs, .08)
        snapshot = policy_graph_state(graph)
        actor = RankedFFTFacePolicy()
        first = actor.encode(snapshot).detach().clone()
        altered = copy.deepcopy(snapshot); altered['node_features'][0, 10] += 1.
        self.assertFalse(torch.allclose(first[0], actor.encode(altered)[0]))
        new_v, new_f, parents, event = subdivide_longest_edges(
            vertices, faces, np.array([True, False]), True)
        self.assertEqual((len(new_v), len(new_f)), (5, 4))
        np.testing.assert_array_equal(np.bincount(parents), [2, 2])
        fresh, _, _, _ = make_graph(new_v, new_f)
        new_obs = [(np.array([0, 1, 2, 3]), None, None, None, None,
                    np.array([.1, .2, .3, .4]), np.ones(4, dtype=bool))]
        add_fft_features(fresh, new_obs, .08)
        self.assertEqual(tuple(actor.encode(policy_graph_state(fresh)).shape), (4, 32))
        self.assertEqual(set(event['passive_faces']), {1})


if __name__ == '__main__': unittest.main()
