import unittest
import numpy as np
import torch
from nerf.refinement_fft import (target_fft, add_fft_features, detail_observation, detail_face_neighbors,
                                 FFT_FEATURE_VERSION, FFT_DETAIL_FEATURE_VERSION)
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

    def test_signed_detail_and_invalid_stencils(self):
        alpha = torch.ones(7, 7)
        faces = torch.zeros(7, 7, dtype=torch.long)
        target = torch.full((7, 7, 3), .5)
        target[3, 3] = .9
        prediction = (1 - target).requires_grad_()
        error, valid = detail_observation(prediction, target, alpha, alpha, faces)
        center = 3 * 7 + 3
        self.assertEqual(valid.sum(), 25)
        self.assertAlmostEqual(float(error[center]), .5 * (.8 * 8 / 9) ** 2, places=6)
        self.assertIsNone(prediction.grad)

        for field in ('target', 'opacity', 'faces', 'prediction'):
            rgb, target_alpha, opacity, raster = prediction.detach().clone(), alpha.clone(), alpha.clone(), faces.clone()
            if field == 'target':
                target_alpha[3, 2] = 0
            elif field == 'opacity':
                opacity[3, 2] = .9
            elif field == 'faces':
                raster[3, 2] = 3
            else:
                rgb[3, 2] = float('nan')
            errors, mask = detail_observation(rgb, target, target_alpha, opacity, raster)
            self.assertFalse(mask[center], field)
            self.assertTrue(np.isfinite(errors).all(), field)

    def test_adjacent_windows_use_center_face_and_exclude_background_or_non_neighbors(self):
        triangles = torch.tensor([[0, 1, 2], [1, 0, 3], [2, 4, 5]])
        neighbors = detail_face_neighbors(triangles)
        raster = torch.tensor([[0, 0, 1], [0, 0, 1], [0, 0, 1]])
        opacity = torch.ones(3, 3)
        target = torch.ones(3, 3, 3)
        prediction = target.clone()
        prediction[1, 1] = .25
        _, same_face = detail_observation(prediction, target, opacity, opacity, raster)
        self.assertFalse(same_face[4])
        error, valid, stats = detail_observation(prediction, target, opacity, opacity, raster,
                                                  neighbors=neighbors, return_stats=True)
        self.assertEqual(stats['valid_windows'], 1)
        self.assertEqual(stats['image_border'], 8)
        self.assertTrue(valid[4])

        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.],
                             [1., 1., 0.], [0., 2., 0.]])
        graph, _, _, _ = make_graph(vertices, triangles.numpy())
        obs = (raster.numpy().reshape(-1), None, None, None, None,
               np.ones(9), np.ones(9, dtype=bool), error, valid, stats)
        add_fft_features(graph, [obs], .08, detail=True, detail_window='adjacent')
        np.testing.assert_array_equal(graph['detail_pixel_count'], [1, 0, 0])
        self.assertEqual(graph['detail_raw'][0], error[4])
        self.assertTrue(np.isnan(graph['detail_raw'][1]))
        meta = graph['metadata']['candidate_info']['detail']
        self.assertEqual(meta['window_counts']['valid_windows'], 1)
        self.assertEqual(meta['valid_candidate_faces'], 1)
        self.assertEqual(meta['valid_candidate_fraction'], .5)

        for invalid_id, reason in ((2, 'face_window_on_otherwise_valid'), (-1, 'mesh_coverage_window')):
            altered = raster.clone()
            altered[0, 0] = invalid_id
            _, valid, stats = detail_observation(prediction, target, opacity, opacity, altered,
                                                  neighbors=neighbors, return_stats=True)
            self.assertFalse(valid[4])
            self.assertEqual(stats[reason], 1)
        # Adding a third face on the common edge makes it non-manifold.
        nonmanifold = torch.cat([triangles, torch.tensor([[0, 1, 6]])])
        self.assertFalse(torch.any(detail_face_neighbors(nonmanifold)[0] == 1))

    def test_paired_detail_counts_partial_neighbors_and_weights_each_center_equally(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.],
                             [1., 1., 0.], [0., 2., 0.]])
        triangles = torch.tensor([[0, 1, 2], [1, 0, 3], [2, 4, 5]])
        neighbors = detail_face_neighbors(triangles)
        raster = torch.tensor([[0, 0, 1, -1, 2]])
        alpha = torch.tensor([[1., 1., 1., 0., 1.]])
        target = torch.tensor([[.1, .9, .7, .2, .9]])[..., None].expand(-1, -1, 3)
        prediction = torch.tensor([[.9, .1, .1, .9, .1]])[..., None].expand(-1, -1, 3)
        error, valid, stats, pairs = detail_observation(
            prediction, target, alpha, alpha, raster, neighbors=neighbors, window='paired')
        np.testing.assert_array_equal(valid, [True, True, True, False, False])
        np.testing.assert_array_equal(pairs, [1, 2, 1, 0, 0])
        np.testing.assert_allclose(error[:3], [1.1, .56, .02], atol=1e-6)
        self.assertEqual(stats['valid_pairs'], 4)
        self.assertEqual(stats['valid_centers_without_pairs'], 1)
        self.assertEqual(stats['mesh_coverage_pair'], 4)
        self.assertEqual(stats['target_foreground_pair'], 4)
        self.assertEqual(stats['out_of_bounds_pairs'], 32)

        graph, _, _, _ = make_graph(vertices, triangles.numpy())
        obs = (raster.numpy().reshape(-1), None, None, None, None,
               np.ones(5), np.ones(5, dtype=bool), error, valid, stats, pairs)
        add_fft_features(graph, [obs, obs], .08, detail=True, detail_window='paired')
        np.testing.assert_array_equal(graph['detail_pixel_count'], [4, 2, 0])
        np.testing.assert_array_equal(policy_graph_state(graph)['detail_pair_count'], [6, 2, 0])
        np.testing.assert_allclose(graph['detail_raw'], [.83, .02, np.nan], atol=1e-6)
        self.assertEqual(graph['metadata']['candidate_info']['detail']['pair_counts']['valid_pairs'], 8)

        isolated = torch.tensor([[0, 2, 0]])
        opaque = torch.ones_like(isolated, dtype=torch.float32)
        _, valid, stats, _ = detail_observation(prediction[:, :3], target[:, :3], opaque, opaque, isolated,
                                                 neighbors=neighbors, window='paired')
        self.assertFalse(valid.any())
        self.assertEqual(stats['face_pair_on_otherwise_valid'], 4)
        self.assertEqual(stats['valid_centers_without_pairs'], 3)

    def test_uv_capacity_uses_corner_indices_and_all_view_mean(self):
        from types import SimpleNamespace
        from nerf.refinement_fft import add_uv_capacity
        model = SimpleNamespace(uv_joint_enabled=True,
            uv_vertices=torch.tensor([[0., 0.], [1., 0.], [0., 1.], [.5, 0.], [0., .5], [2., 0.]]),
            uv_faces=torch.tensor([[0, 1, 2], [0, 3, 4], [0, 1, 3], [0, 5, 2]]),
            uv_appearance=SimpleNamespace(base_logits=torch.zeros(1, 3, 8, 4)))
        graph = {'node_to_face': np.array([3, 0, 2, 1]), 'face_to_node': np.array([1, 3, 2, 0]),
                 'node_features': np.zeros((4, 16)), 'metadata': {'node_feature_names': [], 'candidate_info': {}},
                 'candidate_mask': np.ones(4, dtype=bool)}
        observations = [(np.array([0, 0, 2, -1]), np.ones(4)), (np.array([2, 3, -1, -1]), np.ones(4))]
        add_uv_capacity(graph, observations, model)
        np.testing.assert_allclose(graph['uv_capacity_raw'][:, 0], [np.nan, .5, 0., .125])
        np.testing.assert_allclose(graph['uv_capacity_raw'][:, 1], [np.nan, 16., np.nan, 4.])
        np.testing.assert_allclose(graph['uv_capacity_raw'][:, 2], [.5, 1., 1., np.nan])
        np.testing.assert_allclose(graph['uv_capacity_raw'][:, 3], [np.nan, 1/16, np.nan, np.nan])
        np.testing.assert_array_equal(graph['uv_capacity_valid'],
                                      [[False, True, False], [True, True, True],
                                       [False, True, False], [True, False, False]])
        self.assertTrue(np.isfinite(graph['node_features']).all())

    def test_detail_aggregation_preserves_fft_and_marks_missing(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        old, _, _, _ = make_graph(vertices, faces)
        new, _, _, _ = make_graph(vertices, faces)
        view = (np.array([0, 1]), None, None, None, None,
                np.array([.3, .2]), np.ones(2, bool), np.array([.4, .9]), np.array([True, False]))
        add_fft_features(old, [view], .08)
        add_fft_features(new, [view, view], .08, detail=True)
        # Count normalization is unaffected when each count and its scale double.
        np.testing.assert_array_equal(old['node_features'], new['node_features'][:, :13])
        np.testing.assert_array_equal(new['detail_pixel_count'], [2, 0])
        self.assertAlmostEqual(new['detail_raw'][0], .4)
        self.assertTrue(np.isnan(new['detail_raw'][1]))
        self.assertEqual(new['node_features'][1, -1], 1.)
        self.assertEqual(new['metadata']['texture_feature_version'], FFT_DETAIL_FEATURE_VERSION)
        snapshot = policy_graph_state(new)
        self.assertEqual(RankedFFTFacePolicy(detail=True).encode(snapshot).shape, (2, 32))
        with self.assertRaisesRegex(ValueError, 'matching graph'):
            RankedFFTFacePolicy().encode(snapshot)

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
