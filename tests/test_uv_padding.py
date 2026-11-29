import unittest
from unittest.mock import patch
import numpy as np
from nerf.uv_padding import quantize_uv_features, pad_uv_features


class UVPaddingTest(unittest.TestCase):
    def test_quantization_preserves_image_and_pads(self):
        raw = np.zeros((8, 9, 6), dtype=np.float32)
        raw[3, 4] = [1., .5, 0., .25, -1., 2.]
        feats = quantize_uv_features(raw)
        self.assertEqual(feats.shape, (8, 9, 6))
        self.assertEqual(feats[3, 4].tolist(), [255, 127, 0, 63, 0, 255])
        mask = np.zeros((8, 9), dtype=bool); mask[3, 4] = True
        output, stats = pad_uv_features(feats, mask)
        np.testing.assert_array_equal(output[3, 5], output[3, 4])
        self.assertEqual(stats['feats_shape'], [8, 9, 6])
        self.assertEqual(stats['search_coords_shape'], [1, 2])
        self.assertEqual(stats['indices_shape'][1], 1)
        self.assertGreater(stats['inpaint_coords_shape'][0], 0)

    def test_empty_regions_and_shapes(self):
        feats = np.zeros((4, 5, 6), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, 'empty mask'):
            pad_uv_features(feats, np.zeros((4, 5), dtype=bool))
        full = np.ones((4, 5), dtype=bool)
        output, stats = pad_uv_features(feats, full)
        self.assertIsNone(stats['indices_shape'])
        self.assertEqual(stats['inpaint_coords_shape'], [0, 2])
        self.assertEqual(output.shape, feats.shape)
        with self.assertRaisesRegex(ValueError, r'\[H, W, 6\]'):
            quantize_uv_features(np.zeros(6))
        with self.assertRaisesRegex(ValueError, 'UV mask'):
            pad_uv_features(feats, np.ones((4, 5, 1), dtype=bool))
        invalid = feats.astype(float); invalid[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            quantize_uv_features(invalid)

    def test_invalid_nearest_neighbor_result(self):
        class BadTree:
            def __init__(self, coords): pass
            def query(self, coords, k): return np.zeros(len(coords)), np.zeros(len(coords), dtype=int)
        mask = np.zeros((5, 5), dtype=bool); mask[2, 2] = True
        with self.assertRaisesRegex(ValueError, 'nearest-neighbor result'):
            pad_uv_features(np.zeros((5, 5, 6)), mask, BadTree)
        with patch('nerf.uv_padding.binary_erosion', side_effect=lambda value, **kwargs: value):
            with self.assertRaisesRegex(ValueError, 'no covered source'):
                pad_uv_features(np.zeros((5, 5, 6)), mask)


if __name__ == '__main__':
    unittest.main()
