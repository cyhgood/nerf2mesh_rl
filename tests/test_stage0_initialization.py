import os
import tempfile
import unittest

import torch

from nerf.stage0_initialization import load_stage0_network, normalize_compiled_state


class TestStage0Initialization(unittest.TestCase):
    def model(self):
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for name in ('encoder', 'encoder_color', 'sigma_net', 'color_net', 'specular_net'):
                    setattr(self, name, torch.nn.Linear(2, 2))
                self.vertices_offsets = torch.nn.Parameter(torch.zeros(3, 3))
        return Net()

    def test_compiled_prefix_verified_and_offsets_untouched(self):
        source, target = self.model(), self.model()
        state = {'_orig_mod.' + k: v.clone() for k, v in source.state_dict().items() if k != 'vertices_offsets'}
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'stage0.pth')
            torch.save({'stage': 0, 'model': state}, path)
            report = load_stage0_network(target, path)
            self.assertEqual(len(report['sha256']), 64)
            self.assertTrue(report['verified_network_keys'])
            for key, value in source.state_dict().items():
                if key != 'vertices_offsets':
                    torch.testing.assert_close(value, target.state_dict()[key], atol=0, rtol=0)
            torch.testing.assert_close(target.vertices_offsets, torch.zeros(3, 3))
            del state['_orig_mod.color_net.weight']
            torch.save({'stage': 0, 'model': state}, path)
            with self.assertRaisesRegex(ValueError, 'missing critical'):
                load_stage0_network(target, path)

    def test_ambiguous_shape_and_stage_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            normalize_compiled_state({'_orig_mod.a': 1, 'a': 2})
        model = self.model()
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'stage0.pth')
            state = model.state_dict()
            state['encoder.weight'] = torch.zeros(1, 1)
            torch.save({'stage': 0, 'model': state}, path)
            with self.assertRaisesRegex(ValueError, 'shape mismatch'):
                load_stage0_network(model, path)
            torch.save({'stage': 1, 'model': state}, path)
            with self.assertRaisesRegex(ValueError, 'not Stage 0'):
                load_stage0_network(model, path)


if __name__ == '__main__':
    unittest.main()
