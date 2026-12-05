import copy
import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from nerf.stage1_recovery import read_recovery_checkpoint, recovery_options, run_recovery_evaluation
from nerf.stage1_topology_checkpoint import capture_topology
from nerf.stage0_initialization import sha256_file


class Model(torch.nn.Module):
    def __init__(self, size=3):
        super().__init__()
        self.vertices = torch.zeros(size, 3)
        self.vertices_offsets = torch.nn.Parameter(torch.full((size, 3), .2))
        self.color = torch.nn.Parameter(torch.tensor([.4]))
        self.triangles = torch.tensor([[0, 1, 2]], dtype=torch.int32)
        self.v_cumsum, self.f_cumsum = np.array([0, size]), np.array([0, 1])
        self.triangles_errors, self.triangles_errors_cnt = torch.zeros(1), torch.ones(1)
        self.parent_face_id = None


class RecoveryTest(unittest.TestCase):
    def checkpoint(self, fixed=False):
        model = Model(4)
        value = {'stage': 1, 'global_step': 30, 'epoch': 3, 'training_seconds': 123.,
                 'model': copy.deepcopy(model.state_dict()), 'stage1_topology': capture_topology(model),
                 'stage1_run_identity': {'options': {'iters': 30, 'stage': 1, 'fp16': True,
                                        'path': '/training/data', 'workspace': '/training/workspace',
                                        'stage1_full_report': True, 'stage1_fixed_policy': '/policy.pt',
                                        'mesh': '/old.ply', 'ckpt': 'scratch', 'texture_size': 128}}}
        if fixed:
            value['stage1_fixed_policy'] = {'identity': {'policy_sha256': 'hash', 'early_mesh_experiment': True}}
        return value

    def test_original_and_rl_recovery_never_train(self):
        for fixed in (False, True):
            with self.subTest(fixed=fixed), tempfile.TemporaryDirectory() as root:
                checkpoint_path = os.path.join(root, 'stage1.pth')
                torch.save(self.checkpoint(fixed), checkpoint_path)
                before_hash = sha256_file(checkpoint_path)
                checkpoint = read_recovery_checkpoint(checkpoint_path)
                output = os.path.join(root, 'new_output'); os.mkdir(output)
                opt = recovery_options(SimpleNamespace(path='/test/data'), checkpoint, checkpoint_path, output)
                self.assertEqual(opt.path, '/test/data')
                self.assertEqual(opt.workspace, output)
                self.assertEqual(opt.stage1_fixed_policy, '')
                self.assertFalse(opt.stage1_full_report)
                self.assertFalse(opt.stage1_short_compare)
                class Trainer:
                    def __init__(self):
                        self.model = Model(3); self.device = torch.device('cpu')
                        self.opt = opt; self.workspace = output
                        self.logs = []
                    def log(self, value): self.logs.append(value)
                    def train(self, *args): raise AssertionError('Recovery must not train')
                    def evaluate(self, loader):
                        self.assert_restored()
                        self.last_evaluation_metrics = {'PSNRMeter': 24.1, 'SSIMMeter': .88, 'LPIPSMeter': .13}
                    def assert_restored(self):
                        self_outer.assertEqual(len(self.model.vertices), 4)
                        torch.testing.assert_close(self.model.vertices_offsets, checkpoint['model']['vertices_offsets'])
                        torch.testing.assert_close(self.model.color, checkpoint['model']['color'])
                    def export_stage1(self, resolution):
                        self.assert_restored()
                        self_outer.assertEqual(resolution, 128)
                self_outer = self
                trainer = Trainer()
                loader = SimpleNamespace(has_gt=True, _data=SimpleNamespace(poses=[0, 1]))
                report = run_recovery_evaluation(trainer, checkpoint, checkpoint_path, loader)
                self.assertEqual(sha256_file(checkpoint_path), before_hash)
                self.assertEqual(report['checkpoint_sha256'], before_hash)
                self.assertEqual(report['export_status'], 'complete')
                self.assertEqual(report['test_image_count'], 2)
                self.assertEqual(report['early_mesh_experiment'], fixed)
                self.assertTrue(any(checkpoint_path in line for line in trainer.logs))
                with open(os.path.join(output, 'stage1_recovery_report.json')) as source:
                    self.assertEqual(json.load(source)['test_metrics']['PSNRMeter'], 24.1)

    def test_rejects_incomplete_and_missing_topology_or_config(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'checkpoint.pth')
            value = self.checkpoint()
            for field in ('stage1_topology', 'stage1_run_identity'):
                altered = copy.deepcopy(value); del altered[field]; torch.save(altered, path)
                with self.assertRaises(ValueError): read_recovery_checkpoint(path)
            altered = copy.deepcopy(value); altered['global_step'] = 29; torch.save(altered, path)
            with self.assertRaisesRegex(ValueError, 'not complete'): read_recovery_checkpoint(path)
            altered = copy.deepcopy(value); altered['stage1_topology']['triangles'][0, 2] = 20; torch.save(altered, path)
            with self.assertRaisesRegex(ValueError, 'topology'): read_recovery_checkpoint(path)
            altered = copy.deepcopy(value); del altered['model']['vertices_offsets']; torch.save(altered, path)
            with self.assertRaisesRegex(ValueError, 'vertex offsets'): read_recovery_checkpoint(path)


if __name__ == '__main__':
    unittest.main()
