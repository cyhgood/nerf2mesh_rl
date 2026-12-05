import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from nerf.refinement_scaler import checkpoint_precision, precision_info, restore_scaler, validate_scaler_compatibility
from nerf.refinement_uv_evaluation import _live_state, _state_hash
from nerf.uv_refinement import restore_uv_bootstrap
from scripts.diagnose_stage1_scaler import diagnose
from nerf.refinement_rl import file_sha256
import test_uv_ppo_integration


class PrecisionTest(unittest.TestCase):
    def make(self, enabled):
        trainer = test_uv_ppo_integration.UVPPOTest().trainer('/tmp/not-used', 'scratch', '/tmp/not-used')
        trainer.fp16 = trainer.opt.fp16 = enabled
        trainer.scaler = torch.amp.GradScaler('cpu', enabled=enabled)
        return trainer

    def test_legacy_mode_mismatch_rejected_before_uv_restore_mutation(self):
        source = self.make(True)
        bootstrap = copy.deepcopy(_live_state(source))
        bootstrap['scaler']['scale'] = 1024.
        bootstrap['scaler']['_growth_tracker'] = 17
        disabled = self.make(False)
        live_before = _state_hash(_live_state(disabled))
        self.assertTrue(checkpoint_precision(bootstrap)['grad_scaler_enabled'])
        self.assertIsNone(checkpoint_precision(bootstrap)['requested_fp16'])
        with self.assertRaisesRegex(ValueError, 'UV bootstrap precision/GradScaler mismatch.*scaler_enabled=True.*scaler_enabled=False'):
            restore_uv_bootstrap(disabled, bootstrap, 4)
        self.assertEqual(live_before, _state_hash(_live_state(disabled)))
        enabled = self.make(True)
        restore_uv_bootstrap(enabled, bootstrap, 4)
        self.assertEqual(enabled.scaler.state_dict(), bootstrap['scaler'])
        self.assertEqual(_state_hash(_live_state(enabled)), _state_hash(bootstrap))
        empty = copy.deepcopy(bootstrap); empty['scaler'] = {}
        old = _state_hash(_live_state(enabled))
        with self.assertRaisesRegex(ValueError, 'scaler_enabled=False.*scaler_enabled=True'):
            restore_uv_bootstrap(enabled, empty, 4)
        self.assertEqual(old, _state_hash(_live_state(enabled)))

    def test_precision_metadata_and_partial_scaler_rejected(self):
        disabled = self.make(False)
        state = {'scaler': {}, 'precision': precision_info(disabled)}
        restore_scaler(disabled, state, 'test')
        bad = copy.deepcopy(state); bad['precision']['grad_scaler_enabled'] = True
        with self.assertRaisesRegex(ValueError, 'metadata disagrees'):
            validate_scaler_compatibility(disabled, bad, 'test')
        with self.assertRaisesRegex(ValueError, 'state is incomplete'):
            checkpoint_precision({'scaler': {'scale': 1.}})
        with self.assertRaisesRegex(ValueError, 'requested_fp16'):
            validate_scaler_compatibility(disabled, {'scaler': {}, 'precision': {
                'version': 'stage1_precision_v1', 'requested_fp16': True, 'grad_scaler_enabled': False}}, 'test')
        disabled.opt.fp16 = True
        with self.assertRaisesRegex(ValueError, 'disagrees with Trainer.fp16'):
            precision_info(disabled)

    def test_read_only_diagnostic_source_and_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); bootstrap = root / 'repaired.pt'; initial = root / 'initial.pt'
            source = {'scaler': self.make(True).scaler.state_dict(),
                      'uv_initial_repair': {'original_bootstrap_sha256': 'original'}}
            torch.save(source, bootstrap)
            state = {'scaler': {}, 'config': {'checkpoint': str(bootstrap),
                     'checkpoint_sha256': file_sha256(str(bootstrap)), 'options': {'fp16': False}}}
            torch.save(state, initial)
            before = file_sha256(str(initial))
            report = diagnose(bootstrap, [initial])
            json.dumps(report, allow_nan=False)
            self.assertTrue(report['bootstrap']['precision']['grad_scaler_enabled'])
            self.assertIsNone(report['bootstrap']['precision']['requested_fp16'])
            self.assertEqual(report['bootstrap']['repair_original_bootstrap_sha256'], 'original')
            self.assertFalse(report['trajectories'][0]['precision']['requested_fp16'])
            self.assertTrue(report['trajectories'][0]['recorded_bootstrap_hash_matches'])
            self.assertFalse(report['trajectories'][0]['scaler_matches_bootstrap'])
            self.assertEqual(before, file_sha256(str(initial)))


if __name__ == '__main__':
    unittest.main()
