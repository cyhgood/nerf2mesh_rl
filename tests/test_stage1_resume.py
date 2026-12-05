import copy
import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from nerf.stage1_resume import fixed_policy_resume_options


class ResumeTest(unittest.TestCase):
    def test_restore_saved_options_and_check_event_history(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, 'checkpoint.pt')
            options = {'path': '/data/lego', 'workspace': root, 'stage1_fixed_policy': '/policy.pt',
                       'stage1_full_report': True, 'iters': 30000, 'stage1_policy_start_step': 0,
                       'stage1_policy_allow_early_mesh': True, 'stage1_policy_round_budget': 1000}
            state = {'stage': 1, 'stage1_run_identity': {'options': options}, 'model': {},
                     'stage1_topology': {}, 'optimizer': {}, 'lr_scheduler': {}, 'scaler': {},
                     'stage1_training_rng': {}, 'epoch': 28, 'global_step': 2800, 'stats': {},
                     'stage1_fixed_policy': {'events': [], 'cumulative': 0}}
            torch.save(state, path)
            opt, loaded = fixed_policy_resume_options(SimpleNamespace(path='/data/lego'), path)
            self.assertEqual(opt.workspace, root)
            self.assertTrue(opt.stage1_policy_allow_early_mesh)
            self.assertEqual(opt.ckpt, path)
            self.assertEqual(loaded['global_step'], 2800)
            with self.assertRaisesRegex(ValueError, 'dataset path'):
                fixed_policy_resume_options(SimpleNamespace(path='/different'), path)
            event_dir = os.path.join(root, 'policy_refinement_events'); os.mkdir(event_dir)
            event_path = os.path.join(event_dir, 'step_000003000.json')
            with open(event_path, 'w') as output:
                json.dump({'global_step': 3000}, output)
            with self.assertRaisesRegex(ValueError, 'Uncommitted refinement event'):
                fixed_policy_resume_options(SimpleNamespace(path='/data/lego'), path)
            os.remove(event_path)
            recorded = copy.deepcopy(state)
            recorded['global_step'] = 3000
            recorded['stage1_fixed_policy'] = {'events': [{'global_step': 3000, 'actual_added_faces': 2}], 'cumulative': 2}
            torch.save(recorded, path)
            with open(event_path, 'w') as output:
                json.dump({'global_step': 3000, 'actual_added_faces': 1}, output)
            with self.assertRaisesRegex(ValueError, 'differs'):
                fixed_policy_resume_options(SimpleNamespace(path='/data/lego'), path)
            with open(event_path, 'w') as output:
                json.dump(recorded['stage1_fixed_policy']['events'][0], output)
            fixed_policy_resume_options(SimpleNamespace(path='/data/lego'), path)
            os.remove(event_path)
            torch.save(state, path)
            broken = copy.deepcopy(state); del broken['optimizer']; torch.save(broken, path)
            with self.assertRaisesRegex(ValueError, 'full Stage 1'):
                fixed_policy_resume_options(SimpleNamespace(path='/data/lego'), path)
            broken = copy.deepcopy(state)
            broken['stage1_fixed_policy'] = {'events': [{'global_step': 3000, 'actual_added_faces': 2}], 'cumulative': 2}
            torch.save(broken, path)
            with self.assertRaisesRegex(ValueError, 'inconsistent'):
                fixed_policy_resume_options(SimpleNamespace(path='/data/lego'), path)
            broken['global_step'] = 3000
            broken['stage1_fixed_policy']['events'].append({'global_step': 3000, 'actual_added_faces': 2})
            broken['stage1_fixed_policy']['cumulative'] = 4
            torch.save(broken, path)
            with self.assertRaisesRegex(ValueError, 'duplicated'):
                fixed_policy_resume_options(SimpleNamespace(path='/data/lego'), path)


if __name__ == '__main__':
    unittest.main()
