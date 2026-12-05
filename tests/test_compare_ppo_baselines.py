import copy
import hashlib
import os
import tempfile
import unittest

from scripts.compare_ppo_baselines import compare
from scripts.make_loo_short_command import build


class ComparisonTest(unittest.TestCase):
    def test_new_command_copies_configuration_and_hashes(self):
        with tempfile.TemporaryDirectory() as root:
            def make(name):
                path = os.path.join(root, name)
                with open(path, 'wb') as f: f.write(name.encode())
                return path, hashlib.sha256(name.encode()).hexdigest()
            stage, sh = make('stage'); mesh, mh = make('mesh'); actor, ah = make('actor')
            report = {'method': 'ppo', 'training_steps': 6000, 'stage0_checkpoint': stage,
                      'stage0_sha256': sh, 'initial_mesh': mesh, 'initial_mesh_sha256': mh,
                      'policy_initialization': {'actor_init': actor, 'actor_init_sha256': ah},
                      'configuration': {'path': '/data', 'workspace': '/old', 'refine_experiment_output': '/oldout',
                                        'seed': 9, 'lambda_image_grad': .1, 'refine_selection_views': [1, 2],
                                        'refine_ppo_init_critic': '/oldcritic', 'stage1_short_compare': True}}
            cmd = build(report, root + '/new', root + '/out')
            self.assertEqual(cmd[cmd.index('--refine_ppo_baseline')+1], 'leave_one_out')
            self.assertEqual(cmd[cmd.index('--refine_ppo_init_actor')+1], actor)
            self.assertNotIn('--refine_ppo_init_critic', cmd)
            self.assertEqual(cmd[cmd.index('--lambda_image_grad')+1], '0.1')
            self.assertEqual(cmd[cmd.index('--seed')+1], '9')
            with open(actor, 'wb') as f: f.write(b'wrong')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                build(report, root + '/new', root + '/out')

    def test_comparison_rejects_mismatch(self):
        common = {'method': 'ppo', 'training_steps': 6000, 'stage0_sha256': 's', 'initial_mesh_sha256': 'm',
                  'metric_definition': 'val', 'validation_image_count': 100, 'training_sample_order': 'seeded',
                  'configuration': {'seed': 2}, 'policy_initialization': {'actor_init_sha256': 'a'},
                  'refinement_events': [{'global_step': 1000}]}
        loo = copy.deepcopy(common); loo['ppo_baseline'] = 'leave_one_out'
        self.assertEqual(compare(common, loo)['actor_init_sha256'], 'a')
        loo['configuration']['seed'] = 3
        with self.assertRaisesRegex(ValueError, 'settings differ'):
            compare(common, loo)


if __name__ == '__main__': unittest.main()
