import copy
import random
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
from nerf.refinement_multiround import lineage_returns
from nerf.refinement_uv_evaluation import _state_hash
from nerf.refinement_rl import file_sha256
from scripts.compare_uv_resume import Comparison, trajectory_record
import test_uv_ppo_integration


class Dataset8(test_uv_ppo_integration.Dataset):
    def collate(self, index):
        return {'index': index[0], 'images': torch.ones(1, 64, 4), 'H': 8, 'W': 8}


def train_step(self, data):
    model = self.model
    scale = 1 + .01 * (float(torch.rand(())) + float(np.random.rand()) + random.random())
    return None, None, (scale * (model.uv_appearance.base_logits.sigmoid() - .8).square().mean() +
                        (model.vertices_offsets - .1).square().mean() +
                        model.uv_appearance.direction_coefficients.square().mean())


def eval_step(self, data):
    model = self.model
    model.triangles_errors_id = (torch.arange(8).expand(8, 8) >= 4).long()
    model.refinement_alpha = torch.ones(8, 8)
    value = model.uv_appearance.base_logits.sigmoid().mean()
    return value.expand(8, 8, 3), None, torch.ones(8, 8, 3), None


def post_train_step(self):
    pass


class PairedEpisodesTest(unittest.TestCase):
    def test_two_episode_capacity_paired_lbfgs_resume(self):
        from nerf import refinement_uv_episodes
        from nerf.refinement_fft import FFT_CAPACITY_FEATURE_VERSION, FFT_CAPACITY_POLICY_VERSION, FFT_CAPACITY_CRITIC_VERSION
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stage0 = root / 'stage0'; mesh = root / 'mesh'
            stage0.write_text('stage0'); mesh.write_text('mesh')
            def make(path, source='', *, multi=True):
                trainer = test_uv_ppo_integration.UVPPOTest().trainer(str(path), 'scratch', str(mesh), str(source), rounds=3)
                for name, method in [('train_step', train_step), ('eval_step', eval_step), ('post_train_step', post_train_step)]:
                    setattr(trainer, name, types.MethodType(method, trainer))
                opt = trainer.opt
                opt.stage, opt.refine_mode, opt.bound, opt.ind_dim, opt.gui = 1, 'local', 1, 0, False
                opt.refine_multiround, opt.stage0_checkpoint = True, str(stage0)
                opt.refine_ppo_bootstrap_steps, opt.refine_multiround_horizon = 2, 3
                opt.refine_selection_views, opt.refine_evaluation_views = [0], [1]
                opt.refine_ppo_baseline, opt.refine_experiment_steps = 'critic', 5
                opt.refine_fft_detail, opt.refine_fft_detail_window = True, 'paired_capacity'
                opt.refine_paired_reward, opt.refine_ppo_reward_source = True, 'paired'
                opt.refine_multiround_detail_weight = .5
                opt.refine_uv_alternate_steps, opt.refine_uv_pre_steps = 1, 2
                opt.refine_uv_alternate_lr, opt.refine_uv_solver = .01, 'lbfgs'
                opt.refine_ppo_episodes_per_update = 2 if multi else 1
                opt.refine_ppo_episode_updates = 1
                opt.refine_stop_after_round = 0 if multi else 1
                opt.refine_uv_resume_audit = False
                trainer.fp16 = opt.fp16 = True
                trainer.scaler = torch.amp.GradScaler('cpu', enabled=True)
                trainer.uv_joint_initialization = {'version': 'test'}
                return trainer
            data = Dataset8()
            source = root / 'source'; run_ppo_bootstrap(make(source, multi=False), data, data)
            bootstrap = source / 'bootstrap_stage1.pt'
            continuous_dir, interrupted_dir = root / 'continuous', root / 'interrupted'
            continuous = run_ppo_bootstrap(make(continuous_dir, bootstrap), data, data)
            real_save = refinement_uv_episodes._save
            def interrupt(path, progress):
                real_save(path, progress)
                if (str(path).endswith('episodes.pt') and progress['next_episode'] == 2 and
                        progress.get('active') is not None and len(progress['active']['transitions']) == 1):
                    raise RuntimeError('stop after second episode round one')
            with mock.patch.object(refinement_uv_episodes, '_save', side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, 'stop after second episode'):
                    run_ppo_bootstrap(make(interrupted_dir, bootstrap), data, data)
            checkpoint = interrupted_dir / 'episodes.pt'
            partial = torch.load(checkpoint, map_location='cpu', weights_only=False)
            self.assertEqual(len(partial['pending']), 1)
            self.assertEqual(len(partial['active']['transitions']), 1)
            self.assertEqual(partial['updates'], [])
            for key in ('policy', 'ppo_critic', 'policy_optimizer', 'uv_state', 'mesh_optimizer',
                        'mesh_scheduler', 'scaler', 'generator_state', 'ppo_rng_state', 'episode_start'):
                self.assertIn(key, partial['active'])
            for label, mutation, expected in (
                    ('feature', lambda x: x['active']['config'].__setitem__('texture_feature_version', 'wrong'), 'Texture feature version mismatch'),
                    ('graph', lambda x: x['active']['transitions'][0]['policy_graph'].__setitem__('texture_feature_version', 'wrong'), 'Texture feature version mismatch in saved episode trajectory'),
                    ('actor', lambda x: x['active']['policy'].__setitem__('node_encoder.weight', torch.zeros(32, 15)), 'active episode policy weights do not match'),
                    ('pending', lambda x: x['pending'][0].__setitem__('sampled_optimizer_sha256', '0' * 64), 'Pending episode sampling policy, critic or optimizer differs'),
                    ('bootstrap', lambda x: x['config'].__setitem__('bootstrap_sha256', '0' * 64), 'configuration or source hashes differ')):
                bad_dir = root / ('bad_' + label); bad_dir.mkdir()
                bad_file = bad_dir / 'episodes.pt'
                bad = copy.deepcopy(partial); mutation(bad); torch.save(bad, bad_file)
                checksum = file_sha256(str(bad_file))
                with self.assertRaisesRegex(ValueError, expected):
                    run_ppo_bootstrap(make(bad_dir, bad_file), data, data)
                self.assertEqual(checksum, file_sha256(str(bad_file)))
            bad_precision = make(interrupted_dir, checkpoint)
            bad_precision.fp16 = bad_precision.opt.fp16 = False
            bad_precision.scaler = torch.amp.GradScaler('cpu', enabled=False)
            with self.assertRaisesRegex(ValueError, 'Episode UV bootstrap precision/GradScaler mismatch'):
                run_ppo_bootstrap(bad_precision, data, data)
            resumed = run_ppo_bootstrap(make(interrupted_dir, checkpoint), data, data)
            self.assertEqual(len(resumed['updates']), 1)
            self.assertEqual(len(resumed['completed_episodes']), 2)
            self.assertEqual(resumed['pending'], []); self.assertIsNone(resumed['active'])
            self.assertEqual(resumed['updates'][0]['episode_ids'], [1, 2])
            self.assertGreater(resumed['updates'][0]['batch']['valid_actor_samples'], 0)
            self.assertEqual(sum(resumed['updates'][0]['episode_actor_samples']), resumed['updates'][0]['batch']['valid_actor_samples'])
            for key in ('policy_state', 'last_generator_state', 'last_rng_state', 'scaler'):
                c = Comparison(0., 0.); c.group(key, continuous[key], resumed[key]); self.assertFalse(c.failures, c.failures)
            for left, right in zip(continuous['completed_episodes'], resumed['completed_episodes']):
                self.assertEqual(left['seed'], right['seed'])
                self.assertEqual(left['bootstrap_sha256'], right['bootstrap_sha256'])
                self.assertTrue(right['bootstrap_start']['exact_match'])
                self.assertEqual(right['bootstrap_start']['bootstrap_state_sha256'], right['bootstrap_start']['restored_state_sha256'])
                self.assertGreater(right['valid_actor_samples'], 0)
                self.assertEqual(len(right['rounds']), 3)
                self.assertTrue(all(len(row['training_indices']) == 5 for row in right['rounds']))
                self.assertTrue(all(row['uv']['solver'] == 'lbfgs' for row in right['rounds']))
                self.assertTrue(all(row['control_live_state_isolation']['unchanged'] for row in right['rounds']))
                self.assertTrue(any(row['uv']['accepted'] > 0 for row in right['rounds']))
                self.assertTrue(all(row['valid_reward_faces'] > 0 for row in right['rounds']))
                expected_returns = lineage_returns(right['transitions'], .9)
                for expected, recorded in zip(expected_returns, right['lineage_returns']):
                    np.testing.assert_allclose(expected, recorded, equal_nan=True)
                for a, b in zip(left['transitions'], right['transitions']):
                    self.assertEqual(b['policy_graph']['texture_feature_version'], FFT_CAPACITY_FEATURE_VERSION)
                    self.assertEqual(b['policy_graph']['node_features'].shape[1], 21)
                    np.testing.assert_allclose(b['reward'], b['paired_reward_diagnostics']['paired_reward'], equal_nan=True)
                    self.assertTrue(b['ppo_decisions'])
                    control = b['paired_reward_diagnostics']['control']
                    self.assertEqual(control['training_indices'], b['training_indices'])
                    self.assertEqual(control['training_seed'], right['training_seeds'][b['round'] - 1])
                    self.assertEqual(control['selection_views'], right['selection_views'])
                    self.assertEqual(control['reward_views'], right['reward_views'])
                    for decision in b['ppo_decisions']:
                        credit = decision['credit_breakdown']
                        self.assertEqual(decision['target'], credit['target'])
                        self.assertEqual(decision['advantage'], credit['normalized_advantage'])
                    c = Comparison(0., 0.); c.group('transition', trajectory_record(a), trajectory_record(b))
                    self.assertFalse(c.failures, c.failures)
            archive = torch.load(interrupted_dir / resumed['updates'][0]['archive'], map_location='cpu', weights_only=False)
            self.assertEqual(archive['episodes'][0]['bootstrap_sha256'], archive['episodes'][1]['bootstrap_sha256'])
            self.assertEqual(archive['episodes'][0]['sampled_policy_sha256'], archive['episodes'][1]['sampled_policy_sha256'])
            self.assertEqual(archive['episodes'][0]['policy_initialization']['actor']['source'], 'random')
            self.assertEqual(archive['episodes'][1]['policy_initialization']['actor']['source'], 'episode_carried')
            self.assertEqual(partial['active']['config']['policy_architecture'], FFT_CAPACITY_POLICY_VERSION)
            self.assertEqual(partial['active']['config']['ppo']['critic_architecture'], FFT_CAPACITY_CRITIC_VERSION)
            incompatible = make(interrupted_dir, checkpoint)
            incompatible.opt.refine_multiround_detail_weight = .8
            with self.assertRaisesRegex(ValueError, 'configuration or source hashes differ'):
                run_ppo_bootstrap(incompatible, data, data)
            orphan_dir = root / 'orphaned_batch'
            def interrupt_after_archive(path, progress):
                real_save(path, progress)
                if str(path).endswith('batch_0001.pt'):
                    raise RuntimeError('stop after archive before commit')
            with mock.patch.object(refinement_uv_episodes, '_save', side_effect=interrupt_after_archive):
                with self.assertRaisesRegex(RuntimeError, 'stop after archive'):
                    run_ppo_bootstrap(make(orphan_dir, bootstrap), data, data)
            orphan = orphan_dir / 'batch_0001.pt'; orphan_hash = file_sha256(str(orphan))
            retried = run_ppo_bootstrap(make(orphan_dir, orphan_dir / 'episodes.pt'), data, data)
            self.assertEqual(orphan_hash, file_sha256(str(orphan)))
            self.assertEqual(retried['updates'][0]['archive'], 'batch_0001_retry_0001.pt')
            self.assertEqual(len(retried['completed_episodes']), 2)
            for key in ('policy_state', 'last_generator_state', 'last_rng_state'):
                c = Comparison(0., 0.); c.group(key, continuous[key], retried[key]); self.assertFalse(c.failures, c.failures)


if __name__ == '__main__':
    unittest.main()
