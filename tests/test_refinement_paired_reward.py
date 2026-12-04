import unittest
import random
import gc
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from nerf.refinement_multiround import edge_costs
from nerf.refinement_paired_reward import compare_fixed_regions, face_roles, paired_reward


class OwningTrainer(SimpleNamespace):
    """Exercise the real Trainer's log ownership and destructor contract."""
    def log(self, *args, **kwargs):
        print(*args, file=self.log_ptr, **kwargs)
        self.log_ptr.flush()

    def __del__(self):
        if getattr(self, 'log_ptr', None):
            self.log_ptr.close()


def observation(faces, rgb, detail, valid):
    return dict(face=np.asarray(faces, dtype=np.int64), rgb=np.asarray(rgb, dtype=float),
                detail=np.asarray(detail, dtype=float), detail_valid=np.asarray(valid, dtype=bool))


class PairedRewardTest(unittest.TestCase):
    def test_audit_filters_only_control_metadata_not_rewards_or_discrete_actions(self):
        from scripts.compare_uv_resume import Comparison, trajectory_record
        import copy
        record = {'actions': np.array([True, False]), 'parent_face_id': np.array([0, 1]),
                  'paired_reward_diagnostics': {'paired_reward': np.array([.1, .2]),
                    'control': {'seconds': 1., 'cuda_peak_extra_bytes': 10,
                                'live_state_isolation': {'unchanged': True, 'changed': [],
                                    'before_sha256': {'model': 'a'}, 'after_sha256': {'model': 'a'}}}}}
        changed = copy.deepcopy(record)
        changed['paired_reward_diagnostics']['control']['seconds'] = 2.
        changed['paired_reward_diagnostics']['control']['live_state_isolation']['before_sha256']['model'] = 'b'
        c = Comparison(0., 0.); c.group('round', trajectory_record(record), trajectory_record(changed))
        self.assertFalse(c.failures)
        changed['paired_reward_diagnostics']['paired_reward'][0] += .01
        c = Comparison(0., 0.); c.group('round', trajectory_record(record), trajectory_record(changed))
        self.assertTrue(c.failures); self.assertFalse(c.exact_failures)
        changed['actions'][0] = False
        c = Comparison(1., 0.); c.group('round', trajectory_record(record), trajectory_record(changed))
        self.assertTrue(c.exact_failures)

    def test_passive_and_budget_rejected_can_overlap(self):
        event = {'edge_events': [{'requester_face': 0, 'added_faces': 2}],
                 'passive_faces': [1], 'request_status': {0: 'executed', 1: 'budget', 2: 'budget_not_considered'}}
        roles = face_roles(event, 4)
        np.testing.assert_array_equal(roles['active'], [1, 0, 0, 0])
        np.testing.assert_array_equal(roles['passive'], [0, 1, 0, 0])
        np.testing.assert_array_equal(roles['unsplit'], [0, 0, 1, 1])
        np.testing.assert_array_equal(roles['budget_rejected'], [0, 1, 0, 0])
        np.testing.assert_array_equal(roles['budget_not_considered'], [0, 0, 1, 0])

    def test_fixed_old_regions_and_child_ownership(self):
        before = observation([0, 0, 1, 1, -1, 1], [1]*6, [1]*6, [1]*6)
        control = observation([0, 0, 1, 0, -1, 1], [.6]*6, [.4]*6, [1, 0, 1, 1, 0, 1])
        refined = observation([0, 1, 2, 2, -1, 0], [.2]*6, [.1]*6, [1]*6)
        result = compare_fixed_regions([before], [control], [refined], [0, 0, 1], 2)
        np.testing.assert_array_equal(result['rgb']['count'], [2, 1])
        np.testing.assert_array_equal(result['detail']['count'], [1, 1])
        np.testing.assert_allclose(result['rgb']['improvement'], [.4, .4])
        np.testing.assert_allclose(result['detail']['improvement'], [.3, .3])
        self.assertEqual(result['exclusions']['control_owner_mismatch'], 1)
        self.assertEqual(result['exclusions']['refined_parent_mismatch'], 1)
        self.assertEqual(result['exclusions']['detail_missing_or_nonfinite'], 1)
        fixed = result['fixed_old_pixel_region']
        np.testing.assert_array_equal(fixed['rgb']['count'], [2, 3])
        np.testing.assert_array_equal(fixed['detail']['count'], [1, 3])
        np.testing.assert_array_equal(fixed['coverage']['control_changed_face'], [0, 1])
        np.testing.assert_array_equal(fixed['coverage']['refined_changed_parent'], [0, 1])

    def test_missing_is_not_zero_and_cost_charged_once(self):
        before = observation([0, 1], [0., 0.], [0., 0.], [1, 0])
        control = observation([0, 1], [0., 0.], [0., 0.], [1, 0])
        refined = observation([0, 1], [0., 0.], [0., 0.], [1, 0])
        result = compare_fixed_regions([before], [control], [refined], [0, 1], 2)
        event = {'edge_events': [{'requester_face': 0, 'added_faces': 2}], 'added_faces': 2}
        costs = edge_costs(event, 2)
        reward, components = paired_reward(result, costs, 0., 1., .1)
        np.testing.assert_array_equal(costs, [2, 0])
        self.assertAlmostEqual(reward[0], -.2)
        self.assertTrue(np.isnan(reward[1]))
        self.assertFalse(components['detail']['valid'][1])

    def test_nonfinite_and_invalid_mapping(self):
        row = observation([0], [np.nan], [0.], [1])
        result = compare_fixed_regions([row], [row], [row], [0], 1)
        self.assertTrue(result['rgb']['missing'][0])
        self.assertFalse(result['detail']['missing'][0])
        with self.assertRaisesRegex(ValueError, 'mapping'):
            compare_fixed_regions([row], [row], [row], [1], 1)
        with self.assertRaisesRegex(ValueError, 'same views'):
            compare_fixed_regions([row], [], [row], [0], 1)

    def test_fixed_region_keeps_rgb_when_mesh_is_lost_but_marks_detail_missing(self):
        before = observation([0, 0], [1., 1.], [.2, .2], [1, 1])
        control = observation([0, 0], [.6, .7], [.1, .1], [1, 1])
        refined = observation([-1, 0], [.9, .3], [0., .05], [0, 1])
        result = compare_fixed_regions([before], [control], [refined], [0], 1)
        fixed = result['fixed_old_pixel_region']
        self.assertEqual(fixed['rgb']['count'][0], 2)
        self.assertEqual(fixed['detail']['count'][0], 1)
        self.assertEqual(fixed['coverage']['refined_uncovered'][0], 1)
        self.assertEqual(fixed['coverage']['detail_missing'][0], 1)
        self.assertEqual(result['rgb']['count'][0], 1)


if __name__ == '__main__':
    unittest.main()


class PairedTrajectoryTest(unittest.TestCase):
    def test_five_step_control_and_ppo_resume(self):
        import os
        import tempfile
        import types
        from pathlib import Path
        from test_uv_ppo_integration import UVPPOTest, Dataset
        from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
        from scripts.compare_uv_resume import Comparison, audit_runs, compare_runs

        class Dataset8(Dataset):
            def collate(self, index):
                return {'index': index[0], 'images': torch.ones(1, 64, 4), 'H': 8, 'W': 8}

        def bind(t):
            fields = vars(t).copy()
            fields.pop('log', None)
            t = OwningTrainer(**fields)
            t.log_ptr = tempfile.TemporaryFile(mode='w+')
            def train_step(self, data):
                m = self.model
                scale = 1 + .01 * (float(torch.rand(())) + float(np.random.rand()) + random.random())
                return None, None, (scale * (m.uv_appearance.base_logits.sigmoid() - .8).square().mean() +
                                    (m.vertices_offsets - .1).square().mean() +
                                    m.uv_appearance.direction_coefficients.square().mean())
            def eval_step(self, data):
                m = self.model
                m.triangles_errors_id = (torch.arange(8).expand(8, 8) >= 4).long()
                m.refinement_alpha = torch.ones(8, 8)
                value = m.uv_appearance.base_logits.sigmoid().mean()
                return value.expand(8, 8, 3), None, torch.ones(8, 8, 3), None
            def post_train_step(self):
                pass
            for name, method in [('train_step', train_step), ('eval_step', eval_step), ('post_train_step', post_train_step)]:
                setattr(t, name, types.MethodType(method, t))
            return t

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); stage0 = root / 'stage0'; mesh = root / 'mesh'
            stage0.write_text('stage0'); mesh.write_text('mesh')
            def make(path, resume='', stop=0, enabled=True):
                t = bind(UVPPOTest().trainer(str(path), 'scratch', str(mesh), str(resume), rounds=3))
                o = t.opt
                o.stage, o.refine_mode, o.bound, o.ind_dim, o.gui = 1, 'local', 1, 0, False
                o.refine_multiround, o.stage0_checkpoint = True, str(stage0)
                o.refine_ppo_bootstrap_steps, o.refine_multiround_horizon = 2, 3
                o.refine_selection_views, o.refine_evaluation_views = [0], [1]
                o.refine_ppo_baseline = 'critic'
                o.refine_experiment_steps = 5
                o.refine_fft_detail, o.refine_fft_detail_window = True, 'paired'
                o.refine_paired_reward, o.refine_ppo_reward_source = enabled, 'paired' if enabled else 'original'
                o.refine_multiround_detail_weight = .5 if enabled else 0.
                o.refine_uv_alternate_steps, o.refine_uv_pre_steps = 1, 2
                o.refine_uv_alternate_lr, o.refine_uv_solver = .01, 'lbfgs'
                o.refine_stop_after_round = stop
                o.refine_uv_resume_audit = bool(resume)
                t.fp16 = o.fp16 = True
                t.scaler = torch.amp.GradScaler('cpu', enabled=True)
                t.uv_joint_initialization = {'version': 'test'}
                return t
            data = Dataset8()
            source = root / 'source'
            run_ppo_bootstrap(make(source, stop=1), data, data)
            bootstrap = source / 'bootstrap_stage1.pt'
            full = root / 'full'; partial = root / 'partial'; original = root / 'original'; repeat = root / 'repeat'
            full_trainer = make(full, bootstrap)
            run_ppo_bootstrap(full_trainer, data, data)
            gc.collect()
            self.assertFalse(full_trainer.log_ptr.closed)
            full_trainer.log('writable after multiple control branches')
            from nerf.refinement_paired_reward import run_control
            import copy
            import io
            import weakref
            writer = full_trainer.writer = io.StringIO()
            full_trainer.ema = {'sentinel': [42]}
            saved = copy.deepcopy((full_trainer.model.state_dict(), full_trainer.optimizer.state_dict(),
                                   full_trainer.lr_scheduler.state_dict(), full_trainer.scaler.state_dict()))
            rng = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
            captured = []
            def failing_observation(branch, dataset, views):
                self.assertFalse(hasattr(branch, 'log_ptr'))
                self.assertFalse(hasattr(branch, 'writer'))
                self.assertFalse(hasattr(branch, 'ema'))
                captured.append(weakref.ref(branch.model))
                raise RuntimeError('simulated observation failure')
            state = {'ema': np.zeros(len(full_trainer.model.vertices)),
                     'seen': np.zeros(len(full_trainer.model.vertices), dtype=bool)}
            with self.assertRaisesRegex(RuntimeError, 'simulated observation failure'):
                run_control(full_trainer, data, [0], 1, [0], [0], state, .9, 0, failing_observation)
            gc.collect()
            self.assertIsNone(captured[0]())
            self.assertFalse(full_trainer.log_ptr.closed)
            full_trainer.log('writable after failed control')
            self.assertFalse(writer.closed)
            self.assertEqual(full_trainer.ema, {'sentinel': [42]})
            self.assertEqual(rng[0], random.getstate())
            self.assertEqual(rng[1][0], np.random.get_state()[0])
            np.testing.assert_array_equal(rng[1][1], np.random.get_state()[1])
            self.assertEqual(rng[1][2:], np.random.get_state()[2:])
            torch.testing.assert_close(rng[2], torch.get_rng_state(), atol=0, rtol=0)
            current = (full_trainer.model.state_dict(), full_trainer.optimizer.state_dict(),
                       full_trainer.lr_scheduler.state_dict(), full_trainer.scaler.state_dict())
            state_check = Comparison(0., 0.); state_check.group('live_state', saved, current)
            self.assertFalse(state_check.failures, state_check.failures)
            run_ppo_bootstrap(make(partial, bootstrap, stop=1), data, data)
            from nerf.refinement_rl import file_sha256
            stopped = partial / 'trajectory.pt'
            stopped_hash = file_sha256(str(stopped))
            incompatible = torch.load(stopped, map_location='cpu', weights_only=False)
            incompatible['scaler'] = {}
            incompatible['precision']['grad_scaler_enabled'] = False
            mismatch_path = root / 'incompatible_trajectory.pt'
            torch.save(incompatible, mismatch_path)
            with self.assertRaisesRegex(ValueError, 'PPO trajectory precision/GradScaler mismatch'):
                run_ppo_bootstrap(make(partial, mismatch_path), data, data)
            self.assertEqual(stopped_hash, file_sha256(str(stopped)))
            run_ppo_bootstrap(make(partial, partial / 'trajectory.pt'), data, data)
            run_ppo_bootstrap(make(repeat, bootstrap), data, data)
            run_ppo_bootstrap(make(original, bootstrap, enabled=False), data, data)
            a, b, c = [torch.load(p / 'trajectory.pt', map_location='cpu', weights_only=False)
                       for p in (full, partial, original)]
            self.assertEqual(a['global_step'], 17)
            self.assertEqual(len(a['ppo_history']), 1)
            audit = audit_runs(str(full / 'trajectory.pt'), str(repeat / 'trajectory.pt'), str(partial / 'trajectory.pt'))
            self.assertEqual(audit['verdict'], 'match', audit)
            self.assertTrue(audit['restart']['restored']['match'])
            for group in ('model', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'ppo_rng_state',
                          'generator_state', 'triangles', 'vertex_mapping', 'transitions',
                          'uv_state.uv_vertices', 'uv_state.uv_faces', 'uv_state.appearance', 'rounds.paired_rewards'):
                self.assertEqual(audit['restart']['restored']['groups'][group]['failures'], 0, group)
            self.assertGreater(a['ppo_history'][0]['batch']['valid_actor_samples'], 0)
            # Even equal trajectory scalers must match the shared bootstrap at round zero.
            initial = torch.load(full / 'audit_round_0000.pt', map_location='cpu', weights_only=False)
            initial['scaler'] = {}
            initial.pop('precision', None)  # Reproduce a legacy audit without precision metadata.
            changed_a, changed_b = root / 'initial_a.pt', root / 'initial_b.pt'
            torch.save(initial, changed_a); torch.save(initial, changed_b)
            mismatch = compare_runs(str(changed_a), str(changed_b), open_round=0)
            self.assertFalse(mismatch['match'])
            self.assertGreater(mismatch['groups']['start_0.bootstrap.scaler']['failures'], 0)
            self.assertGreater(mismatch['groups']['start_1.bootstrap.scaler']['failures'], 0)
            self.assertEqual(mismatch['scaler_diagnostics']['initial_scaler_equals_bootstrap'], [False, False])
            self.assertTrue(mismatch['scaler_diagnostics']['bootstrap']['grad_scaler_enabled'])
            self.assertFalse(mismatch['scaler_diagnostics']['trajectories'][0]['grad_scaler_enabled'])
            for transition in a['transitions']:
                p = transition['paired_reward_diagnostics']
                np.testing.assert_allclose(transition['reward'], p['paired_reward'], equal_nan=True)
                self.assertEqual(len(transition['training_indices']), 5)
                self.assertEqual(int(transition['costs'].sum()), transition['event']['added_faces'])
                self.assertIsNone(p['control']['cuda_peak_extra_bytes'])
                self.assertGreaterEqual(p['control']['seconds'], 0.)
                self.assertEqual(p['control']['training_losses']['uv']['solver'], 'lbfgs')
                self.assertIn('fixed_old_pixel_region', p)
                self.assertIn('common_owner_diagnostic', p)
                self.assertGreater(p['valid_face_counts']['fixed_region_detail'], 0)
                self.assertTrue(p['control']['live_state_isolation']['unchanged'])
                for decision in transition['ppo_decisions']:
                    credit = decision['credit_breakdown']
                    self.assertEqual(credit['target'], decision['target'])
                    self.assertEqual(credit['normalized_advantage'], decision['advantage'])
                    if credit['target'] is not None:
                        total = credit['requester']['lineage_return'] + sum(
                            x['lineage_return'] for x in credit['passive_neighbors'] if x['included_in_target'])
                        self.assertAlmostEqual(credit['target'], total)
                        self.assertIsInstance(credit['requester']['detail_missing'], bool)
                        self.assertIsInstance(credit['requester']['detail_valid_pixels'], int)
            for key in ('model', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'policy', 'policy_optimizer'):
                check = Comparison(0., 0.); check.group(key, a[key], b[key]); self.assertFalse(check.failures, check.failures)
            # Control is isolated: changing only reward selection leaves geometry/atlas
            # and random training order unchanged before the end-of-segment PPO update.
            for key in ('model', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'generator_state', 'ppo_rng_state'):
                check = Comparison(0., 0.); check.group(key, a[key], c[key]); self.assertFalse(check.failures, check.failures)
            self.assertEqual([x['training_indices'] for x in a['transitions']], [x['training_indices'] for x in c['transitions']])
            pre_a, pre_c = [torch.load(p / 'audit_round_0003.pt', map_location='cpu', weights_only=False)
                            for p in (full, original)]
            for key in ('policy', 'policy_optimizer', 'ppo_critic', 'generator_state', 'ppo_rng_state'):
                check = Comparison(0., 0.); check.group(key, pre_a[key], pre_c[key]); self.assertFalse(check.failures, check.failures)
            original_with_control = root / 'original_with_control'
            trainer = make(original_with_control, bootstrap)
            trainer.opt.refine_ppo_reward_source = 'original'
            run_ppo_bootstrap(trainer, data, data)
            original_state = torch.load(original_with_control / 'trajectory.pt', map_location='cpu', weights_only=False)
            for transition in original_state['transitions']:
                info = transition['paired_reward_diagnostics']
                np.testing.assert_allclose(transition['reward'], info['original_reward'], equal_nan=True)
