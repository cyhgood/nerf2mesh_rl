import copy
import json
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from meshutils import subdivide_longest_edges
from nerf.refinement_candidates import FEATURE_VERSION
from nerf.refinement_gnn import RankedTextureFacePolicy, RANK_POLICY_VERSION
from nerf.refinement_ppo import FaceValueGNN
from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
from nerf.refinement_experiment import _train_branch
from nerf.refinement_texture import TEXTURE_FEATURE_VERSION
from nerf.stage1_short_comparison import REFINEMENT_STEPS, training_indices, next_round_steps
from nerf import refinement_multiround
from scripts.compare_short_stage1 import compare_reports
from test_stage1_silhouette import load_methods


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        self.triangles = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
        self.vertices_offsets = torch.nn.Parameter(torch.zeros_like(self.vertices))
        self.color = torch.nn.Parameter(torch.tensor(.4))
        self.v_cumsum = np.array([0, 4]); self.f_cumsum = np.array([0, 2])
        self.triangles_errors = torch.zeros(2); self.triangles_errors_cnt = torch.zeros(2)
        self.parent_face_id = None
    def refine_and_decimate(self, export_mesh, candidate_order, max_added_faces, decision_fn=None):
        mask = np.isin(np.arange(len(self.triangles)), candidate_order)
        vertices, faces, parents, event = subdivide_longest_edges(
            (self.vertices + self.vertices_offsets).detach().numpy(), self.triangles.numpy(), mask, True,
            candidate_order, max_added_faces, decision_fn)
        self.vertices = torch.tensor(vertices); self.triangles = torch.tensor(faces, dtype=torch.int32)
        self.vertices_offsets = torch.nn.Parameter(torch.zeros_like(self.vertices))
        self.v_cumsum = np.array([0, len(vertices)]); self.f_cumsum = np.array([0, len(faces)])
        self.parent_face_id = torch.as_tensor(parents); self.refinement_event = event


class Dataset:
    poses = [0, 1]
    images = torch.ones(1)
    def __init__(self, split='train'):
        self.split = split
    def collate(self, index):
        return {'index': index[0], 'images': torch.ones(1, 3, 4), 'H': 1, 'W': 3, 'split': self.split}
    def dataloader(self): return self


class ShortComparisonTest(unittest.TestCase):
    def test_warmup_training_uses_same_samples_and_random_values(self):
        train_epoch, = load_methods('nerf/utils.py', 'Trainer', ['train_one_epoch'], {'torch': torch, 'np': np})
        class SmallModel(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.value = torch.nn.Parameter(torch.tensor(.2)); self.cuda_ray = False
        class TrainingData:
            poses = list(range(7))
            def collate(self, index): return {'index': index[0]}
        class Loader(list): pass
        data = TrainingData(); loader = Loader([None] * 5); loader._data = data
        def make():
            model = SmallModel()
            opt = SimpleNamespace(stage=1, refine=False, update_extra_interval=16, stage1_full_report=False,
                                  stage1_short_compare=True, seed=8)
            optimizer_fn = lambda m: torch.optim.SGD(m.parameters(), lr=.01)
            scheduler_fn = lambda optimizer: torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
            optimizer = optimizer_fn(model)
            tr = SimpleNamespace(model=model, opt=opt, optimizer=optimizer, optimizer_fn=optimizer_fn,
                lr_scheduler=scheduler_fn(optimizer), lr_scheduler_fn=scheduler_fn,
                scaler=torch.cuda.amp.GradScaler(enabled=False), global_step=0, epoch=1, local_rank=1,
                world_size=1, report_metric_at_train=False, ema=None, fixed_stage1_policy=None,
                stats={'loss': []}, scheduler_update_every_step=True, post_train_step=lambda: None,
                log=lambda *args, **kwargs: None)
            seen = []
            def step(batch):
                background = torch.rand(1)
                seen.append((batch['index'], float(background)))
                return None, None, (model.value - batch['index'] * .1 - background).square().sum()
            tr.train_step = step
            return tr, seen
        regular, regular_seen = make()
        train_epoch(regular, loader)
        ppo, ppo_seen = make()
        _train_branch(ppo, data, training_indices(8, 7, 0, 5), 8)
        self.assertEqual(regular_seen, ppo_seen)
        torch.testing.assert_close(regular.model.value, ppo.model.value, atol=0, rtol=0)

    def test_schedule_and_shared_sample_sequence(self):
        self.assertEqual([next_round_steps(i, step) for i, step in enumerate(REFINEMENT_STEPS)], [500] * 7 + [1500])
        chunks = [(0, 1000)] + [(step, REFINEMENT_STEPS[i + 1] if i < 7 else 6000) for i, step in enumerate(REFINEMENT_STEPS)]
        combined = sum((training_indices(3, 100, a, b) for a, b in chunks), [])
        self.assertEqual(combined, training_indices(3, 100, 0, 6000))
        with self.assertRaisesRegex(ValueError, 'requires step'):
            next_round_steps(0, 999)

    def test_report_comparability_and_budget(self):
        options = {'path': '/lego', 'seed': 0, 'iters': 6000, 'lr': .01}
        base = {'method': 'original', 'training_steps': 6000, 'stage0_sha256': 'a', 'initial_mesh_sha256': 'b',
                'validation_image_count': 100, 'metric_definition': 'val', 'configuration': options,
                'training_sample_order': 'shared', 'validation_metrics': {'PSNRMeter': 1, 'SSIMMeter': 2, 'LPIPSMeter': 3},
                'refinement_events': [{'global_step': s, 'actual_added_faces': None} for s in REFINEMENT_STEPS]}
        fixed = copy.deepcopy(base); fixed['method'] = 'fixed_gnn'
        ppo = copy.deepcopy(base); ppo['method'] = 'ppo'
        for branch in (fixed, ppo):
            for event in branch['refinement_events']: event['actual_added_faces'] = 750
        self.assertEqual(len(compare_reports([base, fixed, ppo])['branches']), 3)
        ppo['refinement_events'][0]['actual_added_faces'] = 751
        with self.assertRaisesRegex(ValueError, 'budget'):
            compare_reports([base, fixed, ppo])
        ppo['refinement_events'][0]['actual_added_faces'] = 750
        ppo['configuration']['lambda_sil'] = .1
        with self.assertRaisesRegex(ValueError, 'settings differ'):
            compare_reports([base, fixed, ppo])

    def test_eight_rounds_four_updates_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            stage0 = os.path.join(root, 'stage0'); mesh = os.path.join(root, 'mesh'); source = os.path.join(root, 'source.pt')
            for path in (stage0, mesh):
                with open(path, 'w') as output: output.write(path)
            cfg = {'checkpoint_sha256': 'a', 'mesh_sha256': 'b', 'feature_version': FEATURE_VERSION,
                   'policy_type': 'gnn', 'policy_architecture': RANK_POLICY_VERSION,
                   'texture_feature_version': TEXTURE_FEATURE_VERSION, 'action_mode': 'categorical',
                   'allow_stop': False, 'options': {'refine_candidate_mode': 'hybrid'}, 'ppo': {}}
            torch.manual_seed(2)
            torch.save({'config': cfg, 'policy': RankedTextureFacePolicy().state_dict(),
                        'ppo_critic': FaceValueGNN().state_dict()}, source)
            observed_splits = []
            evaluated_splits = []
            def trainer_for(output, resume=''):
                opt = SimpleNamespace(stage=1, refine=True, refine_mode='local', bound=1, ind_dim=0, gui=False,
                    train_split='train', stage1_short_compare=True, refine_update_method='ppo', refine_multiround=True,
                    refine_rl=True, refine_compare_random=False, refine_rl_eval=False, refine_policy='gnn',
                    refine_action_mode='categorical', refine_candidate_mode='hybrid', refine_face_budget=750,
                    refine_multiround_rounds=2, refine_multiround_horizon=2, refine_ppo_epochs=2,
                    refine_ppo_bootstrap_steps=1000, refine_experiment_steps=500, refine_rl_lr=.001,
                    refine_multiround_gamma=.9, refine_multiround_sil_weight=1., refine_multiround_rgb_weight=1.,
                    refine_multiround_face_cost=.001, stage0_checkpoint=stage0, mesh=mesh, ckpt='scratch', seed=3,
                    refine_selection_views=[0], refine_evaluation_views=[0], refine_rl_reward_views=[0],
                    refine_ppo_init_actor=source, refine_ppo_init_critic=source,
                    refine_experiment_output=output, refine_multiround_resume=resume)
                model = Model(); optimizer_fn = lambda m: torch.optim.Adam(m.parameters(), lr=.01)
                scheduler_fn = lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda _: 1.)
                optimizer = optimizer_fn(model)
                trainer = SimpleNamespace(opt=opt, model=model, optimizer=optimizer, optimizer_fn=optimizer_fn,
                    lr_scheduler=scheduler_fn(optimizer), lr_scheduler_fn=scheduler_fn, device=torch.device('cpu'),
                    scaler=torch.cuda.amp.GradScaler(enabled=False), global_step=0, workspace=output,
                    criterion=torch.nn.SmoothL1Loss(reduction='none'), log=lambda *args: None)
                def eval_step(data):
                    observed_splits.append(data['split'])
                    trainer.model.triangles_errors_id = torch.tensor([[0, min(1, len(trainer.model.triangles)-1), -1]])
                    trainer.model.refinement_alpha = torch.tensor([[.6, .8, 0.]])
                    return torch.full((1, 3, 3), float(trainer.model.color.detach())), None, torch.ones(1, 3, 3), None
                trainer.eval_step = eval_step
                def evaluate(loader):
                    evaluated_splits.append(loader.split)
                    trainer.last_evaluation_metrics = {'PSNRMeter': 1., 'SSIMMeter': .5, 'LPIPSMeter': .2}
                trainer.evaluate = evaluate
                return trainer
            observed_intervals = []
            def fake_train(trainer, dataset, indices, seed, vertex_state=None, ema_beta=.9):
                start = trainer.global_step
                self.assertEqual(indices, training_indices(trainer.opt.seed, len(dataset.poses), start, start + len(indices)))
                observed_intervals.append((start, start + len(indices)))
                trainer.optimizer = trainer.optimizer_fn(trainer.model)
                trainer.lr_scheduler = trainer.lr_scheduler_fn(trainer.optimizer)
                with torch.no_grad(): trainer.model.color.add_(len(indices) * 1e-6)
                trainer.global_step += len(indices)
                if vertex_state is not None:
                    vertex_state['seen'][:] = True
                    vertex_state['ema'][:] = .01
                return {}
            metric_module = types.ModuleType('nerf.utils')
            metric_module.PSNRMeter = metric_module.SSIMMeter = lambda *args, **kw: object()
            metric_module.LPIPSMeter = lambda *args, **kw: object()
            train, val = Dataset('train'), Dataset('val')
            bad_critic = os.path.join(root, 'incompatible_critic.pt')
            torch.save({'config': cfg, 'policy': RankedTextureFacePolicy().state_dict()}, bad_critic)
            invalid = trainer_for(os.path.join(root, 'invalid_source'))
            invalid.opt.refine_ppo_init_critic = bad_critic
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=AssertionError('must validate before warmup')):
                with self.assertRaisesRegex(ValueError, 'critic source'):
                    run_ppo_bootstrap(invalid, train, val)
            self.assertFalse(os.path.exists(invalid.opt.refine_experiment_output))
            full_dir = os.path.join(root, 'full')
            full = trainer_for(full_dir)
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=fake_train), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(full, train, val)
            with open(os.path.join(full_dir, 'short_stage1_report.json')) as f: report = json.load(f)
            self.assertEqual(full.global_step, 6000)
            self.assertEqual([e['global_step'] for e in report['refinement_events']], list(REFINEMENT_STEPS))
            self.assertEqual(len(report['ppo_batches']), 4)
            self.assertTrue(observed_splits and set(observed_splits) == {'train'})
            self.assertEqual(evaluated_splits, ['val'])
            self.assertTrue(all(len(batch['epochs']) == 2 for batch in report['ppo_batches']))
            self.assertEqual(observed_intervals, [(0, 1000)] + [(s, REFINEMENT_STEPS[i+1] if i < 7 else 6000) for i, s in enumerate(REFINEMENT_STEPS)])
            full_state = torch.load(os.path.join(full_dir, 'trajectory.pt'), map_location='cpu')
            # Old checkpoints predate an explicit baseline_mode field.
            legacy_state = copy.deepcopy(full_state)
            legacy_state['config']['ppo'].pop('baseline_mode')
            legacy_path = os.path.join(full_dir, 'legacy_critic.pt')
            torch.save(legacy_state, legacy_path)
            legacy_resume = trainer_for(full_dir, legacy_path)
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=AssertionError('repeated bootstrap')), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=AssertionError('repeated round')), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(legacy_resume, train, val)
            self.assertEqual(legacy_resume.global_step, 6000)
            finish_resume = trainer_for(full_dir, os.path.join(full_dir, 'trajectory.pt'))
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=AssertionError('repeated completed training')), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=AssertionError('repeated completed round')), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(finish_resume, train, val)
            completed_again = torch.load(os.path.join(full_dir, 'trajectory.pt'), map_location='cpu')
            self.assertEqual(finish_resume.global_step, 6000)
            self.assertEqual(len(completed_again['history']) + len(completed_again['transitions']), 8)
            self.assertEqual(len(completed_again['ppo_history']), 4)
            for key in full_state['policy']:
                torch.testing.assert_close(full_state['policy'][key], completed_again['policy'][key])
            with self.assertRaisesRegex(ValueError, 'trajectory already exists'):
                run_ppo_bootstrap(trainer_for(full_dir, os.path.join(full_dir, 'bootstrap_stage1.pt')), train, val)
            partial_dir = os.path.join(root, 'partial'); partial = trainer_for(partial_dir)
            real_save = refinement_multiround._save
            def interrupted_save(path, state):
                real_save(path, state)
                raise RuntimeError('interrupt after committed round')
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=fake_train), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.object(refinement_multiround, '_save', side_effect=interrupted_save), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                with self.assertRaisesRegex(RuntimeError, 'committed round'):
                    run_ppo_bootstrap(partial, train, val)
            source_state = torch.load(source, map_location='cpu')
            pending_state = torch.load(os.path.join(partial_dir, 'trajectory.pt'), map_location='cpu')
            self.assertEqual(pending_state['policy_optimizer']['state'], {})
            for key in source_state['policy']:
                torch.testing.assert_close(source_state['policy'][key], pending_state['policy'][key])
            for key in source_state['ppo_critic']:
                torch.testing.assert_close(source_state['ppo_critic'][key], pending_state['ppo_critic'][key])
            resumed = trainer_for(partial_dir, os.path.join(partial_dir, 'trajectory.pt'))
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=AssertionError('repeated bootstrap')), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(resumed, train, val)
            resumed_state = torch.load(os.path.join(partial_dir, 'trajectory.pt'), map_location='cpu')
            self.assertEqual(resumed.global_step, 6000)
            for key in full_state['policy']:
                torch.testing.assert_close(full_state['policy'][key], resumed_state['policy'][key])
            for key in full_state['ppo_critic']:
                torch.testing.assert_close(full_state['ppo_critic'][key], resumed_state['ppo_critic'][key])
            torch.testing.assert_close(full_state['vertices'], resumed_state['vertices'])
            bootstrap_dir = os.path.join(root, 'bootstrap_resume')
            from_bootstrap = trainer_for(bootstrap_dir, os.path.join(full_dir, 'bootstrap_stage1.pt'))
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=AssertionError('repeated bootstrap')), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(from_bootstrap, train, val)
            bootstrap_state = torch.load(os.path.join(bootstrap_dir, 'trajectory.pt'), map_location='cpu')
            self.assertEqual(from_bootstrap.global_step, 6000)
            for key in full_state['policy']:
                torch.testing.assert_close(full_state['policy'][key], bootstrap_state['policy'][key])
            for key in full_state['ppo_critic']:
                torch.testing.assert_close(full_state['ppo_critic'][key], bootstrap_state['ppo_critic'][key])
            # A fresh leave-one-out run retains the same actor initialization, but
            # saves no critic and can resume an interrupted open trajectory exactly.
            def loo_trainer(output, resume=''):
                tr = trainer_for(output, resume)
                tr.opt.refine_ppo_baseline = 'leave_one_out'
                tr.opt.refine_ppo_init_critic = ''
                return tr
            loo_dir = os.path.join(root, 'loo_full')
            loo = loo_trainer(loo_dir)
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=fake_train), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(loo, train, val)
            loo_state = torch.load(os.path.join(loo_dir, 'trajectory.pt'), map_location='cpu')
            self.assertNotIn('ppo_critic', loo_state)
            self.assertEqual(loo_state['config']['ppo']['baseline_mode'], 'leave_one_out')
            self.assertEqual(len(loo_state['ppo_history']), 4)
            from nerf.refinement_multibranch import load_trajectory_policy
            loaded = load_trajectory_policy(os.path.join(loo_dir, 'trajectory.pt'),
                                            loo_state['config']['checkpoint_sha256'], loo_state['config']['mesh_sha256'])
            self.assertIsInstance(loaded, RankedTextureFacePolicy)
            loo_partial_dir = os.path.join(root, 'loo_partial')
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=fake_train), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.object(refinement_multiround, '_save', side_effect=interrupted_save), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                with self.assertRaisesRegex(RuntimeError, 'committed round'):
                    run_ppo_bootstrap(loo_trainer(loo_partial_dir), train, val)
            loo_path = os.path.join(loo_partial_dir, 'trajectory.pt')
            wrong_mode = trainer_for(loo_partial_dir, loo_path)
            wrong_mode.opt.refine_ppo_init_critic = ''
            with mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                with self.assertRaisesRegex(ValueError, 'baseline mode mismatch'):
                    run_ppo_bootstrap(wrong_mode, train, val)
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=AssertionError('repeated bootstrap')), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(loo_trainer(loo_partial_dir, loo_path), train, val)
            loo_resumed = torch.load(loo_path, map_location='cpu')
            self.assertNotIn('ppo_critic', loo_resumed)
            for key in loo_state['policy']:
                torch.testing.assert_close(loo_state['policy'][key], loo_resumed['policy'][key])
            torch.testing.assert_close(loo_state['vertices'], loo_resumed['vertices'])
            fft_dir = os.path.join(root, 'fft_short')
            fft = loo_trainer(fft_dir)
            fft.opt.refine_texture_observation = 'fft'
            fft.opt.refine_fft_cutoff = .08
            fft.opt.refine_candidate_mode = 'area'
            fft.opt.refine_ppo_init_actor = ''
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=fake_train), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(fft, train, val)
            fft_state = torch.load(os.path.join(fft_dir, 'trajectory.pt'), map_location='cpu')
            from nerf.refinement_fft import FFT_FEATURE_VERSION, FFT_REWARD_VERSION
            self.assertEqual(fft_state['config']['texture_feature_version'], FFT_FEATURE_VERSION)
            self.assertEqual(fft_state['config']['reward_version'], FFT_REWARD_VERSION)
            self.assertEqual(fft_state['config']['fft_config']['cutoff'], .08)
            self.assertEqual(fft.global_step, 6000)
            self.assertEqual(fft_state['config']['weights'][3], 0.)
            self.assertEqual(fft_state['transitions'][-1]['policy_graph']['texture_feature_version'], FFT_FEATURE_VERSION)
            self.assertTrue(all(not np.any(r['reward_components']['gradient']['valid'])
                                for r in fft_state['history'] + fft_state['transitions']))
            loaded_fft = load_trajectory_policy(os.path.join(fft_dir, 'trajectory.pt'),
                fft_state['config']['checkpoint_sha256'], fft_state['config']['mesh_sha256'])
            from nerf.refinement_gnn import RankedFFTFacePolicy
            self.assertIsInstance(loaded_fft, RankedFFTFacePolicy)
            fft_resume = loo_trainer(fft_dir, os.path.join(fft_dir, 'trajectory.pt'))
            fft_resume.opt.refine_texture_observation = 'fft'
            fft_resume.opt.refine_fft_cutoff = .08
            fft_resume.opt.refine_candidate_mode = 'area'
            fft_resume.opt.refine_ppo_init_actor = ''
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=AssertionError('repeated bootstrap')), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=AssertionError('repeated round')), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(fft_resume, train, val)
            critic_fft_dir = os.path.join(root, 'critic_fft')
            critic_fft = loo_trainer(critic_fft_dir)
            critic_fft.opt.refine_ppo_baseline = 'critic'
            critic_fft.opt.refine_texture_observation = 'fft'
            critic_fft.opt.refine_candidate_mode = 'area'
            critic_fft.opt.refine_ppo_init_actor = ''
            with mock.patch('nerf.refinement_ppo_bootstrap._train_branch', side_effect=fake_train), \
                 mock.patch('nerf.refinement_multiround._train_branch', side_effect=fake_train), \
                 mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                run_ppo_bootstrap(critic_fft, train, val)
            critic_fft_state = torch.load(os.path.join(critic_fft_dir, 'trajectory.pt'), map_location='cpu')
            self.assertIn('ppo_critic', critic_fft_state)
            self.assertTrue(all(len(batch['epochs']) == 2 for batch in critic_fft_state['ppo_history']))
            bad_resume = loo_trainer(fft_dir, os.path.join(fft_dir, 'trajectory.pt'))
            bad_resume.opt.refine_texture_observation = 'fft'
            bad_resume.opt.refine_fft_cutoff = .1
            bad_resume.opt.refine_candidate_mode = 'area'
            bad_resume.opt.refine_ppo_init_actor = ''
            with mock.patch.dict(sys.modules, {'nerf.utils': metric_module}):
                with self.assertRaisesRegex(ValueError, 'configuration'):
                    run_ppo_bootstrap(bad_resume, train, val)


if __name__ == '__main__': unittest.main()
