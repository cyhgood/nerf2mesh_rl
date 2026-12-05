import copy
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock
import numpy as np
import torch
from nerf import refinement_multiround
from nerf.uv_refinement import UVAppearance, freeze_color_networks


class Dataset:
    poses = [0, 1]
    images = True
    def collate(self, index):
        return {'index': index[0], 'images': torch.ones(1, 3, 4), 'H': 1, 'W': 3}


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        self.triangles = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32)
        self.vertices_offsets = torch.nn.Parameter(torch.zeros_like(self.vertices))
        self.v_cumsum = np.array([0, 4]); self.f_cumsum = np.array([0, 2])
        self.triangles_errors = torch.zeros(2); self.triangles_errors_cnt = torch.zeros(2)
        self.parent_face_id = None; self.refinement_event = None
        self.uv_vertices = torch.tensor([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
        self.uv_faces = self.triangles.clone(); self.uv_appearance = UVAppearance(4, 4)
        self.uv_joint_enabled = True
        self.encoder_color = torch.nn.Linear(1, 1); self.color_net = torch.nn.Linear(1, 1)
        self.specular_net = torch.nn.Linear(1, 1)
        freeze_color_networks(self)


class UVPPOTest(unittest.TestCase):
    def trainer(self, output, ckpt, mesh, resume='', rounds=2):
        opt = SimpleNamespace(refine_rl=True, refine_compare_random=False, refine_rl_eval=False,
            refine_face_budget=2, refine_multiround_rounds=rounds, refine_multiround_horizon=2, refine_rl_lr=.01,
            refine_multiround_gamma=.9, refine_multiround_sil_weight=0., refine_multiround_rgb_weight=1.,
            refine_multiround_face_cost=0., refine_multiround_grad_weight=0., refine_rl_reward_views=[0],
            ckpt=ckpt, mesh=mesh, seed=42, refine_experiment_steps=2, refine_experiment_output=output,
            refine_multiround_resume=resume, refine=True, refine_update_method='ppo', refine_ppo_baseline='leave_one_out',
            refine_policy='gnn', refine_action_mode='categorical', refine_texture_observation='fft',
            refine_candidate_mode='area', stage1_uv_joint=True, stage1_uv_atlas_size=4, train_split='train')
        model = Model()
        opt_fn = lambda m: torch.optim.Adam([m.vertices_offsets] + list(m.uv_appearance.parameters()), lr=.01)
        sched_fn = lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda step: .99 ** step)
        optimizer = opt_fn(model)
        trainer = SimpleNamespace(opt=opt, model=model, device=torch.device('cpu'), global_step=0,
            criterion=torch.nn.SmoothL1Loss(reduction='none'), scaler=torch.cuda.amp.GradScaler(enabled=False),
            optimizer_fn=opt_fn, lr_scheduler_fn=sched_fn, optimizer=optimizer, lr_scheduler=sched_fn(optimizer),
            post_train_step=lambda: None, log=lambda *x: None)
        def evaluate(data):
            model.triangles_errors_id = torch.tensor([[0, min(1, len(model.triangles)-1), -1]])
            model.refinement_alpha = torch.tensor([[.6, .8, 0.]])
            value = float(model.uv_appearance.base_logits.detach().sigmoid().mean())
            return torch.full((1, 3, 3), value), None, torch.ones(1, 3, 3), None
        trainer.eval_step = evaluate
        trainer.train_step = lambda data: (None, None,
            (model.uv_appearance.base_logits.sigmoid() - .8).square().mean() +
            (model.vertices_offsets - .1).square().mean() + model.uv_appearance.direction_coefficients.square().mean())
        return trainer

    def test_bootstrap_and_trajectory_resume(self):
        from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
        with tempfile.TemporaryDirectory() as root:
            stage0, mesh = os.path.join(root, 'stage0'), os.path.join(root, 'mesh')
            for path in (stage0, mesh):
                with open(path, 'w') as f: f.write(path)
            full_dir, partial_dir, resume_dir = [os.path.join(root, name) for name in ('full', 'partial', 'resume')]
            def make(output, resume=''):
                obj = self.trainer(output, 'scratch', mesh, resume)
                obj.opt.stage = 1; obj.opt.refine_mode = 'local'; obj.opt.bound = 1
                obj.opt.ind_dim = 0; obj.opt.gui = False
                obj.opt.refine_multiround = True; obj.opt.stage0_checkpoint = stage0
                obj.opt.refine_ppo_bootstrap_steps = 2; obj.opt.refine_selection_views = [0]
                obj.opt.refine_evaluation_views = [1]
                obj.uv_joint_initialization = {'version': 'test'}
                return obj
            torch.manual_seed(2); full = make(full_dir)
            run_ppo_bootstrap(full, Dataset(), Dataset())
            bootstrap = torch.load(os.path.join(full_dir, 'bootstrap_stage1.pt'), map_location='cpu')
            self.assertIn('uv_state', bootstrap)
            from nerf.uv_refinement import validate_uv_checkpoint
            with self.assertRaisesRegex(ValueError, 'resolution'):
                validate_uv_checkpoint(bootstrap, 8)
            corrupted = dict(bootstrap); corrupted['model'] = dict(bootstrap['model'])
            corrupted['model']['uv_appearance.base_logits'] = corrupted['model']['uv_appearance.base_logits'] + 1
            with self.assertRaisesRegex(ValueError, 'copies do not match'):
                validate_uv_checkpoint(corrupted, 4)
            torch.manual_seed(2); partial = make(partial_dir)
            real_save = refinement_multiround._save
            def interrupted(path, state):
                real_save(path, state)
                raise RuntimeError('interrupted')
            with mock.patch.object(refinement_multiround, '_save', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    run_ppo_bootstrap(partial, Dataset(), Dataset())
            bootstrap_dir = os.path.join(root, 'bootstrap_resume')
            bootstrap_restart = make(bootstrap_dir, os.path.join(full_dir, 'bootstrap_stage1.pt'))
            run_ppo_bootstrap(bootstrap_restart, Dataset(), Dataset())
            bootstrap_result = torch.load(os.path.join(bootstrap_dir, 'trajectory.pt'), map_location='cpu')
            restored = make(resume_dir, os.path.join(partial_dir, 'trajectory.pt'))
            run_ppo_bootstrap(restored, Dataset(), Dataset())
            a = torch.load(os.path.join(full_dir, 'trajectory.pt'), map_location='cpu')
            b = torch.load(os.path.join(resume_dir, 'trajectory.pt'), map_location='cpu')
            self.assertEqual(a['global_step'], 6)
            self.assertGreater(len(a['triangles']), 2)
            torch.testing.assert_close(a['uv_state']['uv_faces'], b['uv_state']['uv_faces'])
            torch.testing.assert_close(a['uv_state']['appearance']['base_logits'], b['uv_state']['appearance']['base_logits'])
            torch.testing.assert_close(a['uv_state']['appearance']['base_logits'], bootstrap_result['uv_state']['appearance']['base_logits'])
            self.assertEqual(a['mesh_scheduler']['last_epoch'], b['mesh_scheduler']['last_epoch'])
            self.assertEqual(a['mesh_scheduler']['last_epoch'], 6)

    def test_controlled_stop_three_rounds_and_comparison(self):
        from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
        from scripts.compare_uv_resume import audit_runs, compare_runs
        from scripts.diagnose_uv_resume import diagnose, diagnose_round, face_ids
        from scripts.diagnose_ppo_resume import diagnose as diagnose_ppo
        with tempfile.TemporaryDirectory() as root:
            stage0, mesh = os.path.join(root, 'stage0'), os.path.join(root, 'mesh')
            for path in (stage0, mesh):
                with open(path, 'w') as f: f.write(path)
            def make(output, resume='', stop=0):
                obj = self.trainer(output, 'scratch', mesh, resume, rounds=3)
                obj.opt.stage = 1; obj.opt.refine_mode = 'local'; obj.opt.bound = 1
                obj.opt.ind_dim = 0; obj.opt.gui = False; obj.opt.refine_multiround = True
                obj.opt.stage0_checkpoint = stage0; obj.opt.refine_ppo_bootstrap_steps = 2
                obj.opt.refine_selection_views = [0]; obj.opt.refine_evaluation_views = [1]
                obj.opt.refine_stop_after_round = stop; obj.opt.refine_multiround_horizon = 3
                obj.opt.refine_ppo_baseline = 'critic'
                obj.uv_joint_initialization = {'version': 'test'}
                return obj
            source_dir = os.path.join(root, 'source')
            source = make(source_dir, stop=1)
            run_ppo_bootstrap(source, Dataset(), Dataset())
            shared = os.path.join(source_dir, 'bootstrap_stage1.pt')
            full_dir, repeat_dir, part_dir = [os.path.join(root, name) for name in ('full', 'repeat', 'part')]
            for seed, directory, stop in ((2, full_dir, 0), (91, repeat_dir, 0), (7, part_dir, 1)):
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                trainer = make(directory, shared, stop)
                trainer.opt.refine_uv_resume_audit = True
                run_ppo_bootstrap(trainer, Dataset(), Dataset())
                self.assertFalse(os.path.exists(os.path.join(directory, 'bootstrap_stage1.pt')))
            partial = torch.load(os.path.join(part_dir, 'trajectory.pt'), map_location='cpu')
            self.assertFalse(partial['completed'])
            self.assertEqual(len(partial['transitions']), 1)
            self.assertEqual(len(partial['ppo_history']), 0)
            self.assertIn('ppo_critic', partial); self.assertIn('ppo_rng_state', partial)
            self.assertIn('uv_state', partial); self.assertIn('parent_face_id', partial['transitions'][0])
            transition = partial['transitions'][0]
            np.testing.assert_array_equal(transition['visible'], sorted(transition['candidate_info']['candidate_ids']))
            repeated = make(part_dir, os.path.join(part_dir, 'trajectory.pt'), stop=1)
            with self.assertRaisesRegex(ValueError, 'already reached'):
                run_ppo_bootstrap(repeated, Dataset(), Dataset())
            resume = make(part_dir, os.path.join(part_dir, 'trajectory.pt'))
            resume.opt.refine_uv_resume_audit = True
            run_ppo_bootstrap(resume, Dataset(), Dataset())
            a = os.path.join(full_dir, 'trajectory.pt'); b = os.path.join(part_dir, 'trajectory.pt')
            repeat = os.path.join(repeat_dir, 'trajectory.pt')
            ppo_diagnostic = diagnose_ppo(full_dir, part_dir, restored_round=1)
            self.assertTrue(ppo_diagnostic['boundary_comparison']['within_tolerance'])
            self.assertTrue(ppo_diagnostic['saved_vs_restored']['match'])
            self.assertEqual(len(ppo_diagnostic['epoch_audits']), 3)
            self.assertTrue(all(e['comparison']['within_tolerance'] for e in ppo_diagnostic['epoch_audits']))
            json.dumps(ppo_diagnostic, allow_nan=False)
            diagnostic = diagnose(Path(full_dir), Path(repeat_dir), 3)
            json.dumps(diagnostic, allow_nan=False)
            self.assertTrue(all(item['first_differing_recorded_stage'] is None
                                for item in diagnostic['rounds'].values()))
            self.assertEqual(face_ids([1, 2], [2, 1])['classification'], 'order_only')
            self.assertEqual(face_ids([1, 2], [2, 3])['classification'], 'membership_changed')
            initial = [torch.load(os.path.join(d, 'audit_round_0000.pt'), map_location='cpu')
                       for d in (full_dir, repeat_dir)]
            first = [torch.load(os.path.join(d, 'audit_round_0001.pt'), map_location='cpu')
                     for d in (full_dir, repeat_dir)]
            first[1]['uv_state']['appearance']['base_logits'][0, 0, 0, 0] += 1.23e-5
            round_one = diagnose_round(initial, first)
            self.assertEqual(round_one['first_differing_recorded_stage'], 'optimized_atlas')
            self.assertEqual(round_one['candidate_ids']['visible']['classification'], 'identical')
            self.assertGreater(round_one['stages']['optimized_atlas']['groups']['base_logits']['max_abs'], 0.)
            audit = audit_runs(a, repeat, b)
            self.assertEqual(audit['verdict'], 'match', audit)
            self.assertGreater(audit['restart']['final']['valid_actor_samples'][1], 0)
            restored_path = os.path.join(part_dir, 'audit_restored_round_0001.pt')
            restored_state = torch.load(restored_path, map_location='cpu')
            restored_state['mesh_scheduler']['last_epoch'] += 1
            torch.save(restored_state, restored_path)
            audit = audit_runs(a, repeat, b)
            self.assertEqual(audit['verdict'], 'restored_state_differs_from_saved_round_1')
            restored_state['mesh_scheduler']['last_epoch'] -= 1
            torch.save(restored_state, restored_path)
            result = compare_runs(a, b)
            self.assertTrue(result['match'], result['failures'])
            self.assertEqual(result['global_steps'], [8, 8])
            self.assertEqual(result['ppo_updates'], [1, 1])
            changed = torch.load(b, map_location='cpu')
            changed['policy']['node_encoder.bias'][0] += 1e-7
            tiny = os.path.join(root, 'tiny.pt'); torch.save(changed, tiny)
            tolerant = compare_runs(a, tiny, atol=1e-6, rtol=0.)
            self.assertTrue(tolerant['match'])
            self.assertGreater(tolerant['groups']['policy']['max_abs'], 0.)
            changed['policy']['node_encoder.bias'][0] += .1
            altered = os.path.join(root, 'altered.pt'); torch.save(changed, altered)
            different = compare_runs(a, altered)
            self.assertFalse(different['match'])
            self.assertTrue(any(x['field'].startswith('policy') for x in different['failures']))
            changed['transitions'][0]['actions'][0] = not changed['transitions'][0]['actions'][0]
            torch.save(changed, repeat)
            audit = audit_runs(a, repeat, b)
            self.assertEqual(audit['verdict'], 'uninterrupted_repeat_or_pre_stop_divergence')
            self.assertTrue(any('actions' in x['field'] for x in audit['uninterrupted_repeat']['final']['exact_failures']))

            from nerf.refinement_rl import file_sha256
            different_bootstrap = os.path.join(root, 'different_bootstrap.pt')
            torch.save(torch.load(shared, map_location='cpu'), different_bootstrap)
            changed['config']['checkpoint'] = different_bootstrap
            changed['config']['checkpoint_sha256'] = file_sha256(different_bootstrap)
            torch.save(changed, altered)
            with self.assertRaisesRegex(ValueError, 'identical bootstrap bytes'):
                compare_runs(a, altered)


    def test_short_uv_evaluation_restores_and_continues_each_branch(self):
        from nerf.refinement_experiment import _train_branch
        from nerf.refinement_fft_evaluation import prepare_options
        from nerf.refinement_fft import FFT_CAPACITY_FEATURE_VERSION, FFT_CAPACITY_POLICY_VERSION, FFT_REWARD_VERSION
        from nerf.refinement_gnn import RankedFFTFacePolicy
        from nerf.refinement_candidates import FEATURE_VERSION
        from nerf.refinement_rl import file_sha256
        from nerf.refinement_uv_evaluation import _live_state, run_uv_comparison

        class WideDataset(Dataset):
            def collate(self, index):
                return {'index': index[0], 'images': torch.ones(3, 3, 4), 'H': 3, 'W': 3}

        with tempfile.TemporaryDirectory() as root:
            stage0, mesh, bootstrap_path, policy_path, output = (
                os.path.join(root, filename) for filename in
                ('stage0', 'mesh', 'bootstrap.pt', 'trajectory.pt', 'result'))
            for path in (stage0, mesh):
                with open(path, 'w') as file:
                    file.write(path)
            obj = self.trainer(output, bootstrap_path, mesh)
            model, opt = obj.model, obj.opt
            training_indices = []
            def render(data):
                self.assertTrue(model.uv_joint_enabled)
                self.assertTrue(all(not p.requires_grad for p in model.color_net.parameters()))
                model.triangles_errors_id = torch.arange(9).reshape(3, 3) % len(model.triangles)
                model.refinement_alpha = torch.full((3, 3), .8)
                rgb = model.uv_appearance.base_logits.sigmoid().mean().expand(3, 3, 3)
                target = torch.ones_like(rgb)
                if getattr(opt, 'refine_uv_perceptual_metrics', False) and data['index'] == 0:
                    target = target * .75
                return rgb, None, target, None
            def train(data):
                training_indices.append(data['index'])
                rgb, _, _, _ = render(data)
                loss = ((rgb - .8).square().mean() + (model.vertices_offsets - .1).square().mean() +
                        (model.uv_appearance.direction_coefficients - .1).square().mean())
                return None, None, loss
            obj.eval_step, obj.train_step = render, train
            dataset = WideDataset()
            import copy
            pristine = copy.deepcopy(model.state_dict())
            _train_branch(obj, dataset, [0, 1], 7, reset_optimizer=False)
            training_indices.clear()
            bootstrap = dict(_live_state(obj), stage=1, bootstrap_steps=2, stage0_checkpoint=stage0,
                             stage0_sha256=file_sha256(stage0), initial_mesh_sha256=file_sha256(mesh))
            torch.save(bootstrap, bootstrap_path)
            config = dict(checkpoint_sha256=file_sha256(bootstrap_path), mesh=mesh, mesh_sha256=file_sha256(mesh),
                          policy_architecture=FFT_CAPACITY_POLICY_VERSION, policy_type='gnn', feature_version=FEATURE_VERSION,
                          texture_feature_version=FFT_CAPACITY_FEATURE_VERSION, reward_version=FFT_REWARD_VERSION,
                          action_mode='categorical', fft_config={'cutoff': .08, 'detail_window': 'paired_capacity'}, ppo={'epochs': 1},
                          policy_objective='categorical_ppo_face_lineage_v1',
                          uv_joint={'version': bootstrap['uv_state']['version'], 'atlas_size': 4},
                          selection_views=[0], evaluation_views=[1], weights=[1., 1., 0., 0.], seed=42)
            trajectory = dict(config=config, completed=True, policy=RankedFFTFacePolicy(detail=True, detail_window='paired_capacity').state_dict(),
                              uv_state=bootstrap['uv_state'], model=bootstrap['model'],
                              vertices=bootstrap['stage1_topology']['vertices'],
                              triangles=bootstrap['stage1_topology']['triangles'])
            torch.save(trajectory, policy_path)
            opt.refine_uv_short_eval = True
            opt.refine_fft_bootstrap, opt.refine_multibranch_policy = bootstrap_path, policy_path
            opt.path, opt.data_format, opt.bound, opt.ind_dim, opt.contract = root, 'nerf', 1, 0, False
            opt.refine_selection_views = opt.refine_evaluation_views = None
            opt.refine_multibranch_rounds, opt.refine_random_seeds = 3, [0]
            opt.refine_face_budget, opt.refine_experiment_steps = 2, 2
            with self.assertRaisesRegex(ValueError, 'policy training origin'):
                torch.save(dict(trajectory, config=dict(config, checkpoint_sha256='wrong')), policy_path)
                prepare_options(opt)
            with self.assertRaisesRegex(ValueError, 'versions'):
                torch.save(dict(trajectory, uv_state=dict(bootstrap['uv_state'], version='wrong')), policy_path)
                prepare_options(opt)
            torch.save(trajectory, policy_path)
            policy_digest = file_sha256(policy_path)
            checkpoint = prepare_options(opt)
            report = run_uv_comparison(obj, dataset, dataset, checkpoint)
            self.assertTrue(report['policy_unchanged'])
            self.assertTrue(report['fft_detail_observation'])
            self.assertEqual(report['fft_detail_window'], 'paired_capacity')
            self.assertIn('pair_counts', report['branches']['fft_ppo']['rounds'][0]['detail_observation'])
            schedule = sum(report['training_indices'], [])
            self.assertEqual(training_indices, schedule * 4)
            branches = report['branches']
            baseline = branches['no_refine']
            self.assertEqual(baseline['total_added_faces'], 0)
            self.assertEqual({row['topology_sha256'] for row in baseline['rounds']},
                             {baseline['initial_topology_sha256']})
            for name, branch in branches.items():
                self.assertEqual(branch['initial_state_sha256'], baseline['initial_state_sha256'])
                self.assertEqual(branch['final']['global_step'], 8)
                self.assertEqual(branch['final']['scheduler_epoch'], 8)
                self.assertGreater(branch['final']['vertex_offset_update']['changed_values'], 0)
                self.assertGreater(branch['final']['atlas_update']['base_logits']['changed_values'], 0)
                self.assertGreater(branch['final']['atlas_update']['direction_coefficients']['changed_values'], 0)
                self.assertIsNotNone(branch['final']['metrics']['overall']['gradient_error'])
                if name != 'no_refine':
                    self.assertGreater(branch['total_added_faces'], 0)
                    for row in branch['rounds']:
                        self.assertEqual(row['actual_added_faces'] + row['unused_face_budget'], 2)
                        self.assertIsNotNone(row['optimizer_migration'])
            self.assertEqual(file_sha256(bootstrap_path), config['checkpoint_sha256'])
            self.assertEqual(file_sha256(policy_path), policy_digest)
            with self.assertRaises(FileExistsError):
                run_uv_comparison(obj, dataset, dataset, checkpoint)

            from nerf import refinement_uv_atlas_comparison as atlas_comparison
            from nerf.stage1_topology_checkpoint import restore_topology
            uv = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]], dtype=np.float32)
            faces = bootstrap['stage1_topology']['triangles'].numpy()

            def reset_pristine():
                del model.uv_appearance
                model.uv_joint_enabled = False
                restore_topology(model, bootstrap['stage1_topology'], pristine['vertices_offsets'], obj.device)
                model.load_state_dict({k: v for k, v in pristine.items() if not k.startswith('uv_appearance.')})
                obj.global_step = 0

            def fake_bake(model, size, *, uv_layout):
                coords, corners = uv_layout
                model.uv_vertices = torch.from_numpy(coords).clone()
                model.uv_faces = torch.from_numpy(corners).clone()
                model.uv_appearance = UVAppearance(size, size)
                model.uv_joint_enabled = True
                return {'resolution': size}

            class MeterStub:
                def __init__(self, device):
                    self.clear()

                def clear(self):
                    self.values = []

                def update(self, prediction, target):
                    self.values.append((prediction - target).abs().mean())
                    # Match SSIMMeter's implicit None return.

                def measure(self):
                    self_test.assertEqual(len(self.values), 1)
                    return self.values[0]

            self_test = self
            meters = SimpleNamespace(SSIMMeter=MeterStub, LPIPSMeter=MeterStub)
            reset_pristine()
            opt.refine_uv_atlas_compare = [4, 8]
            opt.refine_uv_perceptual_metrics = True
            opt.refine_evaluation_views = [0, 1]
            opt.refine_experiment_output = os.path.join(root, 'atlas-comparison')
            with mock.patch.dict(sys.modules, {'nerf.utils': meters}), \
                 mock.patch.object(atlas_comparison, 'unwrap_initial_uv', return_value=(uv, faces, None)) as unwrap, \
                 mock.patch.object(atlas_comparison, 'initialize_uv_joint', side_effect=fake_bake):
                atlas_report = atlas_comparison.run_atlas_comparison(obj, dataset, dataset, checkpoint)
                unwrap.assert_called_once()
            first, second = (atlas_report['resolutions'][str(size)] for size in (4, 8))
            self.assertNotEqual(first['bootstrap_sha256'], second['bootstrap_sha256'])
            self.assertEqual(set(first['final_metrics']), {'fft_ppo', 'high_error', 'random', 'no_refine'})
            self.assertIn('psnr', first['initial_metrics']['overall'])
            for resolution in (first, second):
                for metrics in (resolution['initial_metrics'], *resolution['final_metrics'].values()):
                    self.assertEqual([row['view_id'] for row in metrics['per_view']], [0, 1])
                    for name in ('psnr', 'ssim', 'lpips_vgg'):
                        values = [row[name] for row in metrics['per_view']]
                        self.assertTrue(np.isfinite(values).all())
                        self.assertNotEqual(*values)
                        self.assertTrue(np.isfinite(metrics['overall'][name]))
                        self.assertAlmostEqual(metrics['overall'][name], float(np.mean(values)))
            self.assertIn('rgb_error', second['rl_improvement_over_no_refine'])
            with open(first['report']) as file:
                first_run = json.load(file)
            with open(second['report']) as file:
                second_run = json.load(file)
            self.assertEqual(first_run['training_indices'], second_run['training_indices'])
            self.assertEqual(first_run['policy_weights_sha256'], second_run['policy_weights_sha256'])
            self.assertEqual(second_run['actor_bootstrap_sha256'], config['checkpoint_sha256'])
            self.assertEqual(file_sha256(policy_path), policy_digest)
            self.assertEqual(file_sha256(bootstrap_path), config['checkpoint_sha256'])

            reset_pristine()
            opt.refine_uv_perceptual_metrics = False
            opt.refine_experiment_output = os.path.join(root, 'atlas-oom')
            def fail_large(model, size, *, uv_layout):
                if size == 8:
                    raise RuntimeError('CUDA out of memory')
                return fake_bake(model, size, uv_layout=uv_layout)

            with mock.patch.object(atlas_comparison, 'unwrap_initial_uv', return_value=(uv, faces, None)), \
                 mock.patch.object(atlas_comparison, 'initialize_uv_joint', side_effect=fail_large):
                with self.assertRaisesRegex(RuntimeError, '8x8 atlas ran out of memory'):
                    atlas_comparison.run_atlas_comparison(obj, dataset, dataset, checkpoint)
            with open(os.path.join(opt.refine_experiment_output, 'uv_atlas_comparison.json')) as file:
                partial = json.load(file)['resolutions']
            self.assertEqual(partial['4']['status'], 'complete')
            self.assertEqual(partial['8']['status'], 'out_of_memory')

            opt.refine_uv_alternation_compare = True
            opt.refine_uv_alternate_steps, opt.refine_uv_pre_steps, opt.refine_uv_alternate_lr = 1, 1, 1e-4
            opt.refine_uv_test_view, opt.refine_uv_test_crop = 1, [0, 0, 2, 2]
            opt.refine_experiment_output = os.path.join(root, 'alternation')
            alternation = run_uv_comparison(obj, dataset, dataset, checkpoint, alternation_test_data=dataset)
            branches = alternation['branches']
            self.assertEqual(set(branches), {'fft_ppo', 'fft_ppo_uv', 'no_refine', 'no_refine_uv'})
            from nerf.refinement_multibranch import load_trajectory_policy
            actor = load_trajectory_policy(policy_path, config['checkpoint_sha256'], config['mesh_sha256'])
            evidence = {'source': {'mesh_sha256': config['mesh_sha256'], 'stage0_sha256': checkpoint['stage0_sha256'],
                                   'dataset': os.path.realpath(root), 'selection_views': list(opt.refine_selection_views),
                                   'evaluation_views': list(opt.refine_evaluation_views)}}
            opt.refine_uv_episode_compare = True
            opt.refine_ppo_source_manifest = 'manifest'
            opt.refine_uv_perceptual_metrics = True
            opt.refine_experiment_output = os.path.join(root, 'episode-comparison')
            with mock.patch('nerf.refinement_uv_episode_actor.load_episode_actor', return_value=(actor, evidence)), \
                    mock.patch.dict(sys.modules, {'nerf.utils': meters}):
                episode_report = run_uv_comparison(obj, dataset, dataset, checkpoint, alternation_test_data=dataset)
            self.assertEqual(set(episode_report['branches']), {'uv_off', 'uv_on'})
            off, on = (episode_report['branches'][name] for name in ('uv_off', 'uv_on'))
            self.assertEqual(off['initial_state_sha256'], on['initial_state_sha256'])
            self.assertEqual(on['final']['uv_stage']['solver'], 'lbfgs')
            self.assertIn('ssim', on['final']['metrics']['overall'])
            self.assertIn('render_full', on['test']['images'])
            self.assertIn('selected_faces', on['rounds'][0])
            opt.refine_uv_episode_compare = False
            opt.refine_uv_perceptual_metrics = False
            opt.refine_experiment_output = os.path.join(root, 'alternation')
            self.assertTrue(all(branch['initial_state_sha256'] == branches['fft_ppo']['initial_state_sha256']
                                for branch in branches.values()))
            for name, branch in branches.items():
                self.assertEqual(branch['final']['global_step'], 8)
                self.assertEqual(branch['final']['uv_stage'] is not None, name.endswith('_uv'))
                self.assertTrue(np.isfinite(branch['test']['psnr']))
                final = torch.load(Path(opt.refine_experiment_output) / branch['checkpoint'], map_location='cpu')
                self.assertEqual(final['bootstrap_sha256'], config['checkpoint_sha256'])
                self.assertEqual(final['global_step'], 8)
                self.assertEqual(final['mesh_scheduler']['last_epoch'], 8)
                for path in branch['test']['images'].values():
                    self.assertTrue((Path(opt.refine_experiment_output) / path).is_file())

            opt.refine_uv_repair_initial = True
            opt.refine_experiment_output = os.path.join(root, 'alternation-repaired')
            def fake_repair(trainer):
                with torch.no_grad():
                    trainer.model.uv_appearance.base_logits.add_(.1)
                return {'original_layout_issue': 'uv_triangle_overlap', 'repaired_layout_issue': None}

            accepted = {'attempted': 1, 'accepted': 1, 'rejected': 0, 'reasons': {}}
            with mock.patch('nerf.refinement_uv_repair.repair_uv_layout', side_effect=fake_repair), \
                 mock.patch('nerf.refinement_uv_alternation.relax_uv', side_effect=lambda *args, **kwargs: dict(accepted)):
                repaired = run_uv_comparison(obj, dataset, dataset, checkpoint, alternation_test_data=dataset)
            repaired_path = Path(repaired['uv_initial_repair']['checkpoint'])
            self.assertEqual(repaired['actor_bootstrap_sha256'], file_sha256(bootstrap_path))
            self.assertEqual(repaired['bootstrap_sha256'], file_sha256(repaired_path))
            repaired_checkpoint = torch.load(repaired_path, map_location='cpu')
            self.assertEqual(repaired_checkpoint['precision']['grad_scaler_enabled'], obj.scaler.is_enabled())
            self.assertEqual(repaired_checkpoint['scaler'], obj.scaler.state_dict())
            self.assertNotEqual(repaired['bootstrap_sha256'], repaired['actor_bootstrap_sha256'])
            self.assertGreater(repaired['uv_initial_repair']['render_delta'][0]['rgb_mae'], 0)
            self.assertEqual(repaired['uv_update_failures'], [])
            self.assertTrue(all(branch['initial_state_sha256'] == repaired['branches']['fft_ppo']['initial_state_sha256']
                                for branch in repaired['branches'].values()))

            opt.refine_uv_lbfgs_compare = True
            opt.refine_experiment_output = os.path.join(root, 'alternation-lbfgs')
            with mock.patch('nerf.refinement_uv_repair.repair_uv_layout', side_effect=fake_repair), \
                 mock.patch('nerf.refinement_uv_alternation.relax_uv',
                            side_effect=lambda *args, **kwargs: dict(accepted, solver=kwargs.get('solver', 'adam'))):
                lbfgs_report = run_uv_comparison(obj, dataset, dataset, checkpoint, alternation_test_data=dataset)
            self.assertEqual(set(lbfgs_report['branches']), {'fft_ppo', 'fft_ppo_uv', 'fft_ppo_lbfgs_uv'})
            self.assertEqual(lbfgs_report['branches']['fft_ppo_lbfgs_uv']['final']['uv_stage']['solver'], 'lbfgs')
            self.assertTrue(lbfgs_report['branches']['fft_ppo_lbfgs_uv']['final']['uv_stage']['fixed_parameters_unchanged'])
            opt.refine_uv_lbfgs_compare = False

            opt.refine_uv_rgb_compare = True
            opt.refine_uv_distortion_weight = .01
            opt.refine_experiment_output = os.path.join(root, 'alternation-rgb')
            # Both modes run through the real phase scheduler. Stub only the
            # UV optimizer here; differentiable sampling has a separate test.
            def simulate_uv(*args, **kwargs):
                return dict(accepted, objective_mode='rgb_distortion' if kwargs.get('rgb_loss') else 'distortion')
            with mock.patch('nerf.refinement_uv_repair.repair_uv_layout', side_effect=fake_repair), \
                 mock.patch('nerf.refinement_uv_alternation.relax_uv', side_effect=simulate_uv):
                rgb_report = run_uv_comparison(obj, dataset, dataset, checkpoint, alternation_test_data=dataset)
            rgb_branches = rgb_report['branches']
            self.assertEqual(set(rgb_branches), {'fft_ppo', 'fft_ppo_uv', 'fft_ppo_rgb_uv', 'no_refine'})
            rgb = rgb_branches['fft_ppo_rgb_uv']
            self.assertTrue(rgb['final']['uv_stage']['fixed_parameters_unchanged'])
            self.assertEqual(rgb['final']['uv_stage']['objective_mode'], 'rgb_distortion')
            self.assertEqual(rgb_branches['fft_ppo_uv']['final']['uv_stage']['objective_mode'], 'distortion')
            self.assertTrue(all(branch['initial_state_sha256'] == rgb['initial_state_sha256']
                                for branch in rgb_branches.values()))
            self.assertIn('test_psnr', rgb_report['quality_gain_vs_rl_no_uv']['fft_ppo_rgb_uv'])

            opt.refine_uv_rgb_nonincrease = True
            opt.refine_uv_rgb_tolerance = 1e-6
            opt.refine_experiment_output = os.path.join(root, 'alternation-constrained')
            with mock.patch('nerf.refinement_uv_repair.repair_uv_layout', side_effect=fake_repair), \
                 mock.patch('nerf.refinement_uv_alternation.relax_uv', side_effect=simulate_uv) as calls:
                guarded_report = run_uv_comparison(obj, dataset, dataset, checkpoint, alternation_test_data=dataset)
            self.assertIn('fft_ppo_rgb_constrained_uv', guarded_report['branches'])
            self.assertEqual(guarded_report['uv_alternation']['rgb_nonincrease_tolerance'], 1e-6)
            self.assertEqual(sum(call.kwargs.get('rgb_tolerance') == 1e-6 for call in calls.call_args_list), 3)
            self.assertEqual(sum(call.kwargs.get('rgb_tolerance') is None and 'rgb_loss' in call.kwargs
                                 for call in calls.call_args_list), 3)
            starts = [branch['initial_state_sha256'] for branch in guarded_report['branches'].values()]
            self.assertTrue(all(start == starts[0] for start in starts))

            opt.refine_uv_rgb_fallback = True
            opt.refine_uv_fallback_distortion_max_ratio = 1.01
            opt.refine_experiment_output = os.path.join(root, 'alternation-fallback')
            with mock.patch('nerf.refinement_uv_repair.repair_uv_layout', side_effect=fake_repair), \
                 mock.patch('nerf.refinement_uv_alternation.relax_uv', side_effect=simulate_uv) as calls:
                fallback_report = run_uv_comparison(obj, dataset, dataset, checkpoint, alternation_test_data=dataset)
            self.assertIn('fft_ppo_rgb_fallback_uv', fallback_report['branches'])
            self.assertEqual(sum(call.kwargs.get('fallback_ratio') == 1.01 for call in calls.call_args_list), 3)
            self.assertTrue(all(branch['initial_state_sha256'] == starts[0]
                                for branch in fallback_report['branches'].values()))



            from nerf.refinement_uv_repair import UVRepairError
            opt.refine_experiment_output = os.path.join(root, 'repair-diagnostic-failure')
            failure = UVRepairError('degenerate_uv', {'attempts': [{'issue': 'degenerate_uv'}]})
            with mock.patch('nerf.refinement_uv_repair.repair_uv_layout', side_effect=failure):
                with self.assertRaisesRegex(RuntimeError, 'uv_repair_diagnostics.json'):
                    run_uv_comparison(obj, dataset, dataset, checkpoint, alternation_test_data=dataset)
            diagnostics_path = Path(opt.refine_experiment_output) / 'uv_repair_diagnostics.json'
            self.assertEqual(json.loads(diagnostics_path.read_text())['attempts'][0]['issue'], 'degenerate_uv')
            self.assertFalse((diagnostics_path.parent / 'repaired_bootstrap_stage1.pt').exists())


    def test_detail_short_trajectory_replay_and_resume_version(self):
        from nerf.refinement_fft import FFT_ADJACENT_FEATURE_VERSION, FFT_ADJACENT_POLICY_VERSION, FFT_ADJACENT_CRITIC_VERSION

        from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
        from nerf.refinement_uv_evaluation import _live_state
        from nerf.refinement_rl import file_sha256

        class DetailDataset(Dataset):
            def collate(self, index):
                return {'index': index[0], 'images': torch.ones(1, 64, 4), 'H': 8, 'W': 8}

        with tempfile.TemporaryDirectory() as root:
            ckpt, mesh, stage0 = (Path(root) / name for name in ('bootstrap.pt', 'mesh', 'stage0'))
            for path in (mesh, stage0):
                path.write_text(path.name)
            output, continuation = Path(root) / 'initial', Path(root) / 'continuation'
            output.mkdir()
            continuation.mkdir()
            def make(directory, resume='', window='adjacent', rounds=1):
                obj = self.trainer(str(directory), 'scratch', str(mesh), str(resume), rounds)
                opt = obj.opt
                opt.refine_fft_detail = True
                opt.refine_fft_detail_window = window
                opt.refine_ppo_baseline = 'critic'
                opt.stage, opt.bound, opt.ind_dim, opt.gui = 1, 1, 0, False
                opt.refine_mode, opt.refine_multiround = 'local', True
                opt.refine_ppo_bootstrap_steps, opt.stage0_checkpoint = 1, str(stage0)
                opt.refine_selection_views, opt.refine_evaluation_views = [0], [1]
                def evaluate(data):
                    model = obj.model
                    model.triangles_errors_id = (torch.arange(8).expand(8, 8) >= 4).long()
                    model.refinement_alpha = torch.ones(8, 8)
                    value = model.uv_appearance.base_logits.sigmoid().mean()
                    pred = value.expand(8, 8, 3)
                    target = torch.ones_like(pred)
                    target[3, 2] = .25
                    return pred, None, target, None
                obj.eval_step = evaluate
                return obj

            data = DetailDataset()
            bootstrap = _live_state(make(output))
            torch.save(dict(bootstrap, stage=1, bootstrap_steps=1, stage0_sha256=file_sha256(stage0),
                            initial_mesh_sha256=file_sha256(mesh)), ckpt)
            run_ppo_bootstrap(make(output, ckpt), data, data)
            path = output / 'trajectory.pt'
            first = torch.load(path, map_location='cpu')
            graph = first['transitions'][0]['policy_graph']
            self.assertEqual(first['config']['policy_architecture'], FFT_ADJACENT_POLICY_VERSION)
            self.assertEqual(first['config']['ppo']['critic_architecture'], FFT_ADJACENT_CRITIC_VERSION)
            self.assertEqual(graph['texture_feature_version'], FFT_ADJACENT_FEATURE_VERSION)
            self.assertEqual(graph['node_features'].shape[1], 16)
            self.assertTrue((graph['detail_raw'] > 0).any())
            self.assertTrue(graph['texture_valid'].any())
            self.assertEqual(first['config']['fft_config']['detail_window'], 'adjacent')
            stats = first['transitions'][0]['candidate_info']['detail']
            self.assertEqual(stats['valid_candidate_fraction'], 1.)
            self.assertEqual(stats['window_counts']['valid_windows'], 36)
            with self.assertRaisesRegex(ValueError, 'policy_architecture'):
                run_ppo_bootstrap(make(continuation, path, window='same_face'), data, data)
            run_ppo_bootstrap(make(continuation, path), data, data)
            final = torch.load(continuation / 'trajectory.pt', map_location='cpu')
            self.assertTrue(final['completed'])
            self.assertTrue(final['ppo_history'][0]['epochs'])
            self.assertEqual(final['global_step'], 4)
            self.assertEqual(len(final['transitions']), 2)

            legacy_dir = Path(root) / 'same_face'
            legacy_dir.mkdir()
            same_face = make(legacy_dir, ckpt, window='same_face')
            del same_face.opt.refine_fft_detail_window
            run_ppo_bootstrap(same_face, data, data)
            legacy_path = legacy_dir / 'trajectory.pt'
            legacy = torch.load(legacy_path, map_location='cpu')
            self.assertNotIn('detail_window', legacy['config']['fft_config'])
            with self.assertRaisesRegex(ValueError, 'policy_architecture'):
                run_ppo_bootstrap(make(continuation, legacy_path), data, data)
            run_ppo_bootstrap(make(continuation, legacy_path, window='same_face'), data, data)
            legacy_final = torch.load(continuation / 'trajectory.pt', map_location='cpu')
            self.assertTrue(legacy_final['completed'])

            paired_dir = Path(root) / 'paired'
            paired_dir.mkdir()
            run_ppo_bootstrap(make(paired_dir, ckpt, window='paired'), data, data)
            paired_path = paired_dir / 'trajectory.pt'
            paired = torch.load(paired_path, map_location='cpu')
            transition = paired['transitions'][0]
            graph = transition['policy_graph']
            from nerf.refinement_fft import FFT_PAIRED_POLICY_VERSION
            self.assertEqual(paired['config']['policy_architecture'], FFT_PAIRED_POLICY_VERSION)
            stats = transition['candidate_info']['detail']
            self.assertEqual(stats['pair_counts']['valid_centers'], 64)
            self.assertEqual(stats['pair_counts']['valid_pairs'], 420)
            self.assertEqual(int(graph['detail_pair_count'].sum()), 420)
            np.testing.assert_array_equal(graph['node_to_face'][graph['face_to_node'][transition['visible']]],
                                          transition['visible'])
            with self.assertRaisesRegex(ValueError, 'policy_architecture'):
                run_ppo_bootstrap(make(continuation, paired_path, window='adjacent'), data, data)
            run_ppo_bootstrap(make(continuation, paired_path, window='paired'), data, data)
            paired_final = torch.load(continuation / 'trajectory.pt', map_location='cpu')
            self.assertTrue(paired_final['completed'])
            self.assertTrue(paired_final['ppo_history'][0]['epochs'])

            capacity_dir = Path(root) / 'capacity'
            capacity_dir.mkdir()
            run_ppo_bootstrap(make(capacity_dir, ckpt, window='paired_capacity', rounds=2), data, data)
            capacity = torch.load(capacity_dir / 'trajectory.pt', map_location='cpu')
            self.assertTrue(capacity['completed'])
            self.assertTrue(capacity['ppo_history'][0]['epochs'])
            for transition in capacity['transitions']:
                graph = transition['policy_graph']
                self.assertEqual(graph['node_features'].shape[1], 21)
                self.assertTrue(graph['uv_capacity_valid'].any())
                np.testing.assert_array_equal(graph['node_to_face'][graph['face_to_node'][transition['visible']]],
                                              transition['visible'])

            from nerf import refinement_uv_episodes
            def campaign(directory, source):
                obj = make(directory, source, window='paired_capacity', rounds=3)
                obj.opt.refine_multiround_horizon = 3
                obj.opt.refine_experiment_steps = 10
                obj.opt.refine_ppo_episodes_per_update = 2
                return obj

            continuous_dir = Path(root) / 'episodes_continuous'
            interrupted_dir = Path(root) / 'episodes_interrupted'
            continuous = run_ppo_bootstrap(campaign(continuous_dir, ckpt), data, data)
            self.assertEqual(len(continuous['updates']), 1)
            self.assertTrue(continuous['updates'][0]['epochs'])
            self.assertGreater(continuous['updates'][0]['batch']['valid_actor_samples'], 0)
            self.assertGreater(continuous['updates'][0]['batch']['valid_critic_samples'], 0)
            self.assertAlmostEqual(continuous['updates'][0]['batch']['normalized_advantage_distribution']['mean'], 0.)
            original_save = refinement_uv_episodes._save

            def stop_in_second_episode(destination, progress):
                original_save(destination, progress)
                if (destination.endswith('episodes.pt') and progress['next_episode'] == 2 and
                        progress['active'] is not None and len(progress['active']['transitions']) == 1):
                    raise RuntimeError('simulated interruption')

            with mock.patch.object(refinement_uv_episodes, '_save', side_effect=stop_in_second_episode):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    run_ppo_bootstrap(campaign(interrupted_dir, ckpt), data, data)
            progress_path = interrupted_dir / 'episodes.pt'
            interrupted = torch.load(progress_path, map_location='cpu')
            self.assertEqual(len(interrupted['pending']), 1)
            self.assertEqual(len(interrupted['active']['transitions']), 1)
            self.assertEqual(interrupted['updates'], [])
            resume_trainer = campaign(interrupted_dir, progress_path)
            # New disabled source options are compatible with older single-source progress.
            resume_trainer.opt.refine_ppo_source_manifest = ''
            resume_trainer.opt.refine_record_dataset_provenance = False
            resumed = run_ppo_bootstrap(resume_trainer, data, data)
            for key in ('policy_state', 'last_generator_state'):
                torch.testing.assert_close(continuous[key], resumed[key], atol=0, rtol=0)
            self.assertEqual(continuous['updates'], resumed['updates'])
            self.assertEqual(continuous['updates'][0]['episode_ids'], [1, 2])
            archive = torch.load(interrupted_dir / 'batch_0001.pt', map_location='cpu')
            self.assertEqual([item['bootstrap_sha256'] for item in archive['episodes']], [file_sha256(ckpt)] * 2)
            self.assertNotEqual(*[item['seed'] for item in archive['episodes']])
            for item in archive['episodes']:
                self.assertEqual(item['selection_views'], [0])
                self.assertEqual(item['evaluation_views'], [1])
                self.assertEqual(item['training_seeds'], [item['seed'] + i for i in range(3)])
                self.assertEqual([t['round'] for t in item['transitions']], [1, 2, 3])
                self.assertEqual([len(t['training_indices']) for t in item['transitions']], [10] * 3)
                self.assertEqual(item['transitions'][0]['faces_before'], 2)
                self.assertEqual(item['final_global_step'], 30)
                self.assertEqual(len(item['lineage_returns']), 3)

    def test_alternating_round_resume_preserves_schedule(self):
        with tempfile.TemporaryDirectory() as root:
            ckpt, mesh = Path(root) / 'bootstrap', Path(root) / 'mesh'
            for source in (ckpt, mesh):
                source.write_text(source.name)
            def make(name, rounds, resume=''):
                output = Path(root) / name
                output.mkdir()
                obj = self.trainer(str(output), str(ckpt), str(mesh), resume, rounds=rounds)
                obj.opt.refine_uv_alternate_steps = 1
                obj.opt.refine_uv_pre_steps = 1
                obj.opt.refine_uv_alternate_lr = 1e-4
                return obj

            dataset = Dataset()
            torch.manual_seed(42)
            full = make('full', 2)
            refinement_multiround.run_multiround(full, dataset, dataset, [0], [1])
            torch.manual_seed(42)
            partial = make('partial', 1)
            refinement_multiround.run_multiround(partial, dataset, dataset, [0], [1])
            pending = str(Path(root) / 'partial' / 'trajectory.pt')
            resumed = make('resumed', 1, pending)
            refinement_multiround.run_multiround(resumed, dataset, dataset, [0], [1])
            expected, actual = (torch.load(Path(root) / leg / 'trajectory.pt', map_location='cpu')
                                for leg in ('full', 'resumed'))
            for key in ('model', 'mesh_optimizer', 'mesh_scheduler', 'policy', 'generator_state'):
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
            self.assertEqual(actual['global_step'], 4)
            # Last-round atlas-only work must not advance the vertex Adam step.
            mesh_optimizer = actual['mesh_optimizer']
            vertex_id, base_id, _ = mesh_optimizer['param_groups'][0]['params']
            self.assertEqual(int(mesh_optimizer['state'][vertex_id]['step']), 2)
            self.assertEqual(int(mesh_optimizer['state'][base_id]['step']), 4)
            self.assertEqual(actual['config']['uv_alternation']['steps'], 1)

    def test_lbfgs_ppo_trajectory_checkpoint_resume_and_rewards(self):
        from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
        from scripts.compare_uv_resume import compare_runs

        class Dataset8(Dataset):
            def collate(self, index):
                return {'index': index[0], 'images': torch.ones(1, 64, 4), 'H': 8, 'W': 8}

        with tempfile.TemporaryDirectory() as root:
            stage0, mesh = Path(root) / 'stage0', Path(root) / 'mesh'
            stage0.write_text('stage0')
            mesh.write_text('mesh')
            def make(output, resume='', stop=0):
                obj = self.trainer(str(output), 'scratch', str(mesh), str(resume), rounds=3)
                opt = obj.opt
                opt.stage, opt.refine_mode, opt.bound, opt.ind_dim, opt.gui = 1, 'local', 1, 0, False
                opt.refine_multiround, opt.stage0_checkpoint = True, str(stage0)
                opt.refine_ppo_bootstrap_steps, opt.refine_multiround_horizon = 2, 3
                opt.refine_selection_views, opt.refine_evaluation_views = [0], [1]
                opt.refine_ppo_baseline = 'critic'
                opt.refine_uv_alternate_steps, opt.refine_uv_pre_steps = 2, 1
                opt.refine_uv_alternate_lr, opt.refine_uv_solver = .01, 'lbfgs'
                if getattr(self, '_stateful_stop_test', False):
                    opt.refine_rank_stop = True
                    opt.refine_rank_stop_state = True
                opt.refine_stop_after_round = stop
                obj.uv_joint_initialization = {'version': 'test'}
                def evaluate(data):
                    m = obj.model
                    m.triangles_errors_id = (torch.arange(8).expand(8, 8) >= 4).long()
                    m.refinement_alpha = torch.full((8, 8), .8)
                    value = m.uv_appearance.base_logits.sigmoid().mean()
                    return value.expand(8, 8, 3), None, torch.ones(8, 8, 3), None
                obj.eval_step = evaluate
                return obj

            data = Dataset8()
            source = Path(root) / 'source'
            run_ppo_bootstrap(make(source, stop=1), data, data)
            bootstrap = source / 'bootstrap_stage1.pt'
            continuous, partial = Path(root) / 'continuous', Path(root) / 'partial'
            run_ppo_bootstrap(make(continuous, bootstrap), data, data)
            run_ppo_bootstrap(make(partial, bootstrap, stop=1), data, data)
            checkpoint = torch.load(partial / 'trajectory.pt', map_location='cpu')
            self.assertFalse(checkpoint['completed'])
            for key in ('uv_state', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'policy',
                        'policy_optimizer', 'ppo_critic', 'generator_state', 'ppo_rng_state', 'vertex_mapping'):
                self.assertIn(key, checkpoint)
            self.assertEqual(checkpoint['config']['uv_alternation']['solver'], 'lbfgs_feasible_backtracking_endpoint_v2')
            run_ppo_bootstrap(make(partial, partial / 'trajectory.pt'), data, data)
            result = compare_runs(str(continuous / 'trajectory.pt'), str(partial / 'trajectory.pt'))
            self.assertTrue(result['match'], result['failures'])
            final = torch.load(partial / 'trajectory.pt', map_location='cpu')
            self.assertTrue(final['completed'])
            self.assertTrue(final['ppo_history'][0]['epochs'])
            self.assertGreater(final['ppo_history'][0]['batch']['valid_actor_samples'], 0)
            self.assertEqual(len(final['transitions']), 3)
            for transition in final['transitions']:
                uv = transition['training_losses']['uv']
                self.assertEqual(uv['solver'], 'lbfgs')
                self.assertIn('one UV phase only', uv['history_scope'])
                self.assertIn('candidate endpoints only', uv['feasibility'])
                self.assertIn(uv['stage_status'], ('updated', 'no_accepted_update'))
                self.assertEqual(uv['stage_status'] == 'updated', uv['accepted'] > 0)
                self.assertEqual(len(transition['parent_face_id']), transition['faces_after'])
                self.assertEqual(len(transition['reward']), transition['faces_before'])
            self.assertEqual(final['uv_state']['uv_faces'].shape, final['triangles'].shape)

    def test_stateful_stop_trajectory_checkpoint_resume(self):
        self._stateful_stop_test = True
        self.test_lbfgs_ppo_trajectory_checkpoint_resume_and_rewards()

    def test_total_face_budget_exhaustion_and_resume(self):
        from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
        with tempfile.TemporaryDirectory() as root:
            stage0, mesh = Path(root) / 'stage0', Path(root) / 'mesh'
            stage0.write_text('stage0'); mesh.write_text('mesh')
            def make(output, resume='', total=2, stop=0, rounds=3):
                trainer = self.trainer(str(output), 'scratch', str(mesh), str(resume), rounds=rounds)
                opt = trainer.opt
                opt.stage, opt.refine_mode, opt.bound, opt.ind_dim, opt.gui = 1, 'local', 1, 0, False
                opt.refine_multiround, opt.stage0_checkpoint = True, str(stage0)
                opt.refine_ppo_bootstrap_steps, opt.refine_multiround_horizon = 2, 3
                opt.refine_selection_views, opt.refine_evaluation_views = [0], [1]
                opt.refine_ppo_baseline, opt.refine_total_face_budget = 'critic', total
                opt.refine_stop_after_round = stop
                trainer.uv_joint_initialization = {'version': 'test'}
                return trainer
            source = Path(root) / 'source'
            run_ppo_bootstrap(make(source, stop=1), Dataset(), Dataset())
            bootstrap = source / 'bootstrap_stage1.pt'
            partial = Path(root) / 'partial'
            run_ppo_bootstrap(make(partial, bootstrap, stop=1), Dataset(), Dataset())
            saved = torch.load(partial / 'trajectory.pt', map_location='cpu')
            self.assertEqual(saved['total_face_budget_state']['initial_faces'], 2)
            self.assertEqual(saved['total_face_budget_state']['remaining'], 0)
            run_ppo_bootstrap(make(partial, partial / 'trajectory.pt'), Dataset(), Dataset())
            saved = torch.load(partial / 'trajectory.pt', map_location='cpu')
            self.assertEqual(saved['total_face_budget_state']['added_faces'], 2)
            self.assertEqual(saved['global_step'], 8)
            self.assertEqual([t['effective_face_budget'] for t in saved['transitions']], [2, 0, 0])
            self.assertEqual([t['event']['added_faces'] for t in saved['transitions']], [2, 0, 0])
            self.assertTrue(all(not t['decision_mask'].any() for t in saved['transitions'][1:]))
            damaged = copy.deepcopy(saved)
            damaged['total_face_budget_state']['initial_faces'] += 1
            damaged_path = Path(root) / 'damaged.pt'
            torch.save(damaged, damaged_path)
            with self.assertRaisesRegex(ValueError, 'budget state'):
                run_ppo_bootstrap(make(Path(root) / 'damaged_run', damaged_path), Dataset(), Dataset())
            next_segment = Path(root) / 'next_segment'
            run_ppo_bootstrap(make(next_segment, partial / 'trajectory.pt'), Dataset(), Dataset())
            resumed = torch.load(next_segment / 'trajectory.pt', map_location='cpu')
            self.assertEqual(resumed['global_step'], 14)
            self.assertEqual(resumed['total_face_budget_state'], saved['total_face_budget_state'])
            self.assertTrue(resumed['ppo_history'][-1]['batch']['actor_update_skipped'])
            constrained = Path(root) / 'constrained'
            run_ppo_bootstrap(make(constrained, bootstrap, total=1), Dataset(), Dataset())
            state = torch.load(constrained / 'trajectory.pt', map_location='cpu')
            self.assertEqual(state['total_face_budget_state']['remaining'], 1)
            self.assertEqual(state['total_face_budget_state']['added_faces'], 0)
            self.assertTrue(state['ppo_history'][0]['batch']['actor_update_skipped'])
            partial_budget = Path(root) / 'partial_budget'
            run_ppo_bootstrap(make(partial_budget, bootstrap, total=3), Dataset(), Dataset())
            state = torch.load(partial_budget / 'trajectory.pt', map_location='cpu')
            rows = state['transitions']
            self.assertEqual(rows[0]['event']['added_faces'], 2)
            self.assertEqual(rows[1]['effective_face_budget'], 1)
            self.assertLessEqual(state['total_face_budget_state']['added_faces'], 3)

    def test_ppo_transaction_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as root:
            ckpt, mesh = os.path.join(root, 'bootstrap'), os.path.join(root, 'mesh')
            for p in (ckpt, mesh):
                with open(p, 'w') as f: f.write(p)
            dirs = [os.path.join(root, x) for x in ('full', 'interrupted', 'resume')]
            for p in dirs: os.mkdir(p)
            torch.manual_seed(2)
            full = self.trainer(dirs[0], ckpt, mesh)
            initial_atlas = full.model.uv_appearance.base_logits.detach().clone()
            refinement_multiround.run_multiround(full, Dataset(), Dataset(), [0], [1])
            torch.manual_seed(2)
            partial = self.trainer(dirs[1], ckpt, mesh)
            real_save = refinement_multiround._save
            def stop_after_save(path, state):
                real_save(path, state)
                raise RuntimeError('simulated interruption')
            with mock.patch.object(refinement_multiround, '_save', side_effect=stop_after_save):
                with self.assertRaisesRegex(RuntimeError, 'interruption'):
                    refinement_multiround.run_multiround(partial, Dataset(), Dataset(), [0], [1])
            restored = self.trainer(dirs[2], ckpt, mesh, os.path.join(dirs[1], 'trajectory.pt'))
            refinement_multiround.run_multiround(restored, Dataset(), Dataset(), [0], [1])
            a = torch.load(os.path.join(dirs[0], 'trajectory.pt'), map_location='cpu')
            b = torch.load(os.path.join(dirs[2], 'trajectory.pt'), map_location='cpu')
            self.assertGreater(len(a['triangles']), 2)
            self.assertEqual(a['global_step'], 4)
            self.assertGreater(a['ppo_history'][0]['batch']['valid_actor_samples'], 0)
            self.assertEqual(len(a['ppo_history'][0]['epochs']), 3)
            self.assertFalse(torch.equal(initial_atlas, a['uv_state']['appearance']['base_logits']))
            torch.testing.assert_close(a['vertices'], b['vertices'])
            torch.testing.assert_close(a['triangles'], b['triangles'])
            torch.testing.assert_close(a['uv_state']['uv_faces'], b['uv_state']['uv_faces'])
            torch.testing.assert_close(a['uv_state']['uv_vertices'], b['uv_state']['uv_vertices'])
            for k in a['uv_state']['appearance']:
                torch.testing.assert_close(a['uv_state']['appearance'][k], b['uv_state']['appearance'][k])
            for k in a['policy']:
                torch.testing.assert_close(a['policy'][k], b['policy'][k])
            for parameter_id, state in a['mesh_optimizer']['state'].items():
                for key, value in state.items():
                    other = b['mesh_optimizer']['state'][parameter_id][key]
                    if torch.is_tensor(value): torch.testing.assert_close(value, other)
                    else: self.assertEqual(value, other)
            self.assertEqual(a['mesh_scheduler']['last_epoch'], 4)
            self.assertEqual(b['mesh_scheduler']['last_epoch'], 4)
            self.assertTrue(all(not p.requires_grad for p in restored.model.color_net.parameters()))

            # Simulate the pre-version checkpoint format and ensure the next
            # round keeps rank order rather than reinterpreting its RNG.
            legacy_path = os.path.join(dirs[1], 'trajectory.pt')
            legacy = torch.load(legacy_path, map_location='cpu')
            self.assertEqual(legacy['config'].pop('categorical_candidate_order'), 'face_id_ascending_v1')
            torch.save(legacy, legacy_path)
            legacy_restored = self.trainer(dirs[2], ckpt, mesh, legacy_path)
            with mock.patch.object(refinement_multiround, 'candidates_in_face_id_order',
                                   side_effect=AssertionError('legacy FFT must keep rank order')):
                refinement_multiround.run_multiround(legacy_restored, Dataset(), Dataset(), [0], [1])
            legacy_result = torch.load(os.path.join(dirs[2], 'trajectory.pt'), map_location='cpu')
            self.assertNotIn('categorical_candidate_order', legacy_result['config'])
            self.assertEqual(len(legacy_result['transitions']), 2)

    def test_completed_legacy_fft_resume_allows_only_disabled_evaluation_default(self):
        from nerf.refinement_rl import file_sha256

        with tempfile.TemporaryDirectory() as root:
            ckpt, mesh = Path(root) / 'bootstrap', Path(root) / 'mesh'
            for path in (ckpt, mesh):
                path.write_text(path.name)
            original, resumed = [Path(root) / name for name in ('original', 'resumed')]
            original.mkdir()
            resumed.mkdir()
            full = self.trainer(str(original), str(ckpt), str(mesh))
            full.opt.ssaa = 1
            refinement_multiround.run_multiround(full, Dataset(), Dataset(), [0], [1])
            legacy_path = original / 'trajectory.pt'
            state = torch.load(legacy_path, map_location='cpu')
            self.assertTrue(state['completed'])
            self.assertTrue(state['policy_optimizer']['state'])
            state['config'].pop('categorical_candidate_order')
            self.assertNotIn('refine_uv_short_eval', state['config']['options'])
            torch.save(state, legacy_path)
            original_hash = file_sha256(legacy_path)

            def resume(**options):
                trainer = self.trainer(str(resumed), str(ckpt), str(mesh), str(legacy_path), rounds=1)
                trainer.opt.refine_uv_short_eval = False
                trainer.opt.ssaa = 1
                for key, value in options.items():
                    setattr(trainer.opt, key, value)
                refinement_multiround.run_multiround(trainer, Dataset(), Dataset(), [0], [1])

            with mock.patch.object(refinement_multiround, 'candidates_in_face_id_order',
                                   side_effect=AssertionError('legacy FFT must retain rank order')):
                resume()
            continued = torch.load(resumed / 'trajectory.pt', map_location='cpu')
            self.assertNotIn('categorical_candidate_order', continued['config'])
            self.assertEqual(continued['global_step'], state['global_step'] + 2)
            self.assertEqual(len(continued['history']), 2)
            self.assertFalse(continued['completed'])  # No second PPO update yet.
            for key in ('policy', 'policy_optimizer'):
                torch.testing.assert_close(continued[key], state[key], rtol=0, atol=0)

            with self.assertRaisesRegex(ValueError, r'options\.refine_uv_short_eval'):
                resume(refine_uv_short_eval=True)
            with self.assertRaisesRegex(ValueError, r'options\.ssaa'):
                resume(ssaa=2)
            with self.assertRaisesRegex(ValueError, r'ppo\.epochs'):
                resume(refine_ppo_epochs=9)
            ckpt.write_text('changed bootstrap')
            mesh.write_text('changed mesh')
            with self.assertRaisesRegex(ValueError, r'checkpoint_sha256.*mesh_sha256'):
                resume()
            self.assertEqual(file_sha256(legacy_path), original_hash)


if __name__ == '__main__': unittest.main()
