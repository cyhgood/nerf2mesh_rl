import copy
import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from nerf.refinement_candidates import FEATURE_VERSION
from nerf.refinement_fft import FFT_FEATURE_VERSION, FFT_POLICY_VERSION, FFT_REWARD_VERSION
from nerf.refinement_fft_evaluation import prepare_options, run_fft_comparison, validate_optimizer_shapes
from nerf.refinement_gnn import RankedFFTFacePolicy
from nerf.refinement_rl import file_sha256
from nerf.stage1_topology_checkpoint import capture_topology
from test_stage1_short_comparison import Model


class Dataset:
    poses = [0, 1, 2]
    images = True
    def __init__(self, split): self.split = split
    def collate(self, index):
        return {'index': index[0], 'images': torch.ones(1, 3, 4), 'H': 1, 'W': 3, 'split': self.split}


class FFTEvaluationTest(unittest.TestCase):
    def test_optimizer_shape_validation(self):
        parameter = torch.nn.Parameter(torch.zeros(3))
        optimizer = torch.optim.Adam([parameter])
        optimizer.state[parameter]['exp_avg'] = torch.zeros(2)
        with self.assertRaisesRegex(ValueError, 'shape does not match'):
            validate_optimizer_shapes(optimizer)

    def test_full_three_branch_and_hash_validation(self):
        with tempfile.TemporaryDirectory() as root:
            stage0, mesh = os.path.join(root, 'stage0'), os.path.join(root, 'mesh')
            for path in (stage0, mesh):
                with open(path, 'w') as f: f.write(path)
            model = Model(); optim_fn = lambda m: torch.optim.Adam(m.parameters(), lr=.01)
            scheduler_fn = lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda _: 1.)
            optimizer = optim_fn(model); scheduler = scheduler_fn(optimizer)
            scaler = torch.cuda.amp.GradScaler(enabled=False)
            (model.color.square() + model.vertices_offsets.square().sum()).backward()
            optimizer.step(); optimizer.zero_grad(); scheduler.step()
            bootstrap = {'stage': 1, 'model': copy.deepcopy(model.state_dict()), 'stage1_topology': capture_topology(model),
                         'mesh_optimizer': optimizer.state_dict(), 'mesh_scheduler': scheduler.state_dict(),
                         'scaler': scaler.state_dict(), 'global_step': 1000, 'stage0_checkpoint': stage0,
                         'stage0_sha256': file_sha256(stage0), 'initial_mesh_sha256': file_sha256(mesh),
                         'vertex_gradient_state': {'ema': np.full(4, .2), 'seen': np.ones(4, bool)}}
            bootpath = os.path.join(root, 'bootstrap.pt'); torch.save(bootstrap, bootpath)
            policy = RankedFFTFacePolicy(); policy_path = os.path.join(root, 'trajectory.pt')
            config = {'checkpoint_sha256': file_sha256(bootpath), 'mesh_sha256': file_sha256(mesh), 'mesh': mesh,
                      'policy_architecture': FFT_POLICY_VERSION, 'texture_feature_version': FFT_FEATURE_VERSION,
                      'reward_version': FFT_REWARD_VERSION, 'feature_version': FEATURE_VERSION, 'policy_type': 'gnn',
                      'action_mode': 'categorical', 'weights': [0, 1, 0, 0], 'fft_config': {'cutoff': .08},
                      'seed': 7, 'selection_views': [0], 'evaluation_views': [1],
                      'options': {'refine_candidate_mode': 'area', 'refine_candidate_fraction': .5}}
            torch.save({'config': config, 'policy': policy.state_dict()}, policy_path)
            opt = SimpleNamespace(refine_fft_bootstrap=bootpath, refine_multibranch_policy=policy_path,
                refine_fft_short_eval=True, refine_selection_views=None, refine_evaluation_views=None,
                refine_experiment_output=os.path.join(root, 'out'), refine_face_budget=2, refine_experiment_steps=2,
                refine_multibranch_rounds=3, refine_multibranch_total_budget=6, refine_random_seeds=[0],
                refine_multiround=False, refine_rl=False, refine_compare_random=False, refine_rl_eval=False,
                refine_multibranch_compare_policy='', refine_observation_graph=False)
            loaded = prepare_options(opt)
            self.assertEqual(opt.refine_selection_views, [0]); self.assertEqual(opt.refine_evaluation_views, [1])
            trainer = SimpleNamespace(opt=opt, model=model, device=torch.device('cpu'), optimizer_fn=optim_fn,
                                      lr_scheduler_fn=scheduler_fn, scaler=scaler, global_step=0,
                                      criterion=torch.nn.SmoothL1Loss(reduction='none'), log=lambda *x: None,
                                      post_train_step=lambda: None)
            observed = []
            def eval_step(data):
                observed.append(data['split'])
                count = len(model.triangles)
                model.triangles_errors_id = torch.tensor([[0, min(1, count - 1), -1]])
                model.refinement_alpha = torch.tensor([[.6, .8, 0.]])
                return torch.full((1, 3, 3), float(model.color.detach())), None, torch.ones(1, 3, 3), None
            trainer.eval_step = eval_step
            trainer.train_step = lambda data: (None, None, (model.color - .8).square() + (model.vertices_offsets - .1).square().sum())
            run_fft_comparison(trainer, Dataset('train'), Dataset('val'), loaded)
            with open(os.path.join(opt.refine_experiment_output, 'multibranch_comparison.json')) as f: result = json.load(f)
            self.assertEqual([b['method'] for b in result['branches']], ['rl', 'high_error', 'random'])
            self.assertEqual(result['selection_dataset'], 'train'); self.assertEqual(result['evaluation_dataset'], 'validation')
            self.assertEqual(set(observed), {'train', 'val'})
            for branch in result['branches']:
                self.assertEqual(branch['initial_faces'], 2)
                self.assertEqual([r['training_indices'] for r in branch['rounds']], result['training_indices'])
                for r in branch['rounds']:
                    self.assertLessEqual(r['actual_added_faces'], 2)
                    self.assertEqual(r['unfilled_budget'], 2-r['actual_added_faces'])
                    self.assertIn('overall', r['metrics'])
            reference_dir = opt.refine_experiment_output
            no_opt = copy.copy(opt)
            no_opt.refine_fft_no_refine_reference = reference_dir
            no_opt.refine_selection_views = None; no_opt.refine_evaluation_views = None
            no_opt.refine_experiment_output = os.path.join(root, 'no_refine')
            no_checkpoint = prepare_options(no_opt)
            model = Model()
            trainer = SimpleNamespace(opt=no_opt, model=model, device=torch.device('cpu'), optimizer_fn=optim_fn,
                                      lr_scheduler_fn=scheduler_fn, scaler=torch.cuda.amp.GradScaler(enabled=False),
                                      global_step=0, criterion=torch.nn.SmoothL1Loss(reduction='none'),
                                      log=lambda *x: None, post_train_step=lambda: None)
            trainer.eval_step = eval_step
            trainer.train_step = lambda data: (None, None, (model.color - .8).square() + (model.vertices_offsets - .1).square().sum())
            run_fft_comparison(trainer, Dataset('train'), Dataset('val'), no_checkpoint)
            with open(os.path.join(no_opt.refine_experiment_output, 'multibranch_comparison.json')) as f:
                no_result = json.load(f)
            branch = no_result['branches'][0]
            self.assertEqual(branch['method'], 'no_refine')
            self.assertEqual(branch['initial_faces'], branch['final_faces'])
            self.assertEqual(branch['optimizer_steps_before']['max'], 1.)
            self.assertEqual(branch['optimizer_steps_after']['max'], 7.)
            self.assertEqual([r['training_indices'] for r in branch['rounds']], result['training_indices'])
            self.assertEqual([r['training_seed'] for r in branch['rounds']], result['training_seeds'])
            self.assertTrue(all(r['actual_added_faces'] == 0 for r in branch['rounds']))
            bad_no_opt = copy.copy(no_opt); bad_no_opt.refine_experiment_steps = 3
            with self.assertRaisesRegex(ValueError, 'views, schedule or budget'):
                prepare_options(bad_no_opt)
            bad = copy.deepcopy(config); bad['checkpoint_sha256'] = 'wrong'
            torch.save({'config': bad, 'policy': policy.state_dict()}, policy_path)
            with self.assertRaisesRegex(ValueError, 'Bootstrap hash'):
                prepare_options(opt)


if __name__ == '__main__': unittest.main()
