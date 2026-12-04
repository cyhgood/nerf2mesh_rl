"""Synthetic source fixtures; these are not real-scene validation."""
import copy
import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
from nerf.refinement_rl import file_sha256
from nerf.refinement_uv_sources import dataset_provenance, load_sources, load_scene_datasets
from nerf.refinement_multiround import lineage_returns
from scripts.compare_uv_resume import Comparison, trajectory_record
import test_uv_ppo_integration
from test_uv_paired_episodes import Dataset8, train_step, eval_step, post_train_step


class MultiSourceTest(unittest.TestCase):
    def test_two_synthetic_sources_round_robin_and_resume(self):
        from nerf import refinement_uv_episodes
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def scene(name):
                folder = root / name; folder.mkdir()
                for split in ('train', 'val'):
                    (folder / split).mkdir()
                    (folder / split / 'image.png').write_bytes((name + split).encode())
                    (folder / split / 'image2.png').write_bytes((name + split + '2').encode())
                    (folder / ('transforms_' + split + '.json')).write_text(json.dumps({'frames': [
                        {'file_path': split + '/image'}, {'file_path': split + '/image2'}]}))
                return folder
            scenes = [scene('scene_a'), scene('scene_b')]
            meshes = [root / 'mesh_a', root / 'mesh_b']; stages = [root / 'stage_a', root / 'stage_b']
            for i in range(2):
                meshes[i].write_text('mesh' + str(i)); stages[i].write_text('stage' + str(i))
            def make(out, source='', *, index=0, multi=False, manifest=''):
                trainer = test_uv_ppo_integration.UVPPOTest().trainer(str(out), 'scratch', str(meshes[index]), str(source), rounds=3)
                for name, fn in [('train_step', train_step), ('eval_step', eval_step), ('post_train_step', post_train_step)]:
                    setattr(trainer, name, types.MethodType(fn, trainer))
                o = trainer.opt
                o.stage, o.refine_mode, o.bound, o.ind_dim, o.gui = 1, 'local', 1, 0, False
                o.refine_multiround, o.stage0_checkpoint, o.path = True, str(stages[index]), str(scenes[index])
                o.data_format, o.train_split, o.downscale, o.scale = 'nerf', 'train', 1, .33
                o.offset, o.min_near, o.color_space = [0, 0, 0], .05, 'srgb'
                o.refine_ppo_bootstrap_steps, o.refine_multiround_horizon = 2, 3
                o.refine_selection_views, o.refine_evaluation_views = [0], [1]
                o.refine_ppo_baseline, o.refine_experiment_steps = 'critic', 5
                o.refine_fft_detail, o.refine_fft_detail_window = True, 'paired_capacity'
                o.refine_paired_reward, o.refine_ppo_reward_source = True, 'paired'
                o.refine_multiround_detail_weight = .5
                o.refine_uv_alternate_steps, o.refine_uv_pre_steps = 1, 2
                o.refine_uv_alternate_lr, o.refine_uv_solver = .01, 'lbfgs'
                o.refine_ppo_episodes_per_update, o.refine_ppo_episode_updates = (2 if multi else 1), 1
                o.refine_stop_after_round = 0 if multi else 1
                o.refine_uv_resume_audit = False
                o.refine_ppo_source_manifest = str(manifest)
                o.refine_record_dataset_provenance = not multi
                trainer.fp16 = o.fp16 = True
                trainer.scaler = torch.amp.GradScaler('cpu', enabled=True)
                trainer.uv_joint_initialization = {'version': 'synthetic-test'}
                if index:
                    trainer.model.vertices[1, 0] += .15
                    trainer.model.triangles = torch.tensor([[0, 1, 3], [1, 2, 3]], dtype=torch.int32)
                    trainer.model.uv_faces = trainer.model.triangles.clone()
                    with torch.no_grad(): trainer.model.uv_appearance.base_logits.add_(.2)
                if not multi:
                    trainer._dataset_provenance_on_load = dataset_provenance(o, scenes[index])
                    trainer._asset_provenance_on_load = {'stage0_sha256': file_sha256(str(stages[index])),
                                                         'initial_mesh_sha256': file_sha256(str(meshes[index]))}
                return trainer
            class SyntheticDataset(Dataset8):
                def __init__(self, source): self.root_path = str(source)
            checkpoints = []
            for i in range(2):
                out = root / ('bootstrap_' + str(i)); d = SyntheticDataset(scenes[i])
                run_ppo_bootstrap(make(out, index=i), d, d)
                checkpoints.append(out / 'bootstrap_stage1.pt')
            saved = [torch.load(p, map_location='cpu', weights_only=False) for p in checkpoints]
            self.assertEqual(len(saved[0]['stage1_topology']['vertices']), len(saved[1]['stage1_topology']['vertices']))
            self.assertFalse(torch.equal(saved[0]['stage1_topology']['triangles'], saved[1]['stage1_topology']['triangles']))
            self.assertNotEqual(saved[0]['uv_state']['mesh_sha256'], saved[1]['uv_state']['mesh_sha256'])
            from nerf import refinement_ppo_bootstrap
            real_train = refinement_ppo_bootstrap._train_branch
            for name, target, message in (
                    ('data', scenes[0] / 'train' / 'image.png', 'dataset files changed during bootstrap warmup'),
                    ('stage0', stages[0], 'Stage 0 checkpoint or initial mesh changed during bootstrap warmup')):
                before = target.read_bytes()
                def mutate_after_warmup(*args, **kwargs):
                    value = real_train(*args, **kwargs)
                    target.write_bytes(b'changed during warmup')
                    return value
                out = root / ('changed_' + name)
                try:
                    with mock.patch.object(refinement_ppo_bootstrap, '_train_branch', side_effect=mutate_after_warmup):
                        with self.assertRaisesRegex(ValueError, message):
                            run_ppo_bootstrap(make(out, index=0), SyntheticDataset(scenes[0]), SyntheticDataset(scenes[0]))
                    self.assertFalse((out / 'bootstrap_stage1.pt').exists())
                finally:
                    target.write_bytes(before)
            entries = []
            for i in range(2):
                entries.append({'id': 'source_' + str(i), 'dataset': str(scenes[i]), 'bootstrap': str(checkpoints[i]),
                    'stage0_checkpoint': str(stages[i]), 'mesh': str(meshes[i]),
                    'dataset_sha256': saved[i]['dataset_provenance']['sha256'], 'bootstrap_sha256': file_sha256(str(checkpoints[i])),
                    'stage0_sha256': file_sha256(str(stages[i])), 'mesh_sha256': file_sha256(str(meshes[i])),
                    'selection_views': [i], 'reward_views': [i], 'evaluation_views': [1 - i]})
            manifest = root / 'sources.json'
            document = {'version': 'uv_ppo_training_sources_v1', 'training': entries,
                        'heldout': [{'id': 'future_test_only', 'dataset': str(root / 'future_scene')}]}
            manifest.write_text(json.dumps(document))
            from scripts.describe_uv_training_source import main as describe_source
            source_stdout = io.StringIO()
            args = ['describe_uv_training_source.py', '--id', 'source_0', '--dataset', str(scenes[0]),
                    '--bootstrap', str(checkpoints[0]), '--stage0-checkpoint', str(stages[0]), '--mesh', str(meshes[0]),
                    '--selection-views', '0', '--reward-views', '0', '--evaluation-views', '1']
            with mock.patch.object(sys, 'argv', args), redirect_stdout(source_stdout):
                describe_source()
            self.assertEqual(json.loads(source_stdout.getvalue()), entries[0])
            provider_calls = []
            class MockProvider(SyntheticDataset):
                def __init__(self, opt, device, type):
                    provider_calls.append((opt.path, type))
                    super().__init__(opt.path)
            check_trainer = make(root / 'verify_loader', checkpoints[0], multi=True, manifest=manifest)
            checked_registry = load_sources(check_trainer, manifest)
            with mock.patch.dict(sys.modules, {'nerf.provider': types.SimpleNamespace(NeRFDataset=MockProvider)}):
                load_scene_datasets(check_trainer, checked_registry['sources'][1])
            self.assertEqual(provider_calls, [(str(scenes[1]), 'train'), (str(scenes[1]), 'val')])
            loaded_ids = []
            def fake_scene_loader(trainer, source):
                loaded_ids.append(source['id'])
                d = SyntheticDataset(source['dataset'])
                return d, d
            data = SyntheticDataset(scenes[0]); full = root / 'full'; interrupted = root / 'interrupted'
            real_save = refinement_uv_episodes._save
            def interrupt(path, progress):
                real_save(path, progress)
                if (str(path).endswith('episodes.pt') and progress['next_episode'] == 2 and
                        progress.get('active') is not None and len(progress['active']['transitions']) == 1):
                    raise RuntimeError('controlled stop')
            with mock.patch('nerf.refinement_uv_sources.load_scene_datasets', side_effect=fake_scene_loader):
                continuous = run_ppo_bootstrap(make(full, checkpoints[0], multi=True, manifest=manifest), data, data)
                with mock.patch.object(refinement_uv_episodes, '_save', side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, 'controlled stop'):
                        run_ppo_bootstrap(make(interrupted, checkpoints[0], multi=True, manifest=manifest), data, data)
                partial_path = interrupted / 'episodes.pt'
                partial = torch.load(partial_path, map_location='cpu', weights_only=False)
                self.assertEqual(partial['pending'][0]['source']['id'], 'source_0')
                self.assertEqual(partial['active']['episode_source']['id'], 'source_1')
                bad_resume_dir = root / 'bad_resume'; bad_resume_dir.mkdir()
                bad_resume = copy.deepcopy(partial)
                bad_resume['active']['episode_source']['id'] = 'source_0'
                bad_resume_path = bad_resume_dir / 'episodes.pt'; torch.save(bad_resume, bad_resume_path)
                with self.assertRaisesRegex(ValueError, 'Active episode source does not match'):
                    run_ppo_bootstrap(make(bad_resume_dir, bad_resume_path, multi=True, manifest=manifest), data, data)
                resumed = run_ppo_bootstrap(make(interrupted, partial_path, multi=True, manifest=manifest), data, data)
            self.assertEqual(loaded_ids, ['source_0', 'source_1', 'source_0', 'source_1', 'source_1', 'source_1'])
            self.assertEqual(len(resumed['updates']), 1)
            self.assertEqual([e['source']['id'] for e in resumed['completed_episodes']], ['source_0', 'source_1'])
            self.assertEqual([e['selection_views'] for e in resumed['completed_episodes']], [[0], [1]])
            self.assertEqual([e['reward_views'] for e in resumed['completed_episodes']], [[0], [1]])
            self.assertEqual([e['evaluation_views'] for e in resumed['completed_episodes']], [[1], [0]])
            self.assertEqual(len({e['bootstrap_sha256'] for e in resumed['completed_episodes']}), 2)
            self.assertEqual(len({e['sampled_policy_sha256'] for e in resumed['completed_episodes']}), 1)
            for first, second in zip(continuous['completed_episodes'], resumed['completed_episodes']):
                self.assertTrue(second['bootstrap_start']['exact_match'])
                self.assertEqual(len(second['transitions']), 3)
                self.assertTrue(all(len(row['training_indices']) == 5 for row in second['rounds']))
                self.assertTrue(all(row['control_live_state_isolation']['unchanged'] for row in second['rounds']))
                self.assertGreater(second['valid_actor_samples'], 0)
                for expected, actual in zip(lineage_returns(second['transitions'], .9), second['lineage_returns']):
                    np.testing.assert_allclose(expected, actual, equal_nan=True)
                for a, b in zip(first['transitions'], second['transitions']):
                    c = Comparison(0., 0.); c.group('transition', trajectory_record(a), trajectory_record(b))
                    self.assertFalse(c.failures, c.failures)
            for key in ('policy_state', 'last_rng_state', 'last_generator_state'):
                c = Comparison(0., 0.); c.group(key, continuous[key], resumed[key]); self.assertFalse(c.failures, c.failures)
            # A changed source file cannot be used for resume even when vertex counts match.
            meshes[1].write_text('changed mesh')
            with self.assertRaisesRegex(ValueError, 'mesh_sha256 mismatch'):
                load_sources(make(root / 'verify', checkpoints[0], multi=True, manifest=manifest), manifest)
            progress_hash = file_sha256(str(partial_path))
            with self.assertRaisesRegex(ValueError, 'mesh_sha256 mismatch'):
                run_ppo_bootstrap(make(interrupted, partial_path, multi=True, manifest=manifest), data, data)
            self.assertEqual(progress_hash, file_sha256(str(partial_path)))
            meshes[1].write_text('mesh1')
            stages[1].write_text('changed stage0')
            with self.assertRaisesRegex(ValueError, 'stage0_sha256 mismatch'):
                load_sources(make(root / 'verify', checkpoints[0], multi=True, manifest=manifest), manifest)
            stages[1].write_text('stage1')
            image = scenes[1] / 'train' / 'image.png'; image.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'dataset_sha256 mismatch'):
                load_sources(make(root / 'verify', checkpoints[0], multi=True, manifest=manifest), manifest)
            image.write_bytes(b'scene_btrain')
            bad = copy.deepcopy(document); bad['heldout'] = [{'id': 'held', 'dataset': str(scenes[0])}]
            invalid = root / 'invalid.json'; invalid.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'Held-out scenes must be disjoint'):
                load_sources(make(root / 'verify', checkpoints[0], multi=True, manifest=invalid), invalid)
            corrupted = copy.deepcopy(saved[1]); corrupted['stage1_topology']['vertices'][0, 0] += .1
            bad_checkpoint = root / 'corrupted.pt'; torch.save(corrupted, bad_checkpoint)
            bad = copy.deepcopy(document); bad['training'][1]['bootstrap'] = str(bad_checkpoint)
            bad['training'][1]['bootstrap_sha256'] = file_sha256(str(bad_checkpoint))
            invalid.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'UV topology/geometry fingerprint mismatch'):
                load_sources(make(root / 'verify', checkpoints[0], multi=True, manifest=invalid), invalid)
            corrupted = copy.deepcopy(saved[1])
            corrupted['uv_state']['uv_faces'][0, 0] = corrupted['uv_state']['uv_faces'][0, 1]
            torch.save(corrupted, bad_checkpoint)
            bad['training'][1]['bootstrap_sha256'] = file_sha256(str(bad_checkpoint))
            invalid.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'UV corner indices alias different geometry vertices'):
                load_sources(make(root / 'verify', checkpoints[0], multi=True, manifest=invalid), invalid)
            corrupted = copy.deepcopy(saved[1]); corrupted.pop('dataset_provenance')
            torch.save(corrupted, bad_checkpoint)
            bad['training'][1]['bootstrap_sha256'] = file_sha256(str(bad_checkpoint))
            invalid.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'lacks matching embedded dataset provenance'):
                load_sources(make(root / 'verify', checkpoints[0], multi=True, manifest=invalid), invalid)
            corrupted = copy.deepcopy(saved[1])
            wrong_atlas = torch.zeros(1, 3, 8, 8)
            corrupted['uv_state']['appearance']['base_logits'] = wrong_atlas
            corrupted['model']['uv_appearance.base_logits'] = wrong_atlas.clone()
            torch.save(corrupted, bad_checkpoint)
            bad['training'][1]['bootstrap_sha256'] = file_sha256(str(bad_checkpoint))
            invalid.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'resolution does not match'):
                load_sources(make(root / 'verify', checkpoints[0], multi=True, manifest=invalid), invalid)
            bad_precision = make(root / 'verify', checkpoints[0], multi=True, manifest=manifest)
            bad_precision.fp16 = bad_precision.opt.fp16 = False
            bad_precision.scaler = torch.amp.GradScaler('cpu', enabled=False)
            with self.assertRaisesRegex(ValueError, 'precision/GradScaler mismatch'):
                load_sources(bad_precision, manifest)


if __name__ == '__main__': unittest.main()
