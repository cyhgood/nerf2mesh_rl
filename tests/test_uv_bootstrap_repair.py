"""Standalone repair tests use CPU raster substitutes, not real CUDA scenes."""
import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from nerf.refinement_rl import file_sha256
from nerf.refinement_scaler import precision_info
from nerf.refinement_uv_bootstrap_repair import run_bootstrap_repair
from nerf.refinement_uv_evaluation import _live_state, _state_hash
from nerf.refinement_uv_repair import UVRepairError
from nerf.refinement_uv_sources import dataset_provenance, load_sources
from nerf.uv_refinement import UVAppearance
import test_uv_ppo_integration


def fake_rasterize(context, clip, faces, resolution):
    h, w = resolution
    uv = ((clip[0, :, :2] + 1) / 2).cpu().numpy()
    ids = faces.cpu().numpy()
    xx, yy = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)
    result = np.zeros((h, w, 4), dtype=np.float32)
    for i, tri in enumerate(uv[ids]):
        a, b = tri[1] - tri[0], tri[2] - tri[0]
        det = a[0] * b[1] - a[1] * b[0]
        dx, dy = xx - tri[0, 0], yy - tri[0, 1]
        u = (dx * b[1] - dy * b[0]) / det
        v = (a[0] * dy - a[1] * dx) / det
        mask = (u >= 0) & (v >= 0) & (u + v <= 1)
        result[mask, 0] = u[mask]; result[mask, 1] = v[mask]; result[mask, 3] = i + 1
    return torch.from_numpy(result[None]), None


def fake_interpolate(values, raster, faces):
    output = torch.zeros((*raster.shape[:-1], values.shape[-1]), dtype=values.dtype)
    visible = raster[0, ..., 3] > 0
    ids = raster[0, ..., 3][visible].long() - 1
    points = values[0, faces.long()[ids]]
    u = raster[0, ..., 0][visible][:, None]; v = raster[0, ..., 1][visible][:, None]
    output[0][visible] = points[:, 0] * (1 - u - v) + points[:, 1] * u + points[:, 2] * v
    return output, None


class StandaloneRepairTest(unittest.TestCase):
    def test_two_independent_bootstraps_and_failure_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); scene = root / 'scene'; scene.mkdir()
            for split in ('train', 'val'):
                (scene / split).mkdir()
                (scene / split / 'image.png').write_bytes((split + '-synthetic').encode())
                (scene / ('transforms_' + split + '.json')).write_text(json.dumps({'frames': [{'file_path': split + '/image'}]}))
            stage0 = root / 'stage0'; mesh = root / 'mesh'
            stage0.write_text('synthetic Stage 0'); mesh.write_text('synthetic mesh')
            xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]], np.float32)
            uv = np.vstack((xy * .2 + .04, [[.6, .6], [.75, .6], [.6, .75], [.63, .68]])).astype(np.float32)
            faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [5, 6, 7], [5, 6, 8]], np.int32)
            class Dataset(test_uv_ppo_integration.Dataset):
                root_path = str(scene)
            data = Dataset()
            def make(value):
                t = test_uv_ppo_integration.UVPPOTest().trainer(str(root / 'not-used'), 'scratch', str(mesh))
                o = t.opt
                o.path, o.stage0_checkpoint, o.mesh = str(scene), str(stage0), str(mesh)
                o.data_format, o.train_split, o.downscale, o.scale = 'nerf', 'train', 1, .33
                o.offset, o.bound, o.min_near, o.color_space = [0, 0, 0], 1, .05, 'srgb'
                o.refine_ppo_bootstrap_steps, o.stage1_uv_atlas_size = 100, 128
                o.fp16 = t.fp16 = False
                m = t.model
                m.glctx = None
                m.vertices = torch.from_numpy(np.pad(uv, ((0, 0), (0, 1))))
                m.vertices_offsets = torch.nn.Parameter(torch.zeros_like(m.vertices))
                m.triangles = torch.from_numpy(faces.copy()); m.uv_faces = m.triangles.clone()
                m.uv_vertices = torch.from_numpy(uv.copy()); m.uv_appearance = UVAppearance(128, 128)
                m.v_cumsum, m.f_cumsum = np.array([0, len(uv)]), np.array([0, len(faces)])
                m.triangles_errors = torch.zeros(len(faces)); m.triangles_errors_cnt = torch.zeros(len(faces))
                with torch.no_grad():
                    m.uv_appearance.base_logits.fill_(value); m.uv_appearance.direction_coefficients.fill_(value / 3)
                t.optimizer = t.optimizer_fn(m); t.lr_scheduler = t.lr_scheduler_fn(t.optimizer)
                loss = sum(p.sum() for group in t.optimizer.param_groups for p in group['params']) * (1 + value)
                loss.backward(); t.optimizer.step(); t.lr_scheduler.step(); t.global_step = 100
                t._dataset_provenance_on_load = dataset_provenance(o, scene)
                t._asset_provenance_on_load = {'stage0_sha256': file_sha256(str(stage0)), 'initial_mesh_sha256': file_sha256(str(mesh))}
                return t
            sources = []
            for i, value in enumerate((.3, .7)):
                trainer = make(value)
                state = dict(_live_state(trainer), stage=1, bootstrap_steps=100,
                    stage0_sha256=file_sha256(str(stage0)), initial_mesh_sha256=file_sha256(str(mesh)),
                    dataset_provenance=dataset_provenance(trainer.opt, scene), precision=precision_info(trainer),
                    uv_initialization={'version': 'synthetic-test'})
                path = root / ('source_' + str(i) + '.pt'); torch.save(state, path); sources.append(path)
            originals = [file_sha256(str(path)) for path in sources]
            fake_dr = types.SimpleNamespace(rasterize=fake_rasterize, interpolate=fake_interpolate)
            reports = []
            with mock.patch.dict(sys.modules, {'nvdiffrast': types.SimpleNamespace(torch=fake_dr), 'nvdiffrast.torch': fake_dr}), \
                 mock.patch('nerf.refinement_uv_repair.unwrap_initial_uv', return_value=(uv, faces, None)):
                for i, path in enumerate(sources):
                    trainer = make(.1)
                    report = run_bootstrap_repair(trainer, data, path, root / ('out_' + str(i)), [0])
                    self.assertEqual(report['status'], 'success')
                    self.assertEqual(report['repair']['version'], 'local_overlap_tiles_rebake_v1')
                    self.assertEqual(report['moved_face_ids'], [5])
                    self.assertEqual(report['after']['overlap']['pair_counts'].get('positive_area_overlap', 0), 0)
                    self.assertTrue(all(value == 0 for value in report['after']['orientation_and_degeneracy'].values()))
                    self.assertEqual(len(report['render_difference']), 1)
                    self.assertEqual(report['optimizer']['non_atlas_states_verified'], 1)
                    reports.append(report)
            self.assertEqual(originals, [file_sha256(str(path)) for path in sources])
            self.assertNotEqual(reports[0]['output_sha256'], reports[1]['output_sha256'])
            repaired = [torch.load(report['output'], map_location='cpu', weights_only=False) for report in reports]
            for i in range(2):
                old = torch.load(sources[i], map_location='cpu', weights_only=False); new = repaired[i]
                for key in ('dataset_provenance', 'precision', 'stage0_sha256', 'initial_mesh_sha256', 'global_step', 'bootstrap_steps', 'uv_initialization'):
                    self.assertEqual(old[key], new[key])
                self.assertEqual(_state_hash(old['stage1_topology']), _state_hash(new['stage1_topology']))
                self.assertEqual(new['standalone_uv_repair']['source_sha256'], originals[i])
                old_ids = old['mesh_optimizer']['param_groups'][0]['params']
                new_ids = new['mesh_optimizer']['param_groups'][0]['params']
                self.assertEqual(_state_hash(old['mesh_optimizer']['state'][old_ids[0]]),
                                 _state_hash(new['mesh_optimizer']['state'][new_ids[0]]))
                self.assertTrue(all(index not in new['mesh_optimizer']['state'] for index in new_ids[1:]))
            self.assertFalse(torch.equal(repaired[0]['uv_state']['appearance']['base_logits'], repaired[1]['uv_state']['appearance']['base_logits']))
            entries = []
            for i, report in enumerate(reports):
                entries.append({'id': 'source_' + str(i), 'dataset': str(scene), 'bootstrap': report['output'],
                    'stage0_checkpoint': str(stage0), 'mesh': str(mesh), 'dataset_sha256': repaired[i]['dataset_provenance']['sha256'],
                    'bootstrap_sha256': report['output_sha256'], 'stage0_sha256': file_sha256(str(stage0)),
                    'mesh_sha256': file_sha256(str(mesh)), 'selection_views': [0], 'reward_views': [0], 'evaluation_views': [0]})
            manifest = root / 'sources.json'
            manifest.write_text(json.dumps({'version': 'uv_ppo_training_sources_v1', 'training': entries}))
            self.assertEqual(len(load_sources(make(.1), manifest)['sources']), 2)
            with self.assertRaises(FileExistsError):
                run_bootstrap_repair(make(.1), data, sources[0], root / 'out_0', [0])
            bad_output = root / 'failed'
            with mock.patch('nerf.refinement_uv_bootstrap_repair.repair_uv_layout',
                            side_effect=UVRepairError('local unsafe', {'reason': 'no safe tile'})):
                with self.assertRaisesRegex(UVRepairError, 'local unsafe'):
                    run_bootstrap_repair(make(.1), data, sources[0], bad_output, [0])
            self.assertFalse((bad_output / 'bootstrap_stage1_repaired.pt').exists())
            failure = json.loads((bad_output / 'diagnostics.json').read_text())
            self.assertEqual(failure['status'], 'failed'); self.assertEqual(failure['repair_failure']['reason'], 'no safe tile')
            unsafe_output = root / 'unsafe'
            with mock.patch('nerf.refinement_uv_bootstrap_repair.repair_uv_layout', return_value={'version': 'unsafe-test'}):
                with self.assertRaisesRegex(ValueError, 'full-layout safety'):
                    run_bootstrap_repair(make(.1), data, sources[0], unsafe_output, [0])
            self.assertFalse((unsafe_output / 'bootstrap_stage1_repaired.pt').exists())
            unsafe = json.loads((unsafe_output / 'diagnostics.json').read_text())
            self.assertGreater(unsafe['after']['overlap']['pair_counts']['positive_area_overlap'], 0)
            import nerf.refinement_uv_repair as repair_module
            actual_repair = repair_module.repair_uv_layout
            def corrupt_geometry_optimizer(trainer, *, local_only):
                record = actual_repair(trainer, local_only=local_only)
                trainer.optimizer.state[trainer.model.vertices_offsets]['step'] += 1
                return record
            corrupt_output = root / 'corrupt_optimizer'
            with mock.patch.dict(sys.modules, {'nvdiffrast': types.SimpleNamespace(torch=fake_dr), 'nvdiffrast.torch': fake_dr}), \
                 mock.patch('nerf.refinement_uv_repair.unwrap_initial_uv', return_value=(uv, faces, None)), \
                 mock.patch('nerf.refinement_uv_bootstrap_repair.repair_uv_layout', side_effect=corrupt_geometry_optimizer):
                with self.assertRaisesRegex(ValueError, 'Non-atlas optimizer state changed'):
                    run_bootstrap_repair(make(.1), data, sources[0], corrupt_output, [0])
            self.assertFalse((corrupt_output / 'bootstrap_stage1_repaired.pt').exists())
            self.assertEqual(json.loads((corrupt_output / 'diagnostics.json').read_text())['status'], 'failed')


if __name__ == '__main__': unittest.main()
