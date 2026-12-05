import copy
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from nerf.refinement_uv_final_test import read_trajectory, restore_final, run_final_test
from nerf.refinement_rl import file_sha256
from nerf.uv_refinement import capture_uv_state
from test_uv_ppo_integration import Model


class Meter:
    def __init__(self, **kwargs):
        self.clear()

    def clear(self):
        self.value = None

    def update(self, prediction, target):
        self.value = float((prediction - target).abs().mean())

    def measure(self):
        return self.value


def make_checkpoint(model):
    return {'vertices': model.vertices.clone(), 'triangles': model.triangles.clone(),
            'v_cumsum': model.v_cumsum.copy(), 'f_cumsum': model.f_cumsum.copy(),
            'model': copy.deepcopy(model.state_dict()), 'uv_state': capture_uv_state(model),
            'global_step': 12, 'config': {'options': {}}, 'ppo_history': []}


def test_restore_and_200_view_metrics_without_training(tmp_path):
    checkpoint = make_checkpoint(Model())
    model = Model()
    trainer = SimpleNamespace(model=model, device=torch.device('cpu'), global_step=0,
                              opt=SimpleNamespace(path=str(tmp_path), color_space='srgb'))
    trainer.eval_step = lambda data: (data['images'], None, torch.zeros_like(data['images']), None)
    dataset = SimpleNamespace(images=True, poses=list(range(200)),
                              collate=lambda ids: {'images': torch.full((2, 2, 3), ids[0] / 200)})
    mocks = SimpleNamespace(PSNRMeter=Meter, SSIMMeter=Meter, LPIPSMeter=Meter)
    with mock.patch.dict(sys.modules, {'nerf.utils': mocks}), \
            mock.patch('nerf.refinement_uv_final_test.test_files_digest', return_value='test-hash'):
        report = run_final_test(trainer, dataset, checkpoint, {}, {'test_split_sha256': 'test-hash'}, str(tmp_path), export=True)
    assert len(report['views']) == 200 and report['global_step'] == 12
    assert report['faces'] == 2 and report['vertices'] == 4
    assert report['mean']['psnr'] == pytest.approx(199 / 400)
    assert (tmp_path / 'uv_trajectory_test.json').is_file()
    assert (tmp_path / 'trajectory_mesh.obj').read_text().count('\nf ') == 2


def test_restore_rejects_inconsistent_atlas():
    checkpoint = make_checkpoint(Model())
    checkpoint['model']['uv_appearance.base_logits'] += 1
    trainer = SimpleNamespace(model=Model(), device=torch.device('cpu'), global_step=0)
    with pytest.raises(ValueError, match='differs'):
        restore_final(trainer, checkpoint)


def test_source_hash_and_completed_trajectory_checks(tmp_path):
    stage0, mesh, bootstrap, trajectory = [tmp_path / x for x in ('stage0', 'mesh', 'bootstrap.pt', 'trajectory.pt')]
    stage0.write_bytes(b'stage0'); mesh.write_bytes(b'mesh')
    torch.save({'stage0_sha256': file_sha256(str(stage0)), 'initial_mesh_sha256': file_sha256(str(mesh)),
                'stage1_topology': {'triangles': torch.zeros((2, 3), dtype=torch.int32)}, 'global_step': 10}, bootstrap)
    checkpoint = {'completed': True, 'global_step': 12, 'triangles': torch.zeros((3, 3), dtype=torch.int32),
                  'config': {'ppo': {}, 'options': {}, 'uv_joint': {'atlas_size': 2048},
                             'checkpoint': str(bootstrap), 'checkpoint_sha256': file_sha256(str(bootstrap)),
                             'mesh_sha256': file_sha256(str(mesh))},
                  'transitions': [{'global_step': 12, 'training_indices': [0, 1], 'faces_before': 2,
                                   'faces_after': 3, 'event': {'added_faces': 1}}]}
    checkpoint['config']['ppo'] = {'baseline_mode': 'critic'}
    torch.save(checkpoint, trajectory)
    with mock.patch('nerf.refinement_uv_final_test.validate_uv_checkpoint'), \
            mock.patch('nerf.refinement_uv_final_test.test_files_digest', return_value='digest'):
        _, _, evidence = read_trajectory(str(trajectory), str(stage0), str(mesh), str(tmp_path))
        assert evidence['initial_faces'] == 2 and evidence['added_faces'] == 1
        stage0.write_bytes(b'changed')
        with pytest.raises(ValueError, match='Stage 0'):
            read_trajectory(str(trajectory), str(stage0), str(mesh), str(tmp_path))
