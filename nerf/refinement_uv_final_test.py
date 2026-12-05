"""Read-only recovery and test-split evaluation of completed UV PPO trajectories."""
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from nerf.refinement_rl import file_sha256
from nerf.refinement_uv_evaluation import _state_hash
from nerf.stage1_topology_checkpoint import restore_topology
from nerf.uv_refinement import capture_uv_state, restore_uv_state, validate_uv_checkpoint


def test_files_digest(root):
    root = Path(root).resolve()
    transform = root / 'transforms_test.json'
    data = json.loads(transform.read_text(encoding='utf-8'))
    frames = data.get('frames')
    if not isinstance(frames, list) or not frames:
        raise ValueError('Test split has no frames')
    if 'time' in frames[0]:
        frames = [f for f in frames if f.get('time') == 0]
    if len(frames) != 200:
        raise ValueError('Expected exactly 200 Lego test views')
    files = {'transforms_test.json': file_sha256(str(transform))}
    for frame in frames:
        name = frame['file_path']
        path = root / name
        if not path.suffix:
            path = Path(str(path) + '.png')
        path = path.resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Missing or external test image: ' + str(path))
        files[path.relative_to(root).as_posix()] = file_sha256(str(path))
    if len(files) != 201:
        raise ValueError('Test split must contain 200 distinct images')
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read_trajectory(path, stage0, mesh, dataset, bootstrap_override=None):
    checkpoint = torch.load(path, map_location='cpu')
    config = checkpoint.get('config', {})
    options = config.get('options', {})
    if not checkpoint.get('completed') or not isinstance(options, dict) or not config.get('ppo'):
        raise ValueError('Expected a completed PPO trajectory with saved options')
    if config.get('uv_joint', {}).get('atlas_size') != 2048:
        raise ValueError('Expected a 2048 UV trajectory')
    bootstrap_path = bootstrap_override or config.get('checkpoint')
    if not bootstrap_path or not os.path.isfile(bootstrap_path) or file_sha256(bootstrap_path) != config.get('checkpoint_sha256'):
        raise ValueError('Original bootstrap missing or hash mismatch')
    bootstrap = torch.load(bootstrap_path, map_location='cpu')
    if (file_sha256(mesh) != config.get('mesh_sha256') or file_sha256(mesh) != bootstrap.get('initial_mesh_sha256') or
            file_sha256(stage0) != bootstrap.get('stage0_sha256')):
        raise ValueError('Stage 0 or initial mesh hash differs from source bootstrap')
    validate_uv_checkpoint(checkpoint, 2048)
    history = checkpoint.get('history', []) + checkpoint.get('transitions', [])
    if not history or int(history[-1]['global_step']) != int(checkpoint.get('global_step', -1)):
        raise ValueError('Final step does not match recorded PPO rounds')
    initial_faces = len(bootstrap['stage1_topology']['triangles'])
    faces, step, added = initial_faces, int(bootstrap['global_step']), 0
    for item in history:
        delta = int(item['event']['added_faces'])
        samples = item.get('training_indices')
        if (delta < 0 or item['faces_before'] != faces or item['faces_after'] != faces + delta or
                not isinstance(samples, (list, tuple, np.ndarray)) or
                int(item['global_step']) != step + len(samples)):
            raise ValueError('PPO round face counts or training steps are inconsistent')
        faces, step, added = faces + delta, int(item['global_step']), added + delta
    if len(checkpoint['triangles']) != initial_faces + added:
        raise ValueError('Recorded face additions do not match final topology')
    budget = checkpoint.get('total_face_budget_state')
    if budget is not None and (budget['initial_faces'] != initial_faces or budget['added_faces'] != added or
                               budget['remaining'] != budget['total_budget'] - added or budget['remaining'] < 0):
        raise ValueError('Total face budget state disagrees with trajectory')
    expected_test = test_files_digest(dataset)
    return checkpoint, bootstrap, {'trajectory_path': os.path.abspath(path), 'trajectory_sha256': file_sha256(path), 'bootstrap_path': os.path.abspath(bootstrap_path),
        'bootstrap_sha256': file_sha256(bootstrap_path), 'stage0_sha256': file_sha256(stage0),
        'stage0_path': os.path.abspath(stage0), 'initial_mesh_path': os.path.abspath(mesh),
        'initial_mesh_sha256': file_sha256(mesh), 'test_split_sha256': expected_test,
        'initial_faces': initial_faces, 'added_faces': added}


def prepare_options(opt, checkpoint, stage0, mesh, dataset, output):
    from nerf.refinement_fft_evaluation import COPIED_OPTIONS
    options = checkpoint['config']['options']
    for key in COPIED_OPTIONS:
        if key in options:
            setattr(opt, key, copy.deepcopy(options[key]))
    for key in ('data_format', 'min_near', 'train_split'):
        if key in options:
            setattr(opt, key, copy.deepcopy(options[key]))
    if getattr(opt, 'data_format', 'nerf') != 'nerf':
        raise ValueError('Only the Blender NeRF test split is supported')
    opt.path, opt.workspace, opt.stage0_checkpoint, opt.mesh = dataset, output, stage0, mesh
    opt.stage, opt.stage1_uv_joint, opt.stage1_uv_atlas_size = 1, True, 2048
    opt.ckpt, opt.test, opt.gui, opt.refine = 'scratch', False, False, False
    opt.camera_traj = ''
    return opt


def _hashes(model):
    return {'vertices': _state_hash(model.vertices), 'offsets': _state_hash(model.vertices_offsets),
            'faces': _state_hash(model.triangles), 'uv': _state_hash(capture_uv_state(model))}


def restore_final(trainer, checkpoint):
    model = trainer.model
    state = checkpoint['model']
    topology = {'vertices': checkpoint['vertices'], 'triangles': checkpoint['triangles'],
                'v_cumsum': checkpoint['v_cumsum'], 'f_cumsum': checkpoint['f_cumsum'],
                'triangles_errors': torch.zeros(len(checkpoint['triangles'])),
                'triangles_errors_cnt': torch.zeros(len(checkpoint['triangles'])), 'parent_face_id': None}
    expected = {'vertices': _state_hash(topology['vertices']), 'offsets': _state_hash(state['vertices_offsets']),
                'faces': _state_hash(topology['triangles']), 'uv': _state_hash(checkpoint['uv_state'])}
    restore_topology(model, topology, state['vertices_offsets'], trainer.device)
    restore_uv_state(model, checkpoint['uv_state'])
    model.load_state_dict(state, strict=True)
    model.uv_joint_enabled = True
    trainer.global_step = int(checkpoint['global_step'])
    model.eval()
    actual = _hashes(model)
    if actual != expected:
        raise ValueError('Restored geometry or UV atlas differs from checkpoint')
    return expected


def run_final_test(trainer, dataset, checkpoint, bootstrap, evidence, output, *, export=False):
    from nerf.utils import PSNRMeter, SSIMMeter, LPIPSMeter
    hashes = restore_final(trainer, checkpoint)
    if dataset.images is None or len(dataset.poses) != 200:
        raise ValueError('Test loader requires exactly 200 images with ground truth')
    provenance = bootstrap.get('dataset_provenance')
    if provenance is not None:
        from nerf.refinement_uv_sources import dataset_provenance
        if dataset_provenance(trainer.opt, trainer.opt.path) != provenance:
            raise ValueError('Dataset train/val provenance does not match bootstrap')
    meters = [PSNRMeter(), SSIMMeter(device=trainer.device), LPIPSMeter(device=trainer.device)]
    rows = []
    with torch.no_grad():
        for index in range(200):
            data = dataset.collate([index])
            data['images'] = data['images'].clone()
            prediction, _, target, _ = trainer.eval_step(data)
            values = []
            for meter in meters:
                meter.clear()
                meter.update(prediction, target)
                values.append(float(meter.measure()))
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite per-view metric at test view {}'.format(index))
            rows.append(dict(view=index, psnr=values[0], ssim=values[1], lpips_vgg=values[2]))
    if _hashes(trainer.model) != hashes or test_files_digest(trainer.opt.path) != evidence['test_split_sha256']:
        raise RuntimeError('Model or test dataset changed during evaluation')
    for path_key, hash_key in (('trajectory_path', 'trajectory_sha256'), ('bootstrap_path', 'bootstrap_sha256'),
                               ('stage0_path', 'stage0_sha256'), ('initial_mesh_path', 'initial_mesh_sha256')):
        if path_key in evidence and file_sha256(evidence[path_key]) != evidence[hash_key]:
            raise RuntimeError('Source file changed during evaluation: ' + path_key)
    duration = checkpoint.get('short_elapsed_seconds') if checkpoint['config'].get('short_comparison') else None
    if not isinstance(duration, (int, float)) or not np.isfinite(duration) or duration < 0:
        duration = None
    report = {'source': evidence, 'dataset': os.path.abspath(trainer.opt.path),
              'dataset_train_val_provenance': 'verified' if provenance is not None else 'unavailable',
              'test_split_provenance': 'content hash recorded; no expected test hash in bootstrap',
              'geometry_and_atlas_sha256': hashes, 'global_step': trainer.global_step,
              'faces': len(trainer.model.triangles), 'vertices': len(trainer.model.vertices),
              'training_seconds': duration, 'training_seconds_reason': ('recorded short PPO elapsed time' if duration is not None else 'no reliable complete trajectory timing'),
              'training_config': checkpoint['config'], 'ppo_update_batches': len(checkpoint.get('ppo_history', [])),
              'ppo_batch_summaries': [{'valid_actor_samples': item.get('batch', {}).get('valid_actor_samples'),
                                       'actor_update_skipped': item.get('batch', {}).get('actor_update_skipped'),
                                       'epochs': len(item.get('epochs', []))} for item in checkpoint.get('ppo_history', [])],
              'metric_definition': 'per-view mean PSNR, torchmetrics SSIM, VGG LPIPS; white background and saved color space',
              'color_space': trainer.opt.color_space, 'views': rows,
              'mean': {key: float(np.mean([row[key] for row in rows])) for key in ('psnr', 'ssim', 'lpips_vgg')}}
    path = Path(output) / 'uv_trajectory_test.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item() if isinstance(v, np.generic) else str(v))
    if export:
        model = trainer.model
        vertices = (model.vertices + model.vertices_offsets.detach()).cpu().numpy()
        faces = model.triangles.cpu().numpy()
        uv, uv_faces = model.uv_vertices.cpu().numpy(), model.uv_faces.cpu().numpy()
        with (Path(output) / 'trajectory_mesh.obj').open('x', encoding='utf-8') as stream:
            for x, y, z in vertices:
                stream.write(f'v {x:.9g} {y:.9g} {z:.9g}\n')
            for u, v in uv:
                stream.write(f'vt {u:.9g} {v:.9g}\n')
            for face, indices in zip(faces, uv_faces):
                stream.write('f ' + ' '.join(f'{int(v) + 1}/{int(t) + 1}' for v, t in zip(face, indices)) + '\n')
    return report
