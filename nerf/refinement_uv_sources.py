"""Verified training-source manifest for multi-bootstrap UV PPO (Blender NeRF)."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from nerf.refinement_rl import file_sha256
from nerf.refinement_scaler import validate_scaler_compatibility
from nerf.uv_refinement import UV_STATE_VERSION, _mesh_fingerprint, validate_uv_checkpoint

DATA_VERSION = 'blender_train_val_files_v1'
MANIFEST_VERSION = 'uv_ppo_training_sources_v1'


def dataset_provenance(opt, root):
    if getattr(opt, 'data_format', 'nerf') != 'nerf' or getattr(opt, 'train_split', 'train') != 'train':
        raise ValueError('Multi-bootstrap data provenance requires NeRF Blender train/val format and train split')
    root = Path(root).resolve()
    if not root.is_dir() or (root / 'transforms.json').exists():
        raise ValueError('Multi-bootstrap data provenance requires a Blender split directory')
    files = {}
    split_images = {}
    frame_counts = {}
    for split in ('train', 'val'):
        path = root / ('transforms_' + split + '.json')
        if not path.is_file():
            raise ValueError('Missing scene split: ' + str(path))
        files[path.relative_to(root).as_posix()] = file_sha256(str(path))
        with path.open(encoding='utf-8') as stream:
            data = json.load(stream)
        frames = data.get('frames')
        if not isinstance(frames, list) or not frames:
            raise ValueError('Scene split has no frames: ' + str(path))
        if not all(isinstance(frame, dict) for frame in frames):
            raise ValueError('Scene frames must be objects: ' + str(path))
        selected = [frame for frame in frames if frame.get('time') == 0] if 'time' in frames[0] else frames
        if not selected:
            raise ValueError('Scene split has no usable time-zero frames: ' + str(path))
        frame_counts[split] = len(selected)
        split_images[split] = set()
        for frame in frames:
            name = frame.get('file_path')
            if not isinstance(name, str) or not name:
                raise ValueError('Scene frame is missing its image path')
            image = root / name
            if not Path(name).suffix:
                image = Path(str(image) + '.png')
            image = image.resolve()
            if not image.is_relative_to(root) or not image.is_file():
                raise ValueError('Scene image is missing or outside its dataset root: ' + name)
            relative = image.relative_to(root).as_posix()
            split_images[split].add(relative)
            files[relative] = file_sha256(str(image))
    if split_images['train'] & split_images['val']:
        raise ValueError('Train and validation splits must use distinct image paths')
    settings = {key: copy.deepcopy(getattr(opt, key, None)) for key in
                ('data_format', 'train_split', 'downscale', 'scale', 'offset', 'bound', 'min_near', 'color_space')}
    payload = {'version': DATA_VERSION, 'files': dict(sorted(files.items())), 'settings': settings}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return {'version': DATA_VERSION, 'sha256': digest, 'file_count': len(files), 'settings': settings,
            'frame_counts': frame_counts}


def _views(value, label):
    if not isinstance(value, list) or not value or any(type(x) is not int or x < 0 for x in value) or len(set(value)) != len(value):
        raise ValueError(label + ' must be a nonempty unique list of nonnegative integer view IDs')
    return value


def validate_bootstrap(trainer, state, source):
    if (state.get('stage') != 1 or state.get('bootstrap_steps') != trainer.opt.refine_ppo_bootstrap_steps or
            state.get('stage0_sha256') != source['stage0_sha256'] or state.get('initial_mesh_sha256') != source['mesh_sha256']):
        raise ValueError('Bootstrap Stage 0, initial mesh, stage or warmup does not match source ' + source['id'])
    validate_uv_checkpoint(state, trainer.opt.stage1_uv_atlas_size)
    validate_scaler_compatibility(trainer, state, 'Source ' + source['id'])
    provenance = state.get('dataset_provenance')
    if not isinstance(provenance, dict) or provenance != source['dataset_provenance']:
        raise ValueError('Bootstrap lacks matching embedded dataset provenance for source ' + source['id'])
    topology = state.get('stage1_topology') or {}
    v, f = topology.get('vertices'), topology.get('triangles')
    if (not torch.is_tensor(v) or v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not torch.is_floating_point(v) or not torch.isfinite(v).all() or
            not torch.is_tensor(f) or f.ndim != 2 or f.shape[1] != 3 or f.dtype not in (torch.int32, torch.int64) or
            len(f) == 0 or
            (f.numel() and (int(f.min()) < 0 or int(f.max()) >= len(v)))):
        raise ValueError('Invalid bootstrap topology for source ' + source['id'])
    offset = state['model'].get('vertices_offsets')
    if not torch.is_tensor(offset) or offset.shape != v.shape or not torch.is_floating_point(offset) or not torch.isfinite(offset).all():
        raise ValueError('Bootstrap vertex offsets do not match its topology')
    for key in ('triangles_errors', 'triangles_errors_cnt'):
        value = topology.get(key)
        if not torch.is_tensor(value) or value.shape != (len(f),) or not torch.isfinite(value).all():
            raise ValueError('Bootstrap face state does not match its topology: ' + key)
    parents = topology.get('parent_face_id')
    if parents is not None and (not torch.is_tensor(parents) or parents.shape != (len(f),)):
        raise ValueError('Bootstrap parent face mapping does not match its topology')
    uv = state['uv_state']; coords, indices = uv.get('uv_vertices'), uv.get('uv_faces')
    base, directions = uv['appearance']['base_logits'], uv['appearance']['direction_coefficients']
    if (not torch.is_floating_point(base) or not torch.is_tensor(directions) or
            not torch.is_floating_point(directions) or directions.dtype != base.dtype or directions.shape != (1, 9, *base.shape[-2:]) or
            not torch.isfinite(base).all() or not torch.isfinite(directions).all()):
        raise ValueError('Bootstrap UV atlas is invalid for source ' + source['id'])
    if (uv.get('version') != UV_STATE_VERSION or uv.get('mesh_sha256') != _mesh_fingerprint(v, f) or not torch.is_tensor(coords) or coords.ndim != 2 or coords.shape[1] != 2 or
            not torch.is_floating_point(coords) or
            not torch.isfinite(coords).all() or torch.any((coords < 0) | (coords > 1)) or
            not torch.is_tensor(indices) or indices.shape != f.shape or indices.dtype not in (torch.int32, torch.int64) or
            (indices.numel() and (int(indices.min()) < 0 or int(indices.max()) >= len(coords)))):
        raise ValueError('Bootstrap UV topology/geometry fingerprint mismatch for source ' + source['id'])
    # A seam may duplicate UV vertices for one geometric vertex, but a single
    # UV vertex must not be used as the corner of different geometric vertices.
    pairs = np.unique(np.column_stack((indices.cpu().numpy().ravel(), f.cpu().numpy().ravel())), axis=0)
    if len(np.unique(pairs[:, 0])) != len(pairs):
        raise ValueError('Bootstrap UV corner indices alias different geometry vertices for source ' + source['id'])
    for key, n in (('v_cumsum', len(v)), ('f_cumsum', len(f))):
        values = np.asarray(topology.get(key))
        if values.ndim != 1 or len(values) != 2 or values[0] != 0 or values[-1] != n:
            raise ValueError('Invalid bootstrap topology cascade: ' + key)
    for key in ('mesh_optimizer', 'mesh_scheduler', 'scaler', 'global_step'):
        if key not in state:
            raise ValueError('Bootstrap missing ' + key)


def load_sources(trainer, path):
    if getattr(trainer.opt, 'lambda_stage1_depth', 0.) != 0:
        raise ValueError('Multi-bootstrap sources do not yet support per-scene Stage 1 depth manifests')
    path = Path(path).resolve()
    with path.open(encoding='utf-8') as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or manifest.get('version') != MANIFEST_VERSION or not isinstance(manifest.get('training'), list) or len(manifest['training']) < 2:
        raise ValueError('Source manifest requires version {} and at least two training entries'.format(MANIFEST_VERSION))
    entries, ids, roots, bootstrap_hashes = [], set(), set(), set()
    for item in manifest['training']:
        if not isinstance(item, dict):
            raise ValueError('Each training source must be an object')
        identifier = item.get('id')
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError('Training source IDs must be unique nonempty strings')
        ids.add(identifier)
        source = {'id': identifier}
        for key in ('dataset', 'bootstrap', 'stage0_checkpoint', 'mesh'):
            if not isinstance(item.get(key), str) or not item[key]:
                raise ValueError('Source {} missing {}'.format(identifier, key))
            value = Path(item[key]); value = (path.parent / value).resolve() if not value.is_absolute() else value.resolve()
            if not (value.is_dir() if key == 'dataset' else value.is_file()):
                raise ValueError('Source {} path missing: {}'.format(identifier, value))
            source[key] = str(value)
        roots.add(source['dataset'])
        for key, file_key in (('bootstrap_sha256', 'bootstrap'), ('stage0_sha256', 'stage0_checkpoint'), ('mesh_sha256', 'mesh')):
            value = item.get(key)
            if not isinstance(value, str) or file_sha256(source[file_key]) != value:
                raise ValueError('Source {} {} mismatch'.format(identifier, key))
            source[key] = value
        if source['bootstrap_sha256'] in bootstrap_hashes:
            raise ValueError('Training sources must use distinct bootstrap files')
        bootstrap_hashes.add(source['bootstrap_sha256'])
        source['dataset_provenance'] = dataset_provenance(trainer.opt, source['dataset'])
        if item.get('dataset_sha256') != source['dataset_provenance']['sha256']:
            raise ValueError('Source {} dataset_sha256 mismatch'.format(identifier))
        for key in ('selection_views', 'reward_views', 'evaluation_views'):
            source[key] = _views(item.get(key), identifier + '.' + key)
            split = 'val' if key == 'evaluation_views' else 'train'
            if any(view >= source['dataset_provenance']['frame_counts'][split] for view in source[key]):
                raise ValueError('Source {} has out-of-range {} for the {} split'.format(identifier, key, split))
        state = torch.load(source['bootstrap'], map_location='cpu')
        validate_bootstrap(trainer, state, source)
        entries.append(source)
    heldout = manifest.get('heldout', [])
    if not isinstance(heldout, list):
        raise ValueError('heldout must be a list of scene ID and dataset path objects')
    heldout_ids, heldout_roots = set(), set()
    for item in heldout:
        if not isinstance(item, dict) or not isinstance(item.get('id'), str) or not isinstance(item.get('dataset'), str):
            raise ValueError('heldout requires id and dataset fields')
        root = Path(item['dataset']); root = (path.parent / root).resolve() if not root.is_absolute() else root.resolve()
        if not item['id'] or item['id'] in ids or str(root) in roots or item['id'] in heldout_ids or str(root) in heldout_roots:
            raise ValueError('Held-out scenes must be disjoint from training sources')
        heldout_ids.add(item['id']); heldout_roots.add(str(root))
    return {'manifest': str(path), 'manifest_sha256': file_sha256(str(path)),
            'schedule': 'ordered_round_robin_episode_id_v1', 'sources': entries,
            'heldout_declared': heldout}


def load_scene_datasets(trainer, source):
    from nerf.provider import NeRFDataset
    opt = copy.deepcopy(trainer.opt)
    opt.path = source['dataset']
    train = NeRFDataset(opt, device=trainer.device, type='train')
    val = NeRFDataset(opt, device=trainer.device, type='val')
    if dataset_provenance(trainer.opt, source['dataset']) != source['dataset_provenance']:
        raise ValueError('Scene files changed while loading source ' + source['id'])
    for ids, dataset, label in ((source['selection_views'], train, 'selection'), (source['reward_views'], train, 'reward'),
                                 (source['evaluation_views'], val, 'validation')):
        if dataset.images is None or any(i >= len(dataset.poses) for i in ids):
            raise ValueError('Source {} has invalid {} views'.format(source['id'], label))
    return train, val
