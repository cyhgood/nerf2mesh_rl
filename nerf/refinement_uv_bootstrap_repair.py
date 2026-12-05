"""Standalone, write-once repair of one provenance-enabled UV bootstrap."""
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch

from nerf.refinement_multiround import _observe_silhouette
from nerf.refinement_rl import file_sha256
from nerf.refinement_scaler import checkpoint_precision
from nerf.refinement_uv_alternation import uv_face_issues
from nerf.refinement_uv_evaluation import _live_state, _state_hash
from nerf.refinement_uv_repair import UVRepairError, _signed_uv_det, layout_issue, repair_uv_layout
from nerf.refinement_uv_sources import dataset_provenance, validate_bootstrap
from nerf.uv_refinement import restore_uv_bootstrap
from scripts.diagnose_uv_overlap import diagnose


_ATLAS_NAMES = frozenset(('uv_appearance.base_logits', 'uv_appearance.direction_coefficients'))


def _optimizer_description(trainer):
    names = {id(parameter): name for name, parameter in trainer.model.named_parameters()}
    groups, states, live_ids = [], {}, set()
    for group in trainer.optimizer.param_groups:
        group_names = []
        for parameter in group['params']:
            name = names.get(id(parameter))
            if name is None or name in states:
                raise ValueError('Optimizer has unnamed or duplicate model parameters')
            group_names.append(name)
            live_ids.add(id(parameter))
            states[name] = _state_hash(trainer.optimizer.state.get(parameter, {}))
        groups.append({'parameters': group_names,
                       'options_sha256': _state_hash({key: value for key, value in group.items() if key != 'params'})})
    if not _ATLAS_NAMES.issubset(states):
        raise ValueError('Optimizer is missing a UV appearance atlas')
    if any(id(parameter) not in live_ids for parameter in trainer.optimizer.state):
        raise ValueError('Optimizer contains state not attached to a live parameter')
    return {'groups': groups, 'states': states}


def _check_optimizer(before, trainer):
    after = _optimizer_description(trainer)
    if before['groups'] != after['groups'] or set(before['states']) != set(after['states']):
        raise ValueError('Optimizer parameter groups changed during UV repair')
    changed = [name for name in before['states'] if name not in _ATLAS_NAMES and before['states'][name] != after['states'][name]]
    if changed:
        raise ValueError('Non-atlas optimizer state changed: ' + ', '.join(changed))
    named = dict(trainer.model.named_parameters())
    if any(trainer.optimizer.state.get(named[name], {}) for name in _ATLAS_NAMES):
        raise ValueError('Rebaked atlas Adam state was not reset')
    return {'method': 'both atlas parameters reset; all other optimizer state and parameter groups preserved',
            'atlas': sorted(_ATLAS_NAMES), 'non_atlas_states_verified': len(before['states']) - len(_ATLAS_NAMES)}


def _capture(trainer, dataset, views):
    images = []
    def consumer(prediction, target):
        images.append((prediction.detach().cpu().float().clone(), target.detach().cpu().float().clone()))
    _observe_silhouette(trainer, dataset, views, rgb_consumer=consumer)
    return images


def _render_difference(before, after, views):
    if len(before) != len(views) or len(after) != len(views):
        raise ValueError('Repair render did not produce every fixed validation view')
    result = []
    for view, (old, target_old), (new, target_new) in zip(views, before, after):
        if old.shape != new.shape or not torch.equal(target_old, target_new):
            raise ValueError('Repair render targets or dimensions changed')
        if not all(torch.isfinite(x).all() for x in (old, new, target_old)):
            raise ValueError('Repair render contains nonfinite values')
        delta = (new - old).abs()
        result.append({'view_id': int(view), 'pixels': int(old.numel() // 3),
                       'rgb_mean_absolute_delta': float(delta.mean()),
                       'rgb_max_absolute_delta': float(delta.max()),
                       'rgb_mse_delta': float((delta.square()).mean())})
    return result


def run_bootstrap_repair(trainer, dataset, checkpoint_path, output_dir, views, *, expected_input_sha256=None):
    """Repair one checkpoint; output dir must be new; failure never emits a bootstrap."""
    source_path = Path(checkpoint_path).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    final = output / 'bootstrap_stage1_repaired.pt'
    temporary = output / '.bootstrap_stage1_repaired.tmp'
    report_path = output / 'diagnostics.json'
    report_temp = output / '.diagnostics.tmp'
    report = {'version': 'standalone_uv_bootstrap_repair_v1', 'status': 'failed',
              'input': str(source_path), 'output_directory': str(output),
              'scope': 'local overlap repair; full-atlas UV safety and exact overlap candidate verification',
              'stage': 'input_validation'}
    try:
        source_hash = file_sha256(str(source_path))
        report['input_sha256'] = source_hash
        if expected_input_sha256 is not None and source_hash != expected_input_sha256:
            raise ValueError('Input bootstrap changed since process initialization')
        checkpoint = torch.load(str(source_path), map_location='cpu')
        for key in ('dataset_provenance', 'precision', 'stage0_sha256', 'initial_mesh_sha256', 'bootstrap_steps', 'global_step'):
            if key not in checkpoint:
                raise ValueError('Bootstrap missing required provenance: ' + key)
        if not views or len(set(views)) != len(views) or any(v < 0 or v >= len(dataset.poses) for v in views) or dataset.images is None:
            raise ValueError('Repair requires unique fixed validation views with ground truth')
        if Path(getattr(dataset, 'root_path', '')).resolve() != Path(trainer.opt.path).resolve():
            raise ValueError('Validation dataset root does not match the requested scene')
        provenance = dataset_provenance(trainer.opt, trainer.opt.path)
        source = {'id': 'repair_input', 'stage0_sha256': file_sha256(trainer.opt.stage0_checkpoint),
                  'mesh_sha256': file_sha256(trainer.opt.mesh), 'dataset_provenance': provenance}
        if getattr(trainer, '_dataset_provenance_on_load', None) != provenance:
            raise ValueError('Scene provenance changed or was not checked during dataset loading')
        if getattr(trainer, '_asset_provenance_on_load', None) != {
                'stage0_sha256': source['stage0_sha256'], 'initial_mesh_sha256': source['mesh_sha256']}:
            raise ValueError('Stage 0 or mesh provenance changed or was not checked during model loading')
        validate_bootstrap(trainer, checkpoint, source)
        report.update(dataset_provenance=provenance, stage0_sha256=source['stage0_sha256'],
                      initial_mesh_sha256=source['mesh_sha256'], global_step=int(checkpoint['global_step']),
                      bootstrap_steps=int(checkpoint['bootstrap_steps']), precision=checkpoint_precision(checkpoint),
                      validation_views=list(map(int, views)))
        restore_uv_bootstrap(trainer, checkpoint, trainer.opt.stage1_uv_atlas_size)
        live_before = _live_state(trainer)
        initial_hashes = {key: _state_hash(value) for key, value in live_before.items()}
        mismatched = [key for key in live_before if initial_hashes[key] != _state_hash(checkpoint[key])]
        if mismatched:
            raise ValueError('Restored bootstrap does not match input: ' + ', '.join(mismatched))
        optimizer_before = _optimizer_description(trainer)
        model_before = {key: _state_hash(value) for key, value in checkpoint['model'].items() if key not in _ATLAS_NAMES}
        geometry = trainer.model.triangles.detach().cpu().numpy().copy()
        original_uv = trainer.model.uv_vertices.detach().cpu().numpy().copy()
        original_corners = trainer.model.uv_faces.detach().cpu().numpy().copy()
        original_det = _signed_uv_det(original_uv, original_corners)
        report['stage'] = 'before_repair'
        report['before'] = {'layout_issue': layout_issue(geometry, original_uv, original_corners),
                            'overlap': diagnose(geometry, original_uv.astype(np.float64), original_corners, 1e-7, 4)}
        before_images = _capture(trainer, dataset, views)
        report['stage'] = 'local_repair'
        repair = repair_uv_layout(trainer, local_only=True)
        report['repair'] = repair
        new_uv = trainer.model.uv_vertices.detach().cpu().numpy().copy()
        new_corners = trainer.model.uv_faces.detach().cpu().numpy().copy()
        current_geometry = trainer.model.triangles.detach().cpu().numpy()
        if not np.array_equal(geometry, current_geometry):
            raise ValueError('Geometry faces changed during UV repair')
        issue = layout_issue(geometry, new_uv, new_corners)
        issues = uv_face_issues(_signed_uv_det(new_uv, new_corners), original_det)
        issue_counts = {key: int(value.sum()) for key, value in issues.items()}
        exact = diagnose(geometry, new_uv.astype(np.float64), new_corners, 1e-7, 4)
        report['after'] = {'layout_issue': issue, 'orientation_and_degeneracy': issue_counts, 'overlap': exact}
        if issue is not None or any(issue_counts.values()) or exact['pair_counts'].get('positive_area_overlap', 0):
            raise ValueError('Repaired atlas failed full-layout safety or exact overlap verification')
        changed_faces = np.flatnonzero(np.any(original_uv[original_corners] != new_uv[new_corners], axis=(1, 2))).tolist()
        report['moved_face_ids'] = changed_faces
        report['uv_corner_index_changed_face_ids'] = np.flatnonzero(np.any(original_corners != new_corners, axis=1)).tolist()
        report['optimizer'] = _check_optimizer(optimizer_before, trainer)
        live_after = _live_state(trainer)
        if any(_state_hash(live_after[key]) != initial_hashes[key] for key in ('stage1_topology', 'mesh_scheduler', 'scaler', 'global_step')):
            raise ValueError('Topology, scheduler, scaler or global step changed during repair')
        if {key: _state_hash(value) for key, value in live_after['model'].items() if key not in _ATLAS_NAMES} != model_before:
            raise ValueError('Non-atlas model state changed during repair')
        after_images = _capture(trainer, dataset, views)
        report['render_difference'] = _render_difference(before_images, after_images, views)
        report['render_difference_definition'] = ('per-view absolute and squared differences of white-background UV RGB, '
                                                  'using the configured color space and identical validation targets')
        if (file_sha256(str(source_path)) != source_hash or file_sha256(trainer.opt.stage0_checkpoint) != source['stage0_sha256'] or
                file_sha256(trainer.opt.mesh) != source['mesh_sha256'] or dataset_provenance(trainer.opt, trainer.opt.path) != provenance):
            raise ValueError('Input provenance changed during repair')
        new_state = dict(checkpoint)
        new_state.update(live_after)
        new_state['standalone_uv_repair'] = {'version': report['version'], 'source_sha256': source_hash,
                                             'method': repair['version'], 'moved_face_ids': changed_faces,
                                             'optimizer': report['optimizer']}
        validate_bootstrap(trainer, new_state, source)
        report['stage'] = 'write_output'
        with temporary.open('xb') as stream:
            torch.save(new_state, stream)
            stream.flush(); os.fsync(stream.fileno())
        output_hash = file_sha256(str(temporary))
        report.update(status='success', stage='complete', output=str(final), output_sha256=output_hash)
        # Prepare diagnostics before publishing the checkpoint. The directory is
        # new, and hard-link publication refuses to replace any existing file.
        with report_temp.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        os.link(temporary, final)
        try:
            os.replace(report_temp, report_path)
        except Exception:
            final.unlink()
            raise
        try:
            temporary.unlink()
        except OSError:
            # Both the checkpoint and success report are already published;
            # retaining a temporary hard link is safer than retracting one.
            pass
        return report
    except Exception as error:
        if final.exists(): final.unlink()
        if temporary.exists(): temporary.unlink()
        if report_temp.exists(): report_temp.unlink()
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        if isinstance(error, UVRepairError): report['repair_failure'] = error.diagnostics
        if not report_path.exists():
            with report_path.open('x', encoding='utf-8') as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
        raise
