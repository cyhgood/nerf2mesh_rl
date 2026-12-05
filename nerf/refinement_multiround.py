"""Consecutive local mesh refinement with face-lineage policy returns."""

import copy
import json
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from scipy.ndimage import distance_transform_edt

from nerf.refinement_experiment import _fixed_region_means, _observe, _select_views, _train_branch, _warmup_vertex_ema
from nerf.refinement_rl import file_sha256
from nerf.refinement_candidates import (CandidatePolicy, FEATURE_VERSION, candidate_features,
                                        remap_vertex_ema, visibility_counts, candidates_in_face_id_order,
                                        SequentialFaceDecisions, CategoricalFaceDecisions)
from nerf.refinement_attribution import edge_outcomes
from nerf.refinement_gnn import SparseFacePolicy, TextureFacePolicy, RankedTextureFacePolicy, RANK_POLICY_VERSION, TEXTURE_POLICY_VERSION, policy_graph_state
from nerf.refinement_texture import fixed_gradient_regions, texture_face_sums, TEXTURE_FEATURE_VERSION, TEXTURE_DEFINITION


POLICY_OBJECTIVE = 'candidate_sequential_budget_stop_v5'
CATEGORICAL_OBJECTIVE = 'candidate_categorical_budget_v1'
REWARD_VERSION = 'partial_observation_components_v2'
REWARD_REASON_CODES = {'valid': 0, 'no_pixels': 1, 'nonfinite_before': 2,
                       'nonfinite_after': 3, 'invalid_cost': 4, 'invalid_pixel_count': 5}


def edge_costs(event, face_count):
    costs = np.zeros(face_count, dtype=np.int64)
    for edge in event['edge_events']:
        costs[edge['requester_face']] += edge['added_faces']
    if costs.sum() != event['added_faces']:
        raise ValueError('Edge charges do not match added face count')
    return costs


def local_rewards(rgb_before, rgb_after, sil_before, sil_after, counts, costs, weights,
                  grad_counts=None, grad_before=None, grad_after=None, sil_counts=None, return_details=False):
    """Sum each independently observed improvement; never impute a missing component."""
    counts = np.asarray(counts)
    n = len(counts)
    costs = np.asarray(costs, dtype=np.float64)
    sil_counts = counts if sil_counts is None else np.asarray(sil_counts)
    if grad_counts is None:
        grad_counts = np.zeros(n, dtype=np.int64)
        grad_before = grad_after = np.full(n, np.nan)
    def component(before, after, pixels, weight):
        before, after, pixels = np.asarray(before), np.asarray(after), np.asarray(pixels)
        reason = np.zeros(n, dtype=np.uint8)
        reason[pixels <= 0] = 1
        reason[~np.isfinite(pixels)] = 5
        reason[(reason == 0) & ~np.isfinite(before)] = 2
        reason[(reason == 0) & ~np.isfinite(after)] = 3
        valid = reason == 0
        raw = np.full(n, np.nan)
        raw[valid] = before[valid] - after[valid]
        return {'valid': valid, 'reason': reason, 'raw': raw, 'weighted': raw * weight}
    grad_weight = weights[3] if len(weights) > 3 else 0.
    details = {'rgb': component(rgb_before, rgb_after, counts, weights[1]),
               'silhouette': component(sil_before, sil_after, sil_counts, weights[0]),
               'gradient': component(grad_before, grad_after, grad_counts, grad_weight)}
    cost_valid = np.isfinite(costs) & (costs >= 0)
    details['face_cost'] = {'valid': cost_valid, 'reason': np.where(cost_valid, 0, 4).astype(np.uint8),
                            'raw': np.where(cost_valid, costs, np.nan),
                            'weighted': np.where(cost_valid, -weights[2] * costs, np.nan)}
    valid = cost_valid & (details['rgb']['valid'] | details['silhouette']['valid'] | details['gradient']['valid'])
    total = np.zeros(n, dtype=np.float64)
    for value in details.values():
        total += np.where(value['valid'], value['weighted'], 0.)
    reward = np.where(valid, total, np.nan)
    return (reward, details) if return_details else reward


def lineage_returns(transitions, gamma, return_missing=False):
    """Renormalize over valid positive-area children; retain reward if none exist."""
    result = [None] * len(transitions)
    child_stats = [None] * len(transitions)
    for t in range(len(transitions) - 1, -1, -1):
        reward = np.asarray(transitions[t]['reward'], dtype=np.float64)
        current = reward.copy()
        if t + 1 < len(transitions):
            parents = np.asarray(transitions[t]['parent_face_id'], dtype=np.int64)
            areas = np.asarray(transitions[t]['child_areas'], dtype=np.float64)
            child_returns = result[t + 1]
            if len(parents) != len(child_returns) or len(areas) != len(parents):
                raise ValueError('Lineage does not match the next round mesh')
            valid_child = np.isfinite(child_returns) & np.isfinite(areas) & (areas > 0)
            missing = np.bincount(parents[~valid_child], minlength=len(reward))
            valid_counts = np.bincount(parents[valid_child], minlength=len(reward))
            child_stats[t] = {'missing_child_counts': missing, 'valid_child_counts': valid_counts}
            total = np.bincount(parents[valid_child], weights=areas[valid_child], minlength=len(reward))
            weighted = np.bincount(parents[valid_child], weights=areas[valid_child] * child_returns[valid_child], minlength=len(reward))
            valid = np.isfinite(reward) & (total > 0)
            current[valid] = reward[valid] + gamma * weighted[valid] / total[valid]
        result[t] = current
    return (result, child_stats) if return_missing else result


def face_policy_losses(policy, transitions, returns, baseline='none', scale='none', clip=0.0,
                       return_stats=False):
    """Weight sampled request/hold log-probabilities by per-face lineage return."""
    losses = []
    stats = []
    for transition, face_returns in zip(transitions, returns):
        visible = transition['visible']
        if not len(visible):
            losses.append(None)
            stats.append({'raw': _distribution([]), 'processed': _distribution([]), 'baseline': None, 'scale': None})
            continue
        values = face_returns[visible].copy()
        event = transition.get('event', {})
        passive = set(map(int, event.get('passive_faces', [])))
        locations = {int(face): i for i, face in enumerate(visible)}
        for edge in event.get('edge_events', []):
            owner = int(edge['requester_face'])
            if owner not in locations or not np.isfinite(values[locations[owner]]):
                continue
            for face in edge['affected_faces']:
                face = int(face)
                if face in passive and np.isfinite(face_returns[face]):
                    values[locations[owner]] += face_returns[face]
        decided = np.asarray(transition.get('decision_mask', np.ones(len(visible), dtype=bool)), dtype=bool)
        valid = np.isfinite(values) & decided & ~np.isin(visible, list(passive))
        if not valid.any():
            losses.append(None)
            stats.append({'raw': _distribution([]), 'processed': _distribution([]), 'baseline': None, 'scale': None})
            continue
        logits = (policy.logits(transition['policy_graph'], visible, transition['features'][:, 6])
                  if isinstance(policy, SparseFacePolicy) else policy(torch.from_numpy(transition['features'])))
        sampled = torch.from_numpy(transition['actions'].astype(np.float32))
        log_probabilities = -torch.nn.functional.binary_cross_entropy_with_logits(logits, sampled, reduction='none')
        mask = torch.from_numpy(valid)
        raw = values[valid]
        baseline_value = float(raw.mean()) if baseline == 'mean' else 0.0
        advantages = raw - baseline_value
        scale_value = float(advantages.std()) if scale == 'std' else 1.0
        if scale_value < 1e-8:
            scale_value = 1.0
        advantages = advantages / scale_value
        if clip > 0:
            advantages = np.clip(advantages, -clip, clip)
        stats.append({'raw': _distribution(raw), 'processed': _distribution(advantages),
                      'baseline': baseline_value, 'scale': scale_value})
        weighted_returns = torch.as_tensor(advantages, dtype=logits.dtype)
        losses.append(-(log_probabilities[mask] * weighted_returns).sum())
    return (losses, stats) if return_stats else losses


def _stop_termination_reason(event, budget):
    if event['stopped']:
        return 'policy_stop'
    return 'budget_exhausted' if event['added_faces'] >= budget else 'candidates_exhausted'


def _validate_total_face_history(initial, total, round_limit, rows):
    faces, added = initial, 0
    for row in rows:
        effective = min(round_limit, total - added)
        count = int(row['event']['added_faces'])
        if (row.get('faces_before') != faces or row.get('faces_after') != faces + count or
                row.get('effective_face_budget') != effective or count < 0 or count > effective):
            raise ValueError('Resumed total face budget history is inconsistent')
        faces += count
        added += count
        expected = {'initial_faces': initial, 'total_budget': total, 'added_faces': added, 'remaining': total - added}
        if row.get('total_face_budget_state') != expected:
            raise ValueError('Resumed total face budget history state is inconsistent')
    return faces, added


def categorical_policy_losses(policy, transitions, returns, baseline='none', scale='none', clip=0.0):
    """Replay without-replacement categorical decisions using their exact denominators."""
    losses, stats = [], []
    for transition, face_returns in zip(transitions, returns):
        visible = np.asarray(transition['visible'], dtype=np.int64)
        if not len(visible):
            losses.append(None); stats.append({'raw': _distribution([]), 'processed': _distribution([]), 'baseline': None, 'scale': None})
            continue
        graph = transition['policy_graph']
        mapping = np.asarray(graph['face_to_node'])[visible]
        if np.any(mapping < 0) or not np.array_equal(np.asarray(graph['node_to_face'])[mapping], visible):
            raise ValueError('Categorical replay graph/face mapping mismatch')
        embeddings = policy.encode(graph)[torch.as_tensor(mapping, dtype=torch.long)]
        positions = {int(face): i for i, face in enumerate(visible)}
        alive = np.ones(len(visible), dtype=bool)
        passive = set(map(int, transition['event']['passive_faces']))
        edges = {int(e['requester_face']): e for e in transition['event']['edge_events']}
        logps, credits = [], []
        steps = list(map(int, transition['decision_order']))
        stop = transition.get('stop_event')
        if stop is not None:
            steps.append(None)
        for face in steps:
            if face is None:
                budget = stop['remaining'] / transition['round_budget']
            else:
                idx = positions[face]
                if not alive[idx]:
                    raise ValueError('Repeated categorical action in trajectory')
                budget = transition['remaining_budget'][idx] / transition['round_budget']
            active = np.flatnonzero(alive)
            if face is None:
                if not transition.get('allow_stop', False):
                    raise ValueError('Recorded stop without stop action')
                chosen = len(active)
                remaining_faces = visible[active]
                remaining_faces = remaining_faces[~np.isin(remaining_faces, list(passive))]
                observed = face_returns[remaining_faces]
                observed = observed[np.isfinite(observed)]
                credit = float(observed.mean()) if len(observed) else np.nan
            else:
                chosen = int(np.flatnonzero(active == idx)[0])
                own = face_returns[face]
                if np.isfinite(own):
                    # Rejected and already-passive requests have no direct split credit.
                    credit = float(own) if face in edges else 0.
                    if face in edges:
                        for neighbor in edges[face]['affected_faces']:
                            if int(neighbor) in passive and np.isfinite(face_returns[int(neighbor)]):
                                credit += float(face_returns[int(neighbor)])
                else:
                    credit = np.nan
                alive[idx] = False
            if np.isfinite(credit):
                # Recompute the action head during backward instead of retaining
                # all candidate activations for every decision on a large mesh.
                def step_log_probability(hidden, active_tensor, budget_tensor,
                                         choice=chosen, include_stop=transition.get('allow_stop', False)):
                    fraction = budget_tensor.reshape(())
                    scores = policy.score(hidden[active_tensor], fraction.expand(len(active_tensor)))
                    if include_stop:
                        scores = torch.cat((scores, policy.stop_score(fraction).reshape(1)))
                    return torch.log_softmax(scores, dim=0)[choice]
                logps.append(checkpoint(step_log_probability, embeddings, torch.as_tensor(active, dtype=torch.long),
                                        torch.tensor(budget, dtype=torch.float32)))
                credits.append(credit)
        if not credits:
            losses.append(None); stats.append({'raw': _distribution([]), 'processed': _distribution([]), 'baseline': None, 'scale': None})
            continue
        raw = np.asarray(credits, dtype=np.float64)
        baseline_value = float(raw.mean()) if baseline == 'mean' else 0.
        advantages = raw - baseline_value
        scale_value = float(advantages.std()) if scale == 'std' else 1.
        if scale_value < 1e-8:
            scale_value = 1.
        advantages /= scale_value
        if clip > 0:
            advantages = np.clip(advantages, -clip, clip)
        losses.append(-(torch.stack(logps) * torch.as_tensor(advantages, dtype=torch.float32)).sum())
        stats.append({'raw': _distribution(raw), 'processed': _distribution(advantages),
                      'baseline': baseline_value, 'scale': scale_value})
    return losses, stats


def _distribution(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {'count': 0, 'sum': None, 'mean': None, 'min': None, 'p25': None,
                'median': None, 'p75': None, 'max': None}
    quantiles = np.quantile(values, [0, .25, .5, .75, 1])
    return {'count': len(values), 'sum': float(values.sum()), 'mean': float(values.mean()),
            **dict(zip(('min', 'p25', 'median', 'p75', 'max'), map(float, quantiles)))}


def reward_distributions(transition, weights, returns=None, face_ids=None):
    if transition.get('reward_source') == 'paired':
        valid = np.isfinite(transition['reward'])
        if face_ids is not None:
            selected = np.zeros(len(valid), dtype=bool)
            selected[np.asarray(sorted(face_ids), dtype=np.int64)] = True
            valid &= selected
        components = transition['reward_components']
        def values(name):
            if name not in components:
                return _distribution([])
            component = components[name]
            return _distribution(np.where(valid & component['valid'], component['weighted'], np.nan))
        return {'source': 'paired_fixed_old_pixel_region', 'silhouette': _distribution([]),
                'rgb': values('rgb'), 'detail': values('detail'), 'gradient': _distribution([]),
                'face_cost': values('face_cost'), 'local_reward': _distribution(np.where(valid, transition['reward'], np.nan)),
                'lineage_return': _distribution([] if returns is None else np.where(valid, returns, np.nan))}
    valid = ((transition['reward_pixels'] > 0) & np.isfinite(transition['reward']) &
             np.isfinite(transition['sil_before']) & np.isfinite(transition['sil_after']) &
             np.isfinite(transition['rgb_before']) & np.isfinite(transition['rgb_after']))
    if face_ids is not None:
        selected = np.zeros(len(valid), dtype=bool)
        selected[np.asarray(sorted(face_ids), dtype=np.int64)] = True
        valid &= selected
    silhouette = np.where(valid, weights[0] * (transition['sil_before'] - transition['sil_after']), np.nan)
    rgb = np.where(valid, weights[1] * (transition['rgb_before'] - transition['rgb_after']), np.nan)
    cost = np.where(valid, -weights[2] * transition['costs'], np.nan)
    gradient = np.full(len(valid), np.nan)
    if 'grad_counts' in transition:
        gv = valid & (transition['grad_counts'] > 0) & np.isfinite(transition['grad_before']) & np.isfinite(transition['grad_after'])
        gradient[gv] = (weights[3] if len(weights) > 3 else 0.) * (transition['grad_before'][gv] - transition['grad_after'][gv])
    return {'silhouette': _distribution(silhouette), 'rgb': _distribution(rgb),
            'gradient': _distribution(gradient), 'face_cost': _distribution(cost),
            'local_reward': _distribution(np.where(valid, transition['reward'], np.nan)),
            'lineage_return': _distribution([] if returns is None else np.where(valid, returns, np.nan))}


def component_distributions(transition, face_ids):
    """Per-group independent counts and magnitudes, plus per-face missing reasons."""
    details = transition.get('reward_components')
    if details is None:
        return None
    ids = np.asarray(sorted(face_ids), dtype=np.int64)
    components = {}
    for name, value in details.items():
        reasons = value['reason'][ids]
        components[name] = {'valid_count': int(np.count_nonzero(reasons == 0)),
                            'missing_reasons': {label: int(np.count_nonzero(reasons == code))
                                                for label, code in REWARD_REASON_CODES.items() if code},
                            'raw_improvement' if name != 'face_cost' else 'raw_added_faces': _distribution(value['raw'][ids]),
                            'weighted_contribution': _distribution(value['weighted'][ids])}
    components['total_reward'] = _distribution(transition['reward'][ids])
    components['valid_reward_count'] = int(np.isfinite(transition['reward'][ids]).sum())
    return components


def split_face_reward_records(transition):
    details = transition.get('reward_components')
    if details is None:
        return []
    event = transition['event']
    requesters = {int(edge['requester_face']) for edge in event['edge_events']}
    passive = set(map(int, event['passive_faces']))
    records = []
    for face in sorted(requesters | passive):
        components = {}
        for name, data in details.items():
            raw, weighted = data['raw'][face], data['weighted'][face]
            components[name] = {'valid': bool(data['valid'][face]), 'reason_code': int(data['reason'][face]),
                                'raw': float(raw) if np.isfinite(raw) else None,
                                'weighted': float(weighted) if np.isfinite(weighted) else None}
        reward = transition['reward'][face]
        records.append({'face_id': face, 'executed_requester': face in requesters,
                        'passive_neighbor': face in passive, 'components': components,
                        'total_reward': float(reward) if np.isfinite(reward) else None})
    return records


def grouped_rewards(transition, weights, returns=None):
    event = transition['event']
    executed = {int(edge['requester_face']) for edge in event['edge_events']}
    passive = set(map(int, event['passive_faces']))
    unexecuted = {int(face) for face, status in event['request_status'].items()
                  if status in ('conflict', 'budget', 'already_split')}
    not_considered = {int(face) for face, status in event['request_status'].items()
                      if status == 'budget_not_considered'}
    stopped = {int(face) for face, status in event['request_status'].items() if status == 'stopped'}
    result = {}
    for name, faces in [('executed', executed), ('passive', passive),
                        ('unexecuted', unexecuted), ('not_considered', not_considered), ('stopped', stopped)]:
        result[name] = {'faces': len(faces), 'same_valid_set': reward_distributions(transition, weights, returns, faces),
                        'independent_components': component_distributions(transition, faces)}
    return result


def action_counts(transition):
    event = transition['event']
    statuses = list(event['request_status'].values())
    considered = event['considered_count']
    decided = np.asarray(transition.get('decision_mask', np.ones(len(transition['visible']), dtype=bool)))
    return {'requested_count': int(np.count_nonzero(transition['actions'] & decided)),
            'hold_count': int(np.count_nonzero(~transition['actions'] & decided)),
            'considered_count': considered,
            'executed_request_count': statuses.count('executed'),
            'executed_edge_count': len(event['executed_edges']),
            'conflict_count': statuses.count('conflict'),
            'budget_rejected_count': statuses.count('budget'),
            'budget_not_considered_count': statuses.count('budget_not_considered'),
            'stopped_count': statuses.count('stopped'),
            'already_split_count': statuses.count('already_split')}


def _observe_silhouette(trainer, dataset, views, training_dataset=False, texture=False, texture_target_mask=False, fft_cutoff=None, fft_detail=False, detail_window='same_face', rgb_consumer=None):
    if fft_cutoff is not None and (not training_dataset or texture):
        raise ValueError('FFT policy observations require training data and cannot include Sobel observations')
    if fft_detail and (fft_cutoff is None or not getattr(trainer.model, 'uv_joint_enabled', False)):
        raise ValueError('Detail observations require training-view FFT and joint UV rendering')
    neighbors = None
    if fft_detail and detail_window != 'same_face':
        from nerf.refinement_fft import detail_face_neighbors
        neighbors = detail_face_neighbors(trainer.model.triangles)
    observations = []
    trainer.model.eval()
    with torch.no_grad():
        for view in views:
            data = dataset.collate([view])
            images = data['images']
            if training_dataset:
                images = images.reshape(data['H'], data['W'], -1)
                data['images'] = images
            if images.shape[-1] != 4:
                raise ValueError('Multi-round silhouette rewards require ground-truth alpha images')
            target_alpha = images[..., 3].detach().cpu().numpy().reshape(-1).copy()
            # Invalidate both values before every view; a failed/incomplete render must
            # never silently reuse the previous camera's raster or opacity.
            trainer.model.refinement_alpha = None
            trainer.model.triangles_errors_id = None
            previous_capture = getattr(trainer.model, '_capture_refinement_observation', False)
            trainer.model._capture_refinement_observation = True
            try:
                prediction, _, target, _ = trainer.eval_step(data)
            finally:
                trainer.model._capture_refinement_observation = previous_capture
            h, w = data['H'], data['W']
            opacity = trainer.model.refinement_alpha
            face_ids = trainer.model.triangles_errors_id
            if opacity is None or face_ids is None:
                raise RuntimeError('Stage 1 observation render did not produce current-view alpha and triangle IDs')
            if (tuple(prediction.shape) != (h, w, 3) or tuple(target.shape) != (h, w, 3) or
                    opacity.numel() != h * w or face_ids.numel() != h * w or target_alpha.size != h * w):
                raise ValueError('Stage 1 observation dimensions do not match view {}: RGB {}, target {}, alpha {}, face IDs {}, expected {}x{}'.format(
                    view, tuple(prediction.shape), tuple(target.shape), tuple(opacity.shape), tuple(face_ids.shape), h, w))
            if rgb_consumer is not None:
                rgb_consumer(prediction, target)
            rgb = trainer.criterion(prediction, target).mean(-1).cpu().numpy().reshape(-1).copy()
            alpha = opacity.detach().cpu().numpy().reshape(-1).copy()
            faces = face_ids.detach().long().cpu().numpy().reshape(-1).copy()
            observation = (faces, rgb, np.abs(alpha - target_alpha), target_alpha, (data['H'], data['W']))
            if texture:
                from nerf.refinement_texture import sobel_observation
                observation += sobel_observation(prediction, target, images[..., 3], faces)
                if texture_target_mask:
                    from nerf.refinement_texture import target_sobel_mask
                    observation += (target_sobel_mask(target, images[..., 3]),)
            if fft_cutoff is not None:
                from nerf.refinement_fft import target_fft
                strength, valid = target_fft(target, images[..., 3], fft_cutoff)
                observation += (strength.reshape(-1), valid.reshape(-1))
                if fft_detail:
                    from nerf.refinement_fft import detail_observation
                    observation += detail_observation(prediction, target, images[..., 3],
                                                      opacity.reshape(h, w), face_ids.reshape(h, w),
                                                      neighbors=neighbors, return_stats=True, window=detail_window)
            observations.append(observation)
    return observations


def _silhouette_owners(faces, target_alpha, shape, radius):
    """Attach nearby uncovered target pixels to the closest pre-update covered pixel."""
    owners = faces.reshape(shape).copy()
    covered = owners >= 0
    if not covered.any():
        return owners.reshape(-1)
    distance, nearest = distance_transform_edt(~covered, return_indices=True)
    target = target_alpha.reshape(shape) > 0
    assign = (~covered) & target & (distance <= radius)
    owners[assign] = owners[tuple(axis[assign] for axis in nearest)]
    return owners.reshape(-1)


def _region_stats(before, after, face_count, channel, silhouette_radius=None):
    if silhouette_radius is not None:
        before_pairs = [(_silhouette_owners(item[0], item[3], item[4], silhouette_radius), item[channel])
                        for item in before]
    else:
        before_pairs = [(item[0], item[channel]) for item in before]
    after_pairs = [(item[0], item[channel]) for item in after]
    counts, first = _fixed_region_means(before_pairs, before_pairs, face_count)
    _, last = _fixed_region_means(before_pairs, after_pairs, face_count)
    return counts, first, last


def _areas(vertices, faces):
    triangle = vertices[faces]
    return 0.5 * np.linalg.norm(np.cross(triangle[:, 1] - triangle[:, 0],
                                          triangle[:, 2] - triangle[:, 0]), axis=1)


def _json_values(values):
    return [float(value) if np.isfinite(value) else None for value in values]


def _json_reward_diagnostics(value):
    if isinstance(value, dict):
        return {str(k): _json_reward_diagnostics(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_reward_diagnostics(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_reward_diagnostics(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _save(path, state):
    temp = path + '.tmp'
    torch.save(state, temp)
    os.replace(temp, path)


def _configuration_differences(saved, requested, prefix=''):
    for key in sorted(saved.keys() | requested.keys()):
        path = prefix + key
        if key not in saved:
            yield path + ' (missing from checkpoint)'
        elif key not in requested:
            yield path + ' (missing from current run)'
        elif isinstance(saved[key], dict) and isinstance(requested[key], dict):
            yield from _configuration_differences(saved[key], requested[key], path + '.')
        elif saved[key] != requested[key]:
            yield path


def run_multiround(trainer, train_data, val_data, selection_views, evaluation_views, *, episode=None):
    opt = trainer.opt
    horizon = getattr(opt, 'refine_multiround_horizon', 3)
    stop_after = getattr(opt, 'refine_stop_after_round', 0)
    audit = getattr(opt, 'refine_uv_resume_audit', False)
    if stop_after and (not getattr(opt, 'stage1_uv_joint', False) or
                       getattr(opt, 'refine_update_method', '') != 'ppo' or not 0 < stop_after < horizon):
        raise ValueError('Controlled stop requires UV PPO and a round strictly before horizon')
    radius = getattr(opt, 'refine_silhouette_radius', 8.0)
    advantage_baseline = getattr(opt, 'refine_advantage_baseline', 'mean')
    advantage_scale = getattr(opt, 'refine_advantage_scale', 'std')
    advantage_clip = getattr(opt, 'refine_advantage_clip', 5.0)
    candidate_fraction = getattr(opt, 'refine_candidate_fraction', 0.5)
    candidate_mode = getattr(opt, 'refine_candidate_mode', 'area')
    area_fraction = getattr(opt, 'refine_area_fraction', .4)
    texture_fraction = getattr(opt, 'refine_texture_fraction', .1)
    action_mode = getattr(opt, 'refine_action_mode', 'bernoulli')
    update_method = getattr(opt, 'refine_update_method', 'policy_gradient')
    ppo_enabled = update_method == 'ppo'
    paired_enabled = getattr(opt, 'refine_paired_reward', False) or getattr(opt, 'refine_ppo_reward_source', 'original') == 'paired'
    reward_source = getattr(opt, 'refine_ppo_reward_source', 'original')
    detail_weight = getattr(opt, 'refine_multiround_detail_weight', 0.)
    fft_mode = getattr(opt, 'refine_texture_observation', 'sobel') == 'fft'
    fft_cutoff = getattr(opt, 'refine_fft_cutoff', .08)
    fft_detail = getattr(opt, 'refine_fft_detail', False)
    detail_window = getattr(opt, 'refine_fft_detail_window', 'same_face')
    if detail_window != 'same_face' and not fft_detail:
        raise ValueError('Alternate detail windows require FFT detail observations')
    if fft_detail and (not fft_mode or not getattr(opt, 'stage1_uv_joint', False)):
        raise ValueError('FFT detail observations require joint UV FFT PPO')
    if (paired_enabled or detail_weight != 0) and (not ppo_enabled or not fft_detail or not getattr(opt, 'stage1_uv_joint', False)):
        raise ValueError('Paired/detail rewards require UV FFT PPO with detail observations')
    if not np.isfinite(detail_weight) or detail_weight < 0:
        raise ValueError('Detail reward weight must be finite and nonnegative')
    critic_architecture = 'texture_face_value_gnn_budget_v1'
    if fft_detail:
        from nerf.refinement_fft import detail_versions
        detail_feature, detail_policy, critic_architecture, detail_definition = detail_versions(detail_window)
    if fft_mode and (not ppo_enabled or getattr(opt, 'refine_policy', 'mlp') != 'gnn' or
            action_mode != 'categorical' or candidate_mode != 'area' or candidate_fraction != .5 or
            getattr(opt, 'lambda_image_grad', 0.) != 0 or getattr(opt, 'lambda_texture_weighted_grad', 0.) != 0 or
            getattr(opt, 'refine_multiround_grad_weight', 0.) != 0 or not 0 < fft_cutoff < np.sqrt(.5)):
        raise ValueError('FFT requires categorical PPO GNN, area 0.5, zero gradient losses/reward and valid cutoff')
    ppo_baseline = getattr(opt, 'refine_ppo_baseline', 'critic')
    if ppo_baseline not in ('critic', 'leave_one_out') or (ppo_baseline != 'critic' and not ppo_enabled):
        raise ValueError('Invalid PPO baseline mode')
    if ppo_baseline != 'critic' and getattr(opt, 'refine_ppo_init_critic', ''):
        raise ValueError('Cannot initialize a critic in leave-one-out mode')
    short_comparison = getattr(opt, 'stage1_short_compare', False)
    ppo_clip = getattr(opt, 'refine_ppo_clip', .2)
    ppo_epochs = getattr(opt, 'refine_ppo_epochs', 3)
    ppo_value_coef = getattr(opt, 'refine_ppo_value_coef', .5)
    ppo_entropy_coef = getattr(opt, 'refine_ppo_entropy_coef', .01)
    allow_stop = getattr(opt, 'refine_rank_stop', False)
    total_face_budget = getattr(opt, 'refine_total_face_budget', 0)
    if total_face_budget < 0 or (total_face_budget and (not ppo_enabled or episode is not None or short_comparison)):
        raise ValueError('Total face budget requires single-trajectory PPO and must be nonnegative')
    stateful_stop = getattr(opt, 'refine_rank_stop_state', False)
    if stateful_stop and (not allow_stop or not ppo_enabled):
        raise ValueError('Candidate-summary stop requires --refine_rank_stop and PPO')
    min_area = getattr(opt, 'refine_min_face_area', 1e-12)
    ema_beta = getattr(opt, 'refine_gradient_ema_beta', 0.9)
    warmup_steps = getattr(opt, 'refine_gradient_ema_warmup_steps', 0)
    if (not opt.refine_rl or opt.refine_compare_random or opt.refine_rl_eval or
            opt.refine_face_budget < 1 or opt.refine_multiround_rounds < 1 or horizon < 1 or opt.refine_rl_lr <= 0 or
            not 0 <= opt.refine_multiround_gamma <= 1):
        raise ValueError('Multi-round training requires --refine_rl, positive budget/rounds/lr and gamma in [0,1]')
    weights = [opt.refine_multiround_sil_weight, opt.refine_multiround_rgb_weight, opt.refine_multiround_face_cost,
               getattr(opt, 'refine_multiround_grad_weight', 0.)]
    if any(not np.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError('Reward weights and face cost must be finite and nonnegative')
    if not np.isfinite(radius) or radius < 0:
        raise ValueError('Silhouette assignment radius must be finite and nonnegative')
    if (advantage_baseline not in ('none', 'mean') or advantage_scale not in ('none', 'std')
            or not np.isfinite(advantage_clip) or advantage_clip < 0):
        raise ValueError('Invalid advantage baseline, scale, or clip')
    if (not 0 < candidate_fraction <= 1 or not 0 <= ema_beta < 1 or
            not np.isfinite(min_area) or min_area < 0 or warmup_steps < 0):
        raise ValueError('Invalid candidate fraction, EMA decay or minimum area')
    reward_views = opt.refine_rl_reward_views or selection_views
    if ppo_enabled:
        if (not selection_views or len(selection_views) != len(set(selection_views)) or
                any(view < 0 or view >= len(train_data.poses) for view in selection_views)):
            raise ValueError('PPO selection views must index the training dataset')
        if (not evaluation_views or len(evaluation_views) != len(set(evaluation_views)) or
                any(view < 0 or view >= len(val_data.poses) for view in evaluation_views)):
            raise ValueError('PPO evaluation views must index the validation dataset')
    else:
        _select_views(len(val_data.poses), 1, selection_views, evaluation_views)
    if (not reward_views or len(reward_views) != len(set(reward_views)) or
            any(view < 0 or view >= len(train_data.poses) for view in reward_views)):
        raise ValueError('Reward views must be unique indices in the training dataset')
    policy_type = getattr(opt, 'refine_policy', 'mlp')
    if policy_type not in ('mlp', 'gnn'):
        raise ValueError('Unknown Stage 1 policy type')
    if action_mode not in ('bernoulli', 'categorical') or (action_mode == 'categorical' and policy_type != 'gnn') or (allow_stop and action_mode != 'categorical'):
        raise ValueError('Categorical selection requires GNN; stop requires categorical selection')
    if update_method not in ('policy_gradient', 'ppo') or (ppo_enabled and (action_mode != 'categorical' or policy_type != 'gnn')):
        raise ValueError('PPO requires stochastic categorical GNN actions')
    if ppo_enabled and getattr(opt, 'train_split', 'train') != 'train':
        raise ValueError('PPO observations and rewards require the train split; trainval/all can include evaluation views')
    if ppo_enabled and (not np.isfinite(ppo_clip) or not 0 < ppo_clip < 1 or ppo_epochs < 1 or
                        not np.isfinite(ppo_value_coef) or ppo_value_coef < 0 or
                        not np.isfinite(ppo_entropy_coef) or ppo_entropy_coef < 0):
        raise ValueError('Invalid PPO clip, epochs, value or entropy coefficient')
    if candidate_mode not in ('area', 'hybrid') or not 0 < area_fraction + texture_fraction <= 1 or min(area_fraction, texture_fraction) < 0:
        raise ValueError('Invalid candidate mode or hybrid fractions')
    policy_objective = ('categorical_ppo_face_lineage_v1' if ppo_enabled else
                        CATEGORICAL_OBJECTIVE if action_mode == 'categorical' else POLICY_OBJECTIVE)
    config = {'checkpoint': os.path.abspath(opt.ckpt), 'mesh': os.path.abspath(opt.mesh),
              'checkpoint_sha256': file_sha256(opt.ckpt), 'mesh_sha256': file_sha256(opt.mesh),
              'selection_views': selection_views, 'reward_views': reward_views,
              'reward_view_dataset': 'train', 'evaluation_views': evaluation_views,
              'evaluation_view_dataset': 'val', 'seed': opt.seed, 'budget': opt.refine_face_budget,
              'steps': opt.refine_experiment_steps, 'rounds': opt.refine_multiround_rounds,
              'horizon': horizon, 'silhouette_radius': radius,
              'gamma': opt.refine_multiround_gamma, 'weights': weights, 'policy_lr': opt.refine_rl_lr,
              'reward_version': REWARD_VERSION,
              'reward_missing_rule': 'sum valid RGB, silhouette and gradient improvements independently; require at least one observation and valid cost',
              'reward_reason_codes': REWARD_REASON_CODES,
              'reward_status_codes': {'valid': 0, 'no_valid_reconstruction_observation': 1, 'invalid_cost': 2},
              'silhouette_error': 'absolute antialiased raster alpha minus ground-truth alpha',
              'pixel_regions': 'pre-update face index; uncovered target pixels assigned to nearest face within radius for silhouette',
              'lineage_weights': 'child area after optimization normalized over each parent',
              'cost_allocation': 'all faces added by an edge charged once to its first executing requester',
              'policy_objective': policy_objective,
              'budget_decision_mode': ('categorical without replacement with current budget' if action_mode == 'categorical' else 'area order, sequential remaining/per-round budget, stop sampling at zero'),
              'feature_version': FEATURE_VERSION,
              'policy_type': policy_type,
              'policy_architecture': (RANK_POLICY_VERSION if action_mode == 'categorical' else TEXTURE_POLICY_VERSION) if policy_type == 'gnn' else 'candidate_mlp_v1',
              'action_mode': action_mode, 'allow_stop': bool(allow_stop),
              'texture_feature_version': TEXTURE_FEATURE_VERSION if policy_type == 'gnn' else None,
              'texture_definition': TEXTURE_DEFINITION if policy_type == 'gnn' or weights[3] > 0 else None,
              'advantage_config': {'baseline': advantage_baseline, 'scale': advantage_scale, 'clip': advantage_clip},
              'lineage_missing_rule': 'renormalize positive-area valid children; otherwise retain valid local reward'}
    if getattr(opt, 'stage1_uv_joint', False):
        from nerf.uv_refinement import UV_STATE_VERSION
        config['uv_joint'] = {'version': UV_STATE_VERSION, 'atlas_size': opt.stage1_uv_atlas_size,
                              'vertex_adam': 'old moments retained; new midpoint moments zero; shared step retained',
                              'appearance': 'sigmoid(base logit + world camera-to-surface ray direction dot RGB coefficients)'}
    if fft_mode:
        from nerf.refinement_fft import FFT_FEATURE_VERSION, FFT_POLICY_VERSION, FFT_REWARD_VERSION, FFT_DEFINITION
        config.update(texture_feature_version=FFT_FEATURE_VERSION, policy_architecture=FFT_POLICY_VERSION,
                      texture_definition=FFT_DEFINITION, reward_version=FFT_REWARD_VERSION,
                      fft_config={'cutoff': fft_cutoff, 'source': 'training target RGB only'},
                      categorical_candidate_order='face_id_ascending_v1',
                      reward_missing_rule='sum valid RGB and silhouette improvements independently; require at least one observation and valid cost')
        if fft_detail:
            config.update(texture_feature_version=detail_feature, policy_architecture=detail_policy,
                          texture_definition=FFT_DEFINITION + '; ' + detail_definition)
            config['fft_config']['source'] = 'training target FFT and current UV detail recovery error'
            if detail_window != 'same_face':
                config['fft_config']['detail_window'] = detail_window
    if paired_enabled or detail_weight != 0:
        config['detail_paired_reward'] = {'version': 'fixed_old_face_paired_rgb_detail_v1',
            'source': reward_source, 'detail_weight': detail_weight, 'paired_control': paired_enabled,
            'fixed_region': 'old face pixel IDs; RGB uses finite losses even if face changes or disappears; detail requires valid values in all compared renders',
            'common_owner': 'diagnostic only; old face must equal control face and parent of refined face',
            'cost': 'actual added faces charged once to executing edge requester',
            'interpretation': 'shared no-refinement control; simultaneous splits make face attribution approximate'}
    if stateful_stop:
        config['stop_policy_version'] = 'candidate_summary_v1'
    if total_face_budget:
        config['total_face_budget'] = total_face_budget
    if ppo_enabled:
        init_path = getattr(opt, 'refine_ppo_init_actor', '')
        critic_init_path = getattr(opt, 'refine_ppo_init_critic', '')
        config['ppo'] = {'baseline_mode': ppo_baseline, 'clip': ppo_clip, 'epochs': ppo_epochs, 'value_coef': ppo_value_coef,
                         'entropy_coef': ppo_entropy_coef,
                         'actor_init': os.path.abspath(init_path) if init_path else None,
                         'actor_init_sha256': file_sha256(init_path) if init_path else None,
                         'critic_init': os.path.abspath(critic_init_path) if critic_init_path else None,
                         'critic_init_sha256': file_sha256(critic_init_path) if critic_init_path else None,
                         'selection_view_dataset': 'train', 'reward_view_dataset': 'train',
                         'critic': ('separate two-layer face GNN; budget at each face decision, initial budget for unrequested faces' if ppo_baseline == 'critic' else None),
                         'critic_architecture': (critic_architecture if ppo_baseline == 'critic' else None),
                         'advantage': ('finite requester lineage return plus valid passive-neighbor returns minus corresponding critic values; normalize valid decisions only' if ppo_baseline == 'critic' else
                                       'combined requester/passive return minus leave-one-out mean of other valid decisions; normalize valid decisions only; coupled actions do not guarantee an unbiased gradient'),
                         'credit': 'approximate requester return plus valid passive-neighbor returns; rejected and stop actions have no fabricated advantage',
                         'replay': 'stochastic categorical conditional probability using exact remaining candidates and budget'}
    if short_comparison:
        from nerf.stage1_short_comparison import REFINEMENT_STEPS, TOTAL_BUDGET, INSPIRATION
        config['short_comparison'] = {'schedule': list(REFINEMENT_STEPS), 'total_budget': TOTAL_BUDGET,
                                      'final_step': 6000, 'description': INSPIRATION}
    excluded_options = {'refine_experiment_output', 'refine_multiround_resume', 'refine_multiround_rounds',
                        'refine_multiround_horizon', 'refine_silhouette_radius', 'refine_multibranch_compare_policy',
                        'refine_face_gradient_diagnostics', 'refine_loss_gradient_diagnostics',
                        'refine_loss_gradient_interval', 'refine_loss_gradient_max_samples',
                        'stage1_fixed_policy', 'stage1_policy_views', 'stage1_policy_round_budget', 'stage1_policy_total_budget',
                        'stage1_policy_start_step', 'stage1_policy_allow_early_mesh', 'stage1_refine_at_steps', 'stage1_full_report',
                        'stage1_recovery_checkpoint', 'stage1_recovery_output', 'stage1_resume_checkpoint',
                        'refine_update_method', 'refine_ppo_clip', 'refine_ppo_epochs', 'refine_ppo_value_coef',
                        'refine_ppo_entropy_coef', 'refine_ppo_baseline', 'refine_ppo_init_actor', 'refine_ppo_init_critic',
                        'refine_ppo_bootstrap_steps', 'stage1_short_compare', 'refine_texture_observation', 'refine_fft_cutoff', 'refine_fft_detail',
                        'refine_uv_atlas_compare', 'refine_uv_perceptual_metrics', 'refine_uv_alternate_steps',
                        'refine_uv_pre_steps', 'refine_uv_alternate_lr', 'refine_uv_alternation_compare',
                        'refine_uv_solver', 'refine_uv_lbfgs_compare', 'refine_uv_objective', 'refine_uv_distortion_weight', 'refine_uv_rgb_compare',
                        'refine_uv_rgb_nonincrease', 'refine_uv_rgb_tolerance', 'refine_uv_rgb_fallback',
                        'refine_uv_fallback_distortion_max_ratio', 'refine_uv_gradient_diagnostics',
                        'refine_uv_test_view', 'refine_uv_test_crop', 'refine_uv_repair_initial',
                        'refine_fft_detail_window', 'refine_ppo_episodes_per_update', 'refine_ppo_episode_updates',
                        'stage1_uv_joint', 'stage1_uv_atlas_size', 'refine_stop_after_round', 'refine_uv_resume_audit',
                        'refine_paired_reward', 'refine_ppo_reward_source', 'refine_multiround_detail_weight',
                        'refine_ppo_source_manifest', 'refine_record_dataset_provenance', 'refine_rank_stop_state',
                        'refine_total_face_budget'}
    config['options'] = {key: value for key, value in vars(opt).items() if key not in excluded_options}
    if episode is not None:
        config['episode_id'] = episode['id']
    alternate = getattr(opt, 'refine_uv_alternate_steps', 0)
    if alternate:
        from nerf.refinement_uv_alternation import UV_ALTERNATION_VERSION
        config['uv_alternation'] = {'version': UV_ALTERNATION_VERSION, 'steps': alternate,
                                    'pre_steps': opt.refine_uv_pre_steps, 'lr': opt.refine_uv_alternate_lr}
        if getattr(opt, 'refine_uv_solver', 'adam') == 'lbfgs':
            config['uv_alternation']['solver'] = 'lbfgs_feasible_backtracking_endpoint_v2'
        if getattr(opt, 'refine_uv_objective', 'distortion') == 'rgb_distortion':
            config['uv_alternation'].update(objective='rgb_distortion_v1',
                                            distortion_weight=opt.refine_uv_distortion_weight)
            if getattr(opt, 'refine_uv_rgb_nonincrease', False):
                config['uv_alternation']['rgb_nonincrease_tolerance'] = opt.refine_uv_rgb_tolerance
                if getattr(opt, 'refine_uv_rgb_fallback', False):
                    config['uv_alternation']['fallback_distortion_max_ratio'] = opt.refine_uv_fallback_distortion_max_ratio
    carried_policy = episode['policy'] if episode is not None else None
    if getattr(opt, 'lambda_stage1_depth', 0) > 0:
        from nerf.stage1_depth import Stage1DepthSource
        config['stage1_depth_source'] = Stage1DepthSource(opt.stage1_depth_manifest).describe()
    model = trainer.model
    if (audit or episode is not None) and not opt.refine_multiround_resume:
        # A mesh bootstrap has no PPO or RNG state. Establish the same streams
        # independently of what model construction or warmup consumed.
        random.seed(opt.seed)
        np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    policy = (RankedTextureFacePolicy(stateful_stop=stateful_stop) if action_mode == 'categorical' else TextureFacePolicy()) if policy_type == 'gnn' else CandidatePolicy()
    if fft_mode:
        from nerf.refinement_gnn import RankedFFTFacePolicy
        policy = RankedFFTFacePolicy(detail=fft_detail, detail_window=detail_window, stateful_stop=stateful_stop)
    critic = None
    if ppo_enabled:
        if ppo_baseline == 'critic':
            from nerf.refinement_ppo import FaceValueGNN
            if fft_mode:
                from nerf.refinement_ppo import FFTFaceValueGNN
                critic = FFTFaceValueGNN(detail=fft_detail, detail_window=detail_window)
            else:
                critic = FaceValueGNN()
        init_path = getattr(opt, 'refine_ppo_init_actor', '')
        if init_path and not opt.refine_multiround_resume and carried_policy is None:
            from nerf.refinement_multibranch import load_trajectory_policy
            source = torch.load(init_path, map_location='cpu')
            source_config = source.get('config', {})
            if not source_config.get('checkpoint_sha256') or not source_config.get('mesh_sha256'):
                raise ValueError('PPO actor source lacks Stage 1 checkpoint or mesh provenance')
            initial = load_trajectory_policy(init_path, source_config.get('checkpoint_sha256'), source_config.get('mesh_sha256'))
            if not isinstance(initial, RankedTextureFacePolicy):
                raise ValueError('PPO actor initialization requires a compatible categorical texture GNN trajectory')
            if bool(source_config.get('allow_stop', False)) != bool(allow_stop):
                raise ValueError('PPO actor source stop-action setting differs; match --refine_rank_stop to the source')
            if bool(getattr(initial, 'stateful_stop', False)) != bool(stateful_stop):
                raise ValueError('PPO actor stop policy version differs from this run')
            expected_settings = {'mode': candidate_mode, 'fraction': candidate_fraction, 'min_area': min_area,
                                 'ema_beta': ema_beta, 'area_fraction': area_fraction,
                                 'texture_fraction': texture_fraction,
                                 'self_loops': getattr(opt, 'refine_graph_self_loops', False)}
            if any(initial.candidate_settings[key] != value for key, value in expected_settings.items()):
                raise ValueError('PPO actor source candidate/graph feature settings differ from this run')
            from nerf.refinement_gnn import RankedFFTFacePolicy
            if fft_mode != isinstance(initial, RankedFFTFacePolicy):
                raise ValueError('FFT and Sobel actor versions cannot be mixed')
            if fft_mode and (initial.fft_detail != fft_detail or
                             initial.detail_window != detail_window or initial.fft_cutoff != fft_cutoff):
                raise ValueError('FFT actor initialization observation version or cutoff mismatch')
            policy.load_state_dict(initial.state_dict(), strict=True)
        critic_init_path = getattr(opt, 'refine_ppo_init_critic', '')
        if critic_init_path and not opt.refine_multiround_resume and carried_policy is None:
            critic_source = torch.load(critic_init_path, map_location='cpu')
            if ('ppo_critic' not in critic_source or 'ppo' not in critic_source.get('config', {})):
                raise ValueError('PPO critic initialization requires a PPO trajectory containing critic weights')
            critic_config = critic_source['config']
            if (critic_config.get('feature_version') != FEATURE_VERSION or
                    critic_config.get('texture_feature_version') != config['texture_feature_version'] or
                    critic_config.get('policy_architecture') != config['policy_architecture'] or
                    (fft_mode and critic_config.get('fft_config', {}).get('cutoff') != fft_cutoff) or
                    critic_config['ppo'].get('critic_architecture', 'texture_face_value_gnn_budget_v1') != critic_architecture):
                raise ValueError('PPO critic source has incompatible graph features or architecture')
            try:
                critic.load_state_dict(critic_source['ppo_critic'], strict=True)
            except RuntimeError as error:
                raise ValueError('PPO critic source has an incompatible architecture') from error
    optimizer = torch.optim.Adam(list(policy.parameters()) + (list(critic.parameters()) if critic is not None else []), lr=opt.refine_rl_lr)
    if carried_policy is not None and not opt.refine_multiround_resume:
        policy.load_state_dict(carried_policy['policy'], strict=True)
        if critic is not None:
            critic.load_state_dict(carried_policy['ppo_critic'], strict=True)
        optimizer.load_state_dict(copy.deepcopy(carried_policy['policy_optimizer']))
    policy_initialization = None
    if ppo_enabled:
        from nerf.refinement_uv_evaluation import _state_hash
        actor_path = getattr(opt, 'refine_ppo_init_actor', '')
        critic_path = getattr(opt, 'refine_ppo_init_critic', '')
        policy_initialization = {
            'version': 'ppo_policy_initialization_v1',
            'actor': {'source': 'episode_carried' if carried_policy is not None else 'checkpoint' if actor_path else 'random',
                      'checkpoint': os.path.abspath(actor_path) if actor_path and carried_policy is None else None,
                      'checkpoint_sha256': file_sha256(actor_path) if actor_path and carried_policy is None else None,
                      'weights_sha256': _state_hash(policy.state_dict())},
            'critic': {'source': 'none' if critic is None else 'episode_carried' if carried_policy is not None else 'checkpoint' if critic_path else 'random',
                       'checkpoint': os.path.abspath(critic_path) if critic is not None and critic_path and carried_policy is None else None,
                       'checkpoint_sha256': file_sha256(critic_path) if critic is not None and critic_path and carried_policy is None else None,
                       'weights_sha256': _state_hash(critic.state_dict()) if critic is not None else None},
            'random_seed': opt.seed,
            'note': 'Hashes identify initialized weights before PPO updates; random weights use torch.manual_seed with this seed.'}
    generator = torch.Generator().manual_seed(opt.seed)
    transitions = []
    history = []
    ppo_history = []
    completed = False
    vertex_state = {'ema': np.zeros(len(model.vertices), dtype=np.float64),
                    'seen': np.zeros(len(model.vertices), dtype=bool)}
    if short_comparison and not opt.refine_multiround_resume:
        initial_ema = getattr(trainer, '_ppo_bootstrap_vertex_state', None)
        if initial_ema is None or len(initial_ema['ema']) != len(model.vertices) or len(initial_ema['seen']) != len(model.vertices):
            raise ValueError('Short PPO requires the vertex EMA captured during the 1000-step bootstrap')
        vertex_state = {'ema': np.asarray(initial_ema['ema'], dtype=np.float64).copy(),
                        'seen': np.asarray(initial_ema['seen'], dtype=bool).copy()}
    vertex_mapping = np.repeat(np.arange(len(model.vertices))[:, None], 2, axis=1)
    ema_initialization = 'zero_initial_mesh'
    ema_warmup = None
    reward_transition = {'mode': 'new_training', 'version': REWARD_VERSION, 'weights': weights}
    if opt.refine_multiround_resume:
        saved = (episode['active'] if episode is not None else
                 torch.load(opt.refine_multiround_resume, map_location='cpu'))
        if ppo_enabled:
            policy_initialization = saved.get('policy_initialization', {
                'version': 'legacy_unrecorded', 'note': 'Original initialization provenance was not saved; current policy and optimizer are restored from this trajectory.'})
        from nerf.refinement_scaler import validate_scaler_compatibility
        validate_scaler_compatibility(trainer, saved, 'PPO trajectory')
        old_config = dict(saved['config'])
        requested_config = dict(config)
        if fft_mode and 'categorical_candidate_order' not in old_config:
            # Legacy FFT trajectories sampled in candidate rank order. Keep that
            # order for future draws from the restored generator as well.
            config.pop('categorical_candidate_order')
            requested_config.pop('categorical_candidate_order')
        if ppo_enabled and 'ppo' in old_config:
            old_config['ppo'] = dict(old_config['ppo'])
            old_config['ppo'].setdefault('baseline_mode', 'critic')
            if old_config['ppo']['baseline_mode'] != ppo_baseline:
                raise ValueError('PPO baseline mode mismatch (ppo.baseline_mode); start a new experiment with actor initialization only')
            old_config['ppo'].setdefault('critic_init', None)
            old_config['ppo'].setdefault('critic_init_sha256', None)
            old_config['ppo'].setdefault('critic_architecture', 'texture_face_value_gnn_budget_v1' if ppo_baseline == 'critic' else None)
        old_action_mode = old_config.pop('action_mode', 'bernoulli')
        old_stop = old_config.pop('allow_stop', False)
        requested_config.pop('action_mode')
        requested_config.pop('allow_stop')
        if old_action_mode != action_mode or old_stop != allow_stop:
            keys = [key for key, previous, current in (('action_mode', old_action_mode, action_mode),
                                                        ('allow_stop', old_stop, allow_stop)) if previous != current]
            raise ValueError('Action distribution mismatch ({}); start a new policy from Stage 1'.format(', '.join(keys)))
        old_reward_version = old_config.pop('reward_version', 'strict_observations_v1')
        requested_config.pop('reward_version')
        old_config.pop('reward_missing_rule', None)
        requested_config.pop('reward_missing_rule')
        old_config.pop('reward_reason_codes', None)
        requested_config.pop('reward_reason_codes')
        old_config.pop('reward_status_codes', None)
        requested_config.pop('reward_status_codes')
        old_reward_weights = list(old_config.get('weights', []))
        if len(old_reward_weights) == 3:
            old_reward_weights.append(0.)
        reward_changed = old_reward_version != config['reward_version'] or old_reward_weights != weights
        if not saved['completed'] and reward_changed:
            keys = [key for key, previous, current in (('reward_version', old_reward_version, config['reward_version']),
                                                        ('weights', old_reward_weights, weights)) if previous != current]
            raise ValueError('Cannot resume an open segment with a different reward version or weights ({}); '
                             'use a completed checkpoint or start from Stage 1'.format(', '.join(keys)))
        if saved['completed']:
            old_config.pop('weights', None)
            requested_config.pop('weights')
        reward_transition = {'mode': 'completed_checkpoint_new_reward' if saved['completed'] and reward_changed else 'resume_same_reward',
                             'source_version': old_reward_version, 'source_weights': old_reward_weights,
                             'version': config['reward_version'], 'weights': weights,
                             'policy_optimizer_reset': bool(saved['completed'] and reward_changed)}
        if not saved['completed']:
            reward_transition = saved.get('reward_transition', reward_transition)
        old_texture_version = old_config.pop('texture_feature_version', None)
        requested_texture_version = requested_config.pop('texture_feature_version')
        old_config.pop('texture_definition', None)
        requested_config.pop('texture_definition')
        if len(old_config.get('weights', [])) == 3 and weights[3] == 0:
            old_config['weights'] = list(old_config['weights']) + [0.]
        old_policy_type = old_config.pop('policy_type', 'mlp')
        requested_config.pop('policy_type')
        old_architecture = old_config.pop('policy_architecture', 'candidate_mlp_v1')
        requested_architecture = requested_config.pop('policy_architecture')
        if old_policy_type != policy_type or old_architecture != requested_architecture:
            if old_policy_type == policy_type == 'gnn':
                raise ValueError('GNN architecture/feature version mismatch (policy_architecture); old GNN weights cannot be resumed as a texture GNN, retrain from Stage 1')
            raise ValueError('Policy architecture mismatch (policy_type or policy_architecture): checkpoint is {}, requested {}'.format(old_policy_type, policy_type))
        if old_texture_version != requested_texture_version:
            raise ValueError('Texture feature version mismatch (texture_feature_version): old GNN checkpoint cannot resume; retrain the texture GNN')
        old_options = dict(old_config.get('options', {}))
        requested_options = dict(requested_config.get('options', {}))
        # This standalone evaluation switch is absent in older trajectories.
        # Only its disabled default is equivalent to an omitted flag.
        for options in (old_options, requested_options):
            if options.get('refine_uv_short_eval') is False:
                options.pop('refine_uv_short_eval')
        for key, default in [('refine_candidate_mode', 'area'), ('refine_area_fraction', .4),
                             ('refine_texture_fraction', .1), ('refine_action_mode', 'bernoulli'), ('refine_rank_stop', False)]:
            if key not in old_options and requested_options.get(key, default) == default:
                requested_options.pop(key, None)
        if saved['completed']:
            for key in ('refine_multiround_sil_weight', 'refine_multiround_rgb_weight',
                        'refine_multiround_face_cost', 'refine_multiround_grad_weight'):
                old_options.pop(key, None)
                requested_options.pop(key, None)
        if 'refine_multiround_grad_weight' not in old_options and weights[3] == 0:
            requested_options.pop('refine_multiround_grad_weight', None)
        # Graph recording does not change the policy or the optimization trajectory.
        for key in ('refine_multibranch_policy_mode',):
            old_options.pop(key, None)
            requested_options.pop(key, None)
        old_options.pop('refine_face_gradient_diagnostics', None)
        requested_options.pop('refine_face_gradient_diagnostics', None)
        for key in ('refine_loss_gradient_diagnostics', 'refine_loss_gradient_interval', 'refine_loss_gradient_max_samples'):
            old_options.pop(key, None)
            requested_options.pop(key, None)
        if 'stage0_checkpoint' not in old_options and not requested_options.get('stage0_checkpoint', ''):
            requested_options.pop('stage0_checkpoint', None)
        for key in (('refine_observation_graph',) if policy_type == 'gnn' else ('refine_observation_graph', 'refine_graph_self_loops')):
            old_options.pop(key, None)
            requested_options.pop(key, None)
        if 'refine_policy' not in old_options and policy_type == 'mlp':
            requested_options.pop('refine_policy', None)
        if 'refine_gradient_ema_warmup_steps' not in old_options and warmup_steps == 0:
            requested_options.pop('refine_gradient_ema_warmup_steps', None)
        # Older checkpoints predate silhouette supervision and used its zero default.
        if saved['completed']:
            # A new segment may intentionally use a different mesh loss.
            old_options.pop('lambda_sil', None)
            requested_options.pop('lambda_sil', None)
            old_options.pop('lambda_image_grad', None)
            requested_options.pop('lambda_image_grad', None)
            for key in ('lambda_texture_weighted_grad', 'texture_gradient_gain', 'texture_gradient_weight_cap'):
                old_options.pop(key, None)
                requested_options.pop(key, None)
            for key in ('lambda_stage1_depth', 'stage1_depth_manifest'):
                old_options.pop(key, None)
                requested_options.pop(key, None)
            old_config.pop('stage1_depth_source', None)
            requested_config.pop('stage1_depth_source', None)
        elif 'lambda_sil' not in old_options and requested_options.get('lambda_sil', 0) == 0:
            requested_options.pop('lambda_sil', None)
        if not saved['completed'] and 'lambda_image_grad' not in old_options and requested_options.get('lambda_image_grad', 0) == 0:
            requested_options.pop('lambda_image_grad', None)
        if not saved['completed']:
            for key, default in (('lambda_texture_weighted_grad', 0.), ('texture_gradient_gain', 1.), ('texture_gradient_weight_cap', 4.)):
                if key not in old_options and requested_options.get(key, default) == default:
                    requested_options.pop(key, None)
        if not saved['completed'] and 'lambda_stage1_depth' not in old_options and requested_options.get('lambda_stage1_depth', 0) == 0:
            requested_options.pop('lambda_stage1_depth', None)
            if not requested_options.get('stage1_depth_manifest', ''):
                requested_options.pop('stage1_depth_manifest', None)
        old_config['options'], requested_config['options'] = old_options, requested_options
        old_config.pop('rounds')
        requested_config.pop('rounds')
        old_horizon = old_config.pop('horizon', None)
        old_radius = old_config.pop('silhouette_radius', None)
        old_objective = old_config.pop('policy_objective', None)
        requested_config.pop('policy_objective')
        old_config.pop('budget_decision_mode', None)
        requested_config.pop('budget_decision_mode')
        old_feature_version = old_config.pop('feature_version', None)
        requested_config.pop('feature_version')
        requested_config.pop('horizon')
        requested_config.pop('silhouette_radius')
        if not saved['completed'] and old_objective != policy_objective:
            raise ValueError('Cannot resume an open segment from a different policy objective (policy_objective); '
                             'resume a completed checkpoint or start from Stage 1')
        if old_feature_version != FEATURE_VERSION and not getattr(opt, 'refine_reinitialize_legacy_policy', False):
            raise ValueError('Legacy policy has incompatible input dimensions (feature_version); start from Stage 1 or explicitly use --refine_reinitialize_legacy_policy on a completed trajectory')
        if saved['completed']:
            old_config.pop('pixel_regions', None)
            requested_config.pop('pixel_regions', None)
        if saved['completed'] and old_objective != policy_objective:
            old_config.pop('advantage_config', None)
            requested_config.pop('advantage_config', None)
            old_config.pop('lineage_missing_rule', None)
            requested_config.pop('lineage_missing_rule', None)
            old_options = dict(old_config.get('options', {}))
            new_options = dict(requested_config.get('options', {}))
            for key in ('refine_multibranch_eval', 'refine_multibranch_policy',
                        'refine_multibranch_rounds', 'refine_multibranch_total_budget',
                        'refine_advantage_baseline', 'refine_advantage_scale', 'refine_advantage_clip'):
                if key not in old_options:
                    new_options.pop(key, None)
            for key in ('refine_candidate_fraction', 'refine_min_face_area',
                        'refine_gradient_ema_beta', 'refine_reinitialize_legacy_policy'):
                if key not in old_options:
                    new_options.pop(key, None)
            old_config['options'], requested_config['options'] = old_options, new_options
        differences = list(_configuration_differences(old_config, requested_config))
        if not saved['completed']:
            for key, previous, current in (('horizon', old_horizon, horizon),
                                           ('silhouette_radius', old_radius, radius)):
                if previous != current:
                    differences.append(key)
        if differences:
            raise ValueError('Resume checkpoint configuration or input file hashes differ: ' + ', '.join(differences))
        model.vertices = saved['vertices'].to(trainer.device)
        model.triangles = saved['triangles'].to(trainer.device)
        model.vertices_offsets = nn.Parameter(torch.zeros_like(model.vertices))
        model.v_cumsum = saved['v_cumsum']
        model.f_cumsum = saved['f_cumsum']
        if getattr(opt, 'stage1_uv_joint', False):
            from nerf.uv_refinement import restore_uv_state, freeze_color_networks, validate_uv_checkpoint
            if 'uv_state' not in saved:
                raise ValueError('UV trajectory checkpoint is missing UV state')
            validate_uv_checkpoint(saved, opt.stage1_uv_atlas_size)
            restore_uv_state(model, saved['uv_state'])
            freeze_color_networks(model)
            model.uv_joint_enabled = True
            model.refinement_event = None
        elif 'uv_state' in saved:
            raise ValueError('UV trajectory requires --stage1_uv_joint')
        model.load_state_dict(saved['model'], strict=True)
        model.triangles_errors = torch.zeros(len(model.triangles), device=trainer.device)
        model.triangles_errors_cnt = torch.zeros(len(model.triangles), device=trainer.device)
        trainer.optimizer = trainer.optimizer_fn(model)
        if getattr(opt, 'stage1_uv_joint', False):
            trainer.lr_scheduler = trainer.lr_scheduler_fn(trainer.optimizer)
            trainer.optimizer.load_state_dict(saved['mesh_optimizer'])
        else:
            trainer.optimizer.load_state_dict(saved['mesh_optimizer'])
            trainer.lr_scheduler = trainer.lr_scheduler_fn(trainer.optimizer)
        trainer.lr_scheduler.load_state_dict(saved['mesh_scheduler'])
        if getattr(opt, 'stage1_uv_joint', False):
            from nerf.uv_refinement import validate_uv_optimizer
            validate_uv_optimizer(trainer.optimizer, model)
        from nerf.refinement_scaler import restore_scaler
        restore_scaler(trainer, saved, 'PPO trajectory')
        trainer.global_step = saved['global_step']
        if old_feature_version == FEATURE_VERSION:
            try:
                policy.load_state_dict(saved['policy'], strict=True)
            except RuntimeError as error:
                raise ValueError('Resumed PPO actor weights do not match the requested feature dimensions or architecture') from error
        if ppo_enabled:
            if 'ppo_rng_state' not in saved:
                raise ValueError('PPO resume checkpoint lacks random state')
            if critic is not None:
                if 'ppo_critic' not in saved:
                    raise ValueError('PPO resume checkpoint lacks critic state')
                try:
                    critic.load_state_dict(saved['ppo_critic'], strict=True)
                except RuntimeError as error:
                    raise ValueError('Resumed PPO critic weights do not match the requested feature dimensions or architecture') from error
            elif 'ppo_critic' in saved:
                raise ValueError('Leave-one-out PPO checkpoint unexpectedly contains critic state')
        if old_feature_version == FEATURE_VERSION:
            if old_objective == policy_objective and not reward_changed:
                optimizer.load_state_dict(saved['policy_optimizer'])
            else:
                trainer.log('[INFO] policy objective or reward changed; retained policy and EMA with a fresh policy optimizer')
            if any(key not in saved for key in ('vertex_gradient_ema', 'vertex_gradient_seen', 'vertex_mapping')):
                raise ValueError('Candidate-policy checkpoint is missing vertex EMA or mapping')
            vertex_state = {'ema': np.asarray(saved['vertex_gradient_ema'], dtype=np.float64),
                            'seen': np.asarray(saved['vertex_gradient_seen'], dtype=bool)}
            vertex_mapping = np.asarray(saved['vertex_mapping'], dtype=np.int64)
            if (len(vertex_state['ema']) != len(model.vertices) or len(vertex_state['seen']) != len(model.vertices)
                    or vertex_mapping.shape != (len(model.vertices), 2)
                    or not np.isfinite(vertex_state['ema']).all()):
                raise ValueError('Saved vertex EMA or mapping does not match the current mesh')
            ema_initialization = saved.get('ema_initialization', 'restored')
            ema_warmup = saved.get('ema_warmup', {'method': 'legacy_checkpoint', 'steps': 0})
        else:
            vertex_state = {'ema': np.zeros(len(model.vertices), dtype=np.float64),
                            'seen': np.zeros(len(model.vertices), dtype=bool)}
            vertex_mapping = np.repeat(np.arange(len(model.vertices))[:, None], 2, axis=1)
            ema_initialization = 'legacy_mesh_zero_ema_and_reinitialized_policy'
            ema_warmup = {'method': 'legacy_mesh_zero_reinitialize', 'steps': 0}
            trainer.log('[INFO] incompatible legacy policy: initialized new policy and zero vertex EMA')
        generator.set_state(saved['generator_state'])
        if ppo_enabled:
            rng = saved['ppo_rng_state']
            random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'].cpu())
            if rng['cuda'] is not None:
                torch.cuda.set_rng_state_all([value.cpu() for value in rng['cuda']])
            ppo_history = saved.get('ppo_history', [])
        history = saved.get('history', [])
        transitions = saved['transitions']
        completed = saved['completed']
        if completed:
            history = history + transitions
            transitions = []

    budget_state = None
    if total_face_budget:
        bootstrap = torch.load(opt.ckpt, map_location='cpu')
        topology = bootstrap.get('stage1_topology') or {}
        if 'triangles' not in topology:
            raise ValueError('Total face budget requires a bootstrap with recorded topology')
        bootstrap_faces = len(topology['triangles'])
        if opt.refine_multiround_resume:
            budget_state = saved.get('total_face_budget_state')
            if not isinstance(budget_state, dict):
                raise ValueError('Resumed trajectory is missing total face budget state')
            initial = budget_state.get('initial_faces')
            added = budget_state.get('added_faces')
            if (type(initial) is not int or type(added) is not int or initial != bootstrap_faces or initial < 1 or added < 0 or
                    budget_state.get('total_budget') != total_face_budget or added > total_face_budget or
                    budget_state.get('remaining') != total_face_budget - added or
                    len(model.triangles) != initial + added or
                    sum(int(row['event']['added_faces']) for row in history + transitions) != added):
                raise ValueError('Resumed mesh and total face budget state are inconsistent')
            if _validate_total_face_history(initial, total_face_budget, opt.refine_face_budget, history + transitions) != (len(model.triangles), added):
                raise ValueError('Resumed mesh and total face budget history are inconsistent')
        else:
            if len(model.triangles) != bootstrap_faces:
                raise ValueError('Starting mesh face count differs from the bootstrap')
            budget_state = {'initial_faces': len(model.triangles), 'total_budget': total_face_budget,
                            'added_faces': 0, 'remaining': total_face_budget}

    def snapshot(finished, audit_name=None, *, trajectory=True):
        from nerf.refinement_scaler import precision_info
        state = {'config': config, 'completed': finished, 'global_step': trainer.global_step,
                 'model': model.state_dict(), 'vertices': model.vertices.detach(),
                 'triangles': model.triangles.detach(), 'v_cumsum': model.v_cumsum,
                 'f_cumsum': model.f_cumsum, 'mesh_optimizer': trainer.optimizer.state_dict(),
                 'mesh_scheduler': trainer.lr_scheduler.state_dict(), 'scaler': trainer.scaler.state_dict(),
                 'policy': policy.state_dict(), 'policy_optimizer': optimizer.state_dict(),
                 'vertex_gradient_ema': vertex_state['ema'], 'vertex_gradient_seen': vertex_state['seen'],
                 'vertex_mapping': vertex_mapping, 'ema_initialization': ema_initialization,
                 'ema_warmup': ema_warmup,
                 'reward_transition': reward_transition,
                 'generator_state': generator.get_state(), 'history': history, 'transitions': transitions,
                 'precision': precision_info(trainer), 'policy_initialization': policy_initialization}
        if budget_state is not None:
            state['total_face_budget_state'] = dict(budget_state)
        if getattr(opt, 'stage1_uv_joint', False):
            from nerf.uv_refinement import capture_uv_state
            state['uv_state'] = capture_uv_state(model)
        if ppo_enabled:
            if critic is not None:
                state['ppo_critic'] = critic.state_dict()
            state['ppo_history'] = ppo_history
            state['ppo_rng_state'] = {'python': random.getstate(), 'numpy': np.random.get_state(),
                                      'torch': torch.get_rng_state(),
                                      'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        if episode is not None:
            state['episode_start'] = episode.get('start_evidence')
            if episode.get('source') is not None:
                state['episode_source'] = episode['source']
        if short_comparison:
            state['short_elapsed_seconds'] = trainer._short_seconds_before + time.perf_counter() - trainer._short_start
        if audit and audit_name:
            with open(os.path.join(opt.refine_experiment_output, audit_name), 'xb') as file:
                torch.save(state, file)
        if episode is not None:
            episode['save'](state)
        elif trajectory:
            _save(os.path.join(opt.refine_experiment_output, 'trajectory.pt'), state)

    if short_comparison and completed and len(history) == 8:
        if trainer.global_step != 6000:
            raise ValueError('Completed short PPO checkpoint does not end at step 6000')
        snapshot(True)
        trainer.log('[INFO] Short PPO trajectory already completed; preparing validation report')
        return

    opt.refine = False
    if not opt.refine_multiround_resume:
        if short_comparison:
            ema_warmup = {'method': 'captured_during_stage1_bootstrap', 'steps': 1000}
            ema_initialization = 'zero_with_missing_mask_then_1000_training_steps'
        else:
            ema_warmup = _warmup_vertex_ema(trainer, train_data, vertex_state, warmup_steps, ema_beta, opt.seed)
            ema_initialization = 'zero_initial_mesh_then_warmup' if warmup_steps else 'zero_initial_mesh'
    if stop_after and len(history) + len(transitions) >= stop_after:
        raise ValueError('Controlled stop round already reached; resume without the stop option')
    if audit:
        if opt.refine_multiround_resume:
            snapshot(False, 'audit_restored_round_{:04d}.pt'.format(len(history) + len(transitions)),
                     trajectory=False)
        else:
            snapshot(False, 'audit_round_0000.pt', trajectory=False)
    elif episode is not None and not opt.refine_multiround_resume:
        # Persist initial actor, critic, optimizer and RNG before the first round.
        snapshot(False, trajectory=False)
    target_round = min(horizon, len(transitions) + opt.refine_multiround_rounds)
    for t in range(len(transitions), target_round):
        global_round = len(history) + t
        if short_comparison:
            from nerf.stage1_short_comparison import next_round_steps
            round_train_steps = next_round_steps(global_round, trainer.global_step)
        else:
            round_train_steps = opt.refine_experiment_steps
        policy_start = time.perf_counter() if short_comparison else None
        count = len(model.triangles)
        effective_budget = min(opt.refine_face_budget, budget_state['remaining']) if budget_state else opt.refine_face_budget
        use_texture = (policy_type == 'gnn' or candidate_mode == 'hybrid') and not fft_mode
        observe_gradient_reward = use_texture or weights[3] > 0
        selection = (_observe_silhouette(trainer, train_data, selection_views, training_dataset=True, texture=use_texture, fft_cutoff=fft_cutoff if fft_mode else None, fft_detail=fft_detail, detail_window=detail_window)
                     if ppo_enabled else _observe(trainer, val_data, selection_views, texture=use_texture))
        selection_observation_seconds = time.perf_counter() - policy_start if short_comparison else 0.
        before = _observe_silhouette(trainer, train_data, reward_views, training_dataset=True, texture=observe_gradient_reward)
        detail_enabled = paired_enabled or detail_weight != 0
        def observe_detail(branch, dataset, views):
            raw = _observe_silhouette(branch, dataset, views, training_dataset=True, fft_cutoff=fft_cutoff,
                                      fft_detail=True, detail_window=detail_window)
            return [{'face': x[0], 'rgb': x[1], 'detail': x[7], 'detail_valid': x[8]} for x in raw]
        before_detail = observe_detail(trainer, train_data, reward_views) if detail_enabled else None
        step_seed = (opt.seed + global_round) % (2 ** 32)
        if short_comparison:
            from nerf.stage1_short_comparison import training_indices
            indices = training_indices(opt.seed, len(train_data.poses), trainer.global_step, trainer.global_step + round_train_steps)
        else:
            indices = np.random.RandomState(step_seed).choice(len(train_data.poses), round_train_steps).tolist()
        control_detail = control_diagnostics = None
        evaluation_before = None if short_comparison else _observe_silhouette(trainer, val_data, evaluation_views)
        if short_comparison:
            policy_start = time.perf_counter()
        sums, observations, view_counts = visibility_counts(selection, count)
        texture_sum = texture_pixels = None
        if candidate_mode == 'hybrid':
            _, texture_sum, texture_pixels = texture_face_sums(selection, count)
        candidate_kw = dict(candidate_mode=candidate_mode, area_fraction=area_fraction,
                            texture_fraction=texture_fraction, texture_error_sum=texture_sum, texture_pixels=texture_pixels)
        model.triangles_errors = torch.tensor(sums, dtype=torch.float32, device=trainer.device)
        model.triangles_errors_cnt = torch.tensor(observations, dtype=torch.float32, device=trainer.device)
        if paired_enabled:
            from nerf.refinement_paired_reward import run_control, isolation_fingerprints
            verify_control = audit or episode is not None
            control_before = (isolation_fingerprints(trainer, policy, optimizer, critic, generator, vertex_state)
                              if verify_control else None)
            control_detail, control_diagnostics = run_control(trainer, train_data, indices, step_seed,
                selection_views, reward_views, vertex_state, ema_beta, alternate, observe_detail)
            if verify_control:
                control_after = isolation_fingerprints(trainer, policy, optimizer, critic, generator, vertex_state)
                changed = [key for key in control_before if control_before[key] != control_after[key]]
                control_diagnostics['live_state_isolation'] = {'before_sha256': control_before,
                    'after_sha256': control_after, 'unchanged': not changed, 'changed': changed}
                if changed:
                    raise RuntimeError('Paired control changed live state: ' + ', '.join(changed))
        current_vertices = (model.vertices + model.vertices_offsets.detach()).cpu().numpy()
        graph_files = None
        graph_state = None
        if getattr(opt, 'refine_observation_graph', False) or policy_type == 'gnn':
            from nerf.refinement_graph import build_face_graph, save_face_graph
            graph, visible, features, feature_info = build_face_graph(
                current_vertices, model.triangles.cpu().numpy(), sums, observations, view_counts,
                len(selection_views), vertex_state['ema'], vertex_state['seen'],
                effective_budget, opt.refine_face_budget, candidate_fraction, min_area,
                getattr(opt, 'refine_graph_self_loops', False), **candidate_kw)
            if policy_type == 'gnn':
                from nerf.refinement_graph import add_texture_features
                if fft_mode:
                    from nerf.refinement_fft import add_fft_features
                    add_fft_features(graph, selection, fft_cutoff, detail=fft_detail, detail_window=detail_window, model=model)
                else:
                    add_texture_features(graph, selection)
                graph_state = policy_graph_state(graph)
            if getattr(opt, 'refine_observation_graph', False):
                graph['metadata']['policy'] = 'shared ' + policy_type + ' policy'
                graph_files = {phase: os.path.abspath(os.path.join(opt.refine_experiment_output,
                                'graph_round_{:04d}_{}.npz'.format(len(history) + t + 1, phase)))
                               for phase in ('before', 'after')}
                save_face_graph(graph_files['before'], graph)
        else:
            visible, features, feature_info = candidate_features(
                current_vertices, model.triangles.cpu().numpy(), sums, observations, view_counts,
                len(selection_views), vertex_state['ema'], vertex_state['seen'], 1.0,
                candidate_fraction, min_area, **candidate_kw)
        # Keep candidate_info in selection rank order for cutoff diagnostics.
        # All sampler arrays and the recorded 'visible' vector share this order.
        if config.get('categorical_candidate_order') == 'face_id_ascending_v1':
            visible, features = candidates_in_face_id_order(visible, features)
        decisions = (CategoricalFaceDecisions(policy, visible, features, opt.refine_face_budget, graph_state,
                                             generator=generator, allow_stop=allow_stop)
                     if action_mode == 'categorical' else
                     SequentialFaceDecisions(policy, visible, features, opt.refine_face_budget, generator=generator, graph=graph_state))
        if effective_budget == 0:
            model.refinement_event = {'requested_faces': [], 'request_status': {}, 'executed_edges': [],
                                      'edge_events': [], 'passive_faces': [], 'added_faces': 0,
                                      'considered_count': 0, 'considered_faces': [], 'stopped': False,
                                      'cumulative_added_faces': [], 'termination_reason': 'total_budget_exhausted'}
            model.parent_face_id = torch.arange(count, device=model.triangles.device, dtype=torch.long)
        elif getattr(opt, 'stage1_uv_joint', False):
            from nerf.refinement_fft import CAPACITY_WINDOW
            from nerf.uv_refinement import refine_uv_transaction
            candidate_mask = np.zeros(count, dtype=bool)
            candidate_mask[visible] = True
            refine_uv_transaction(model, trainer.optimizer, candidate_mask, candidate_order=visible,
                                  max_added_faces=effective_budget, decision_fn=decisions,
                                  validate_area=bool(alternate) or detail_window == CAPACITY_WINDOW)
        else:
            model.refine_and_decimate(export_mesh=False, candidate_order=visible,
                                      max_added_faces=effective_budget, decision_fn=decisions)
        selection_seconds = selection_observation_seconds + time.perf_counter() - policy_start if short_comparison else None
        event = copy.deepcopy(model.refinement_event)
        if stateful_stop:
            event['termination_reason'] = _stop_termination_reason(event, effective_budget)
            event['remaining_budget'] = effective_budget - event['added_faces']
        considered_count = event['considered_count']
        actions = decisions.actions
        parents = model.parent_face_id.cpu().numpy().copy()
        if len(model.triangles) - count != event['added_faces'] or event['added_faces'] > effective_budget:
            raise RuntimeError('Mesh change does not match recorded face budget')
        if budget_state is not None:
            budget_state['added_faces'] += event['added_faces']
            budget_state['remaining'] = total_face_budget - budget_state['added_faces']
        vertex_state['ema'], vertex_state['seen'], vertex_mapping = remap_vertex_ema(
            vertex_state['ema'], vertex_state['seen'], event, len(model.vertices))
        costs = edge_costs(event, count)
        if alternate:
            from nerf.refinement_uv_alternation import train_uv_alternating
            training_losses = train_uv_alternating(trainer, train_data, indices, step_seed, True,
                                                   selection_views, vertex_state, ema_beta)
            # Time is reported in the comparison, not numerical resume state.
            for key in ('seconds', 'stage_seconds'):
                training_losses['uv'].pop(key, None)
        elif getattr(opt, 'stage1_uv_joint', False):
            training_losses = _train_branch(trainer, train_data, indices, step_seed, vertex_state, ema_beta, reset_optimizer=False)
        else:
            training_losses = _train_branch(trainer, train_data, indices, step_seed, vertex_state, ema_beta)
        if graph_files is not None:
            updated_selection = (_observe_silhouette(trainer, train_data, selection_views, training_dataset=True, texture=use_texture, fft_cutoff=fft_cutoff if fft_mode else None, fft_detail=fft_detail, detail_window=detail_window)
                                 if ppo_enabled else _observe(trainer, val_data, selection_views, texture=use_texture))
            updated_sums, updated_pixels, updated_views = visibility_counts(updated_selection, len(model.triangles))
            updated_kw = dict(candidate_mode=candidate_mode, area_fraction=area_fraction, texture_fraction=texture_fraction)
            if candidate_mode == 'hybrid':
                _, updated_texture, updated_texture_pixels = texture_face_sums(updated_selection, len(model.triangles))
                updated_kw.update(texture_error_sum=updated_texture, texture_pixels=updated_texture_pixels)
            updated_graph, _, _, _ = build_face_graph(
                (model.vertices + model.vertices_offsets.detach()).cpu().numpy(), model.triangles.cpu().numpy(),
                updated_sums, updated_pixels, updated_views, len(selection_views), vertex_state['ema'],
                vertex_state['seen'], effective_budget - event['added_faces'], opt.refine_face_budget,
                candidate_fraction, min_area, getattr(opt, 'refine_graph_self_loops', False), **updated_kw)
            if policy_type == 'gnn':
                if fft_mode:
                    from nerf.refinement_fft import add_fft_features
                    add_fft_features(updated_graph, updated_selection, fft_cutoff, detail=fft_detail, detail_window=detail_window, model=model)
                else:
                    add_texture_features(updated_graph, updated_selection)
            updated_graph['metadata']['policy'] = 'shared ' + policy_type + ' policy'
            save_face_graph(graph_files['after'], updated_graph, parents)
        after = _observe_silhouette(trainer, train_data, reward_views, training_dataset=True, texture=observe_gradient_reward)
        evaluation_after = None if short_comparison else _observe_silhouette(trainer, val_data, evaluation_views)
        pixel_counts, rgb_before, rgb_after = _region_stats(before, after, count, 1)
        sil_counts, sil_before, sil_after = _region_stats(before, after, count, 2, radius)
        if observe_gradient_reward:
            grad_counts, grad_before, grad_after = fixed_gradient_regions(before, after, count)
        else:
            grad_counts = np.zeros(count, dtype=np.int64)
            grad_before = grad_after = np.full(count, np.nan)
        rewards, reward_components = local_rewards(rgb_before, rgb_after, sil_before, sil_after, pixel_counts, costs, weights,
                                                   grad_counts, grad_before, grad_after, sil_counts=sil_counts,
                                                   return_details=True)
        paired_info = None
        if detail_enabled:
            from nerf.refinement_paired_reward import compare_fixed_regions, paired_reward, face_roles
            after_detail = observe_detail(trainer, train_data, reward_views)
            original_regions = compare_fixed_regions(before_detail, before_detail, after_detail, parents, count)['fixed_old_pixel_region']
            d = original_regions['detail']
            valid = ~d['missing']
            reward_components['detail'] = {'valid': valid, 'reason': np.where(valid, 0, 1).astype(np.uint8),
                'raw': d['improvement'], 'weighted': d['improvement'] * detail_weight}
            rewards = np.where(np.isfinite(rewards), rewards + np.where(valid, d['improvement'] * detail_weight, 0.),
                               np.where(valid & (detail_weight > 0), d['improvement'] * detail_weight - weights[2] * costs, np.nan))
            original_reward = rewards.copy()
            original_components = copy.deepcopy(reward_components)
            if paired_enabled:
                paired_regions = compare_fixed_regions(before_detail, control_detail, after_detail, parents, count)
                paired_values, paired_components = paired_reward(paired_regions['fixed_old_pixel_region'], costs,
                                                                  weights[1], detail_weight, weights[2])
                for component in paired_components.values():
                    component['reason'] = np.where(component['valid'], 0, 1).astype(np.uint8)
                paired_info = {'original_reward': original_reward, 'original_components': original_components,
                               'original_detail_regions': original_regions, 'paired_reward': paired_values,
                               'paired_components': paired_components, 'fixed_old_pixel_region': paired_regions['fixed_old_pixel_region'],
                               'common_owner_diagnostic': {k: v for k, v in paired_regions.items() if k != 'fixed_old_pixel_region'},
                               'face_roles': face_roles(event, count), 'control': control_diagnostics,
                               'simultaneous_split_attribution': 'approximate; shared control differs in all selected faces'}
                paired_info['valid_face_counts'] = {
                    'original_detail': int((~original_regions['detail']['missing']).sum()),
                    'fixed_region_rgb': int((~paired_regions['fixed_old_pixel_region']['rgb']['missing']).sum()),
                    'fixed_region_detail': int((~paired_regions['fixed_old_pixel_region']['detail']['missing']).sum()),
                    'common_owner_rgb': int((~paired_regions['rgb']['missing']).sum()),
                    'common_owner_detail': int((~paired_regions['detail']['missing']).sum()),
                    'paired_reward': int(np.isfinite(paired_values).sum())}
                if reward_source == 'paired':
                    rewards, reward_components = paired_values, paired_components
        reward_status = np.where(~reward_components['face_cost']['valid'], 2,
                                 np.where(np.isfinite(rewards), 0, 1)).astype(np.uint8)
        outcomes = edge_outcomes(event, count, pixel_counts, rgb_before, rgb_after,
                                 sil_counts, sil_before, sil_after, grad_counts, grad_before, grad_after)
        child_vertices = (model.vertices + model.vertices_offsets.detach()).cpu().numpy()
        child_areas = _areas(child_vertices, model.triangles.cpu().numpy())
        evaluation = None
        if not short_comparison:
            _, eval_rgb_before, eval_rgb_after = _region_stats(evaluation_before, evaluation_after, count, 1)
            eval_sil_counts, eval_sil_before, eval_sil_after = _region_stats(evaluation_before, evaluation_after, count, 2, radius)
            eval_counts, _, _ = _region_stats(evaluation_before, evaluation_after, count, 1)
            valid_eval = eval_counts > 0
            valid_eval_sil = eval_sil_counts > 0
            if valid_eval.any():
                evaluation = {'pixels': int(eval_counts.sum()),
                              'rgb_before': float(np.average(eval_rgb_before[valid_eval], weights=eval_counts[valid_eval])),
                              'rgb_after': float(np.average(eval_rgb_after[valid_eval], weights=eval_counts[valid_eval])),
                              'sil_pixels': int(eval_sil_counts.sum()),
                              'sil_before': float(np.average(eval_sil_before[valid_eval_sil], weights=eval_sil_counts[valid_eval_sil])) if valid_eval_sil.any() else None,
                              'sil_after': float(np.average(eval_sil_after[valid_eval_sil], weights=eval_sil_counts[valid_eval_sil])) if valid_eval_sil.any() else None}
        transitions.append({'round': global_round + 1, 'faces_before': count, 'faces_after': len(model.triangles),
                            'refinement_step': trainer.global_step - round_train_steps,
                            'selection_seconds': selection_seconds,
                            'global_step': trainer.global_step, 'training_indices': indices, 'training_losses': training_losses, 'event': event,
                            'visible': visible, 'features': decisions.features, 'feature_scales': np.asarray(feature_info['normalization_scales']),
                            'candidate_info': feature_info, 'vertex_mapping': vertex_mapping, 'observation_graphs': graph_files,
                            'policy_graph': graph_state,
                            'actions': actions, 'probabilities': decisions.probabilities,
                            'decision_mask': decisions.decided, 'decision_log_probabilities': decisions.log_probabilities,
                            'decision_order': np.asarray(event['considered_faces'], dtype=np.int64), 'round_budget': opt.refine_face_budget,
                            'action_mode': action_mode, 'allow_stop': allow_stop, 'stop_event': getattr(decisions, 'stop_event', None),
                            **({'effective_face_budget': effective_budget, 'total_face_budget_state': dict(budget_state)} if budget_state is not None else {}),
                            'sampling_mode': 'stochastic',
                            'remaining_budget': decisions.remaining, 'considered_count': considered_count,
                            'parent_face_id': parents, 'child_areas': child_areas, 'costs': costs,
                            'reward_pixels': pixel_counts, 'silhouette_pixels': sil_counts, 'rgb_before': rgb_before, 'rgb_after': rgb_after,
                            'sil_before': sil_before, 'sil_after': sil_after, 'reward': rewards,
                            'grad_counts': grad_counts, 'grad_before': grad_before, 'grad_after': grad_after,
                            'reward_components': reward_components,
                            **({'reward_source': reward_source} if detail_enabled else {}),
                            **({'paired_reward_diagnostics': paired_info} if paired_info is not None else {}),
                            'reward_status': reward_status,
                            'edge_outcomes': outcomes,
                            'evaluation': evaluation})
        snapshot(False, 'audit_round_{:04d}.pt'.format(global_round + 1))
        trainer.log('[INFO] multi-round {}: {} -> {} faces'.format(t + 1, count, len(model.triangles)))
        if stop_after and global_round + 1 == stop_after:
            trainer.log('[INFO] controlled stop after round {}; PPO update remains pending'.format(stop_after))
            break

    if episode is not None:
        if len(transitions) != horizon:
            raise RuntimeError('Multi-episode collection did not finish its horizon')
        return policy, critic, optimizer

    if len(transitions) < horizon:
        for transition in transitions:
            event = transition['event']
            passive_faces = set(event['passive_faces'])
            record = {'round': transition['round'], 'segment_status': 'open',
                      'faces_before': transition['faces_before'], 'faces_after': transition['faces_after'],
                      'refinement_step': transition.get('refinement_step'),
                      'selection_seconds': transition.get('selection_seconds'),
                      'global_step': transition['global_step'], 'training_indices': transition['training_indices'],
                      'training_losses': transition.get('training_losses'),
                      'visible_face_ids': transition['visible'].tolist(), 'actions': transition['actions'].tolist(),
                      'probabilities': _json_values(transition['probabilities']),
                      'decision_mask': transition['decision_mask'].tolist(),
                      'decision_order': transition['decision_order'].tolist(), 'round_budget': transition['round_budget'],
                      'action_mode': transition.get('action_mode', 'bernoulli'), 'stop_event': transition.get('stop_event'),
                      'sampling_mode': transition.get('sampling_mode'),
                      'decision_log_probabilities': _json_values(transition['decision_log_probabilities']),
                      'remaining_budget': transition['remaining_budget'].tolist(),
                      'candidate_info': transition['candidate_info'],
                      'observation_graphs': transition.get('observation_graphs'),
                      'candidate_features': transition['features'].tolist(),
                      'vertex_mapping': transition['vertex_mapping'].tolist(),
                      'action_status': [event['request_status'].get(int(face), 'hold') for face in transition['visible']],
                      'passively_split': [int(face) in passive_faces for face in transition['visible']],
                      'event': event, 'parent_face_id': transition['parent_face_id'].tolist(),
                      'face_costs': transition['costs'].tolist(),
                      'reward_pixels': transition['reward_pixels'].tolist(),
                      'silhouette_pixels': transition['silhouette_pixels'].tolist(),
                      'rgb_before': _json_values(transition['rgb_before']), 'rgb_after': _json_values(transition['rgb_after']),
                      'sil_before': _json_values(transition['sil_before']), 'sil_after': _json_values(transition['sil_after']),
                      'grad_pixels': transition.get('grad_counts', np.zeros_like(transition['reward_pixels'])).tolist(),
                      'grad_before': _json_values(transition.get('grad_before', np.full_like(transition['rgb_before'], np.nan))),
                      'grad_after': _json_values(transition.get('grad_after', np.full_like(transition['rgb_after'], np.nan))),
                      'reward_component_reason_codes': {name: value['reason'].tolist() for name, value in transition.get('reward_components', {}).items()},
                      'reward_status_codes': transition.get('reward_status', np.where(np.isfinite(transition['reward']), 0, 1)).tolist(),
                      'local_reward': _json_values(transition['reward']), 'lineage_return': None,
                      'reward_distributions': reward_distributions(transition, weights),
                      'reward_groups': grouped_rewards(transition, weights),
                      'split_face_rewards': split_face_reward_records(transition),
                      'edge_outcomes': transition.get('edge_outcomes'),
                      'policy_loss': None, 'evaluation': transition['evaluation']}
            record.update(action_counts(transition))
            if transition.get('paired_reward_diagnostics') is not None:
                record['paired_reward_diagnostics'] = _json_reward_diagnostics(transition['paired_reward_diagnostics'])
            with open(os.path.join(opt.refine_experiment_output, 'round_{:04d}_pending.json'.format(transition['round'])), 'w') as output:
                json.dump(record, output, indent=2, allow_nan=False)
        with open(os.path.join(opt.refine_experiment_output, 'metadata.json'), 'w') as output:
            json.dump(dict(config, segment_status='open', segment_rounds=len(transitions), reward_transition=reward_transition,
                           ema_initialization=ema_initialization, ema_warmup=ema_warmup), output, indent=2)
        trainer.log('[INFO] open return segment: {}/{} rounds; resume trajectory.pt'.format(len(transitions), horizon))
        return

    returns, child_stats = lineage_returns(transitions, opt.refine_multiround_gamma, return_missing=True)
    ppo_metrics = None
    if ppo_enabled:
        from nerf.refinement_ppo import prepare_ppo_batch, ppo_update, paired_credit_breakdown
        ppo_start = time.perf_counter() if short_comparison else None
        batch, batch_stats = prepare_ppo_batch(policy, critic, transitions, returns)
        def audit_ppo_epoch(epoch, metrics):
            # Separate, write-once diagnostics: never alter resumable trajectory state.
            name = 'audit_ppo_update_{:04d}_epoch_{:04d}.pt'.format(len(ppo_history) + 1, epoch)
            with open(os.path.join(opt.refine_experiment_output, name), 'xb') as file:
                torch.save({'update': len(ppo_history) + 1, 'epoch': epoch,
                            'policy': policy.state_dict(),
                            'ppo_critic': critic.state_dict() if critic is not None else None,
                            'policy_optimizer': optimizer.state_dict(), 'metrics': metrics}, file)
        ppo_metrics = {'batch': batch_stats, 'epochs': ppo_update(policy, critic, optimizer, batch,
                       ppo_clip, ppo_epochs, ppo_value_coef, ppo_entropy_coef,
                       epoch_observer=audit_ppo_epoch if audit else None),
                       'credit_assignment': config['ppo']['credit']}
        for transition, item, values in zip(transitions, batch, returns):
            transition['ppo_decisions'] = [{key: step[key] for key in
                ('face', 'budget', 'old_logp', 'status', 'target', 'old_value', 'baseline', 'raw_advantage', 'advantage')}
                for step in item['steps']]
            if transition.get('paired_reward_diagnostics') is not None:
                for decision, step in zip(transition['ppo_decisions'], item['steps']):
                    decision['credit_breakdown'] = paired_credit_breakdown(transition, values, step)
        ppo_history.append(ppo_metrics)
        if short_comparison:
            ppo_metrics['update_seconds'] = time.perf_counter() - ppo_start
            ppo_metrics['batch_number'] = len(ppo_history)
            ppo_metrics['trajectory_rounds'] = [int(transition['round']) for transition in transitions]
        losses = [None] * len(transitions)
        advantage_stats = [batch_stats] * len(transitions)
        trainer.log('[INFO] PPO update: {}'.format(ppo_metrics))
    elif action_mode == 'categorical':
        losses, advantage_stats = categorical_policy_losses(policy, transitions, returns, advantage_baseline, advantage_scale, advantage_clip)
    else:
        losses, advantage_stats = face_policy_losses(policy, transitions, returns, advantage_baseline,
                                                     advantage_scale, advantage_clip, return_stats=True)
    valid_losses = [loss for loss in losses if loss is not None]
    if valid_losses and not ppo_enabled:
        optimizer.zero_grad()
        torch.stack(valid_losses).sum().backward()
        optimizer.step()
    for t, (transition, values, loss) in enumerate(zip(transitions, returns, losses)):
        event = transition['event']
        passive_faces = set(event['passive_faces'])
        transition['lineage_return'] = values
        transition['policy_loss'] = float(loss.detach()) if loss is not None else None
        transition['child_observation_stats'] = child_stats[t]
        transition['advantage_stats'] = advantage_stats[t]
        record = {'round': transition['round'], 'faces_before': transition['faces_before'],
                  'faces_after': transition['faces_after'], 'global_step': transition['global_step'],
                  'refinement_step': transition.get('refinement_step'),
                  'selection_seconds': transition.get('selection_seconds'),
                  'training_indices': transition['training_indices'], 'training_losses': transition.get('training_losses'), 'event': event,
                  'executed_edges': len(event['executed_edges']), 'added_faces': event['added_faces'],
                  'policy_loss': transition['policy_loss'],
                  'ppo_update': ppo_metrics,
                  'ppo_decisions': transition.get('ppo_decisions'),
                  'reward_distributions': reward_distributions(transition, weights, values),
                  'reward_groups': grouped_rewards(transition, weights, values),
                  'split_face_rewards': split_face_reward_records(transition),
                  'edge_outcomes': transition.get('edge_outcomes'),
                  'advantage_stats': advantage_stats[t],
                  'missing_descendants': None if child_stats[t] is None else {
                      'missing_child_counts': child_stats[t]['missing_child_counts'].tolist(),
                      'valid_child_counts': child_stats[t]['valid_child_counts'].tolist(),
                      'parents_with_missing_children': int(np.count_nonzero(child_stats[t]['missing_child_counts'])),
                      'valid_reward_without_valid_children': int(np.count_nonzero(
                          np.isfinite(transition['reward']) & (child_stats[t]['valid_child_counts'] == 0)))},
                  'segment_horizon': horizon,
                  'segment_start_round': transitions[0]['round'],
                  'segment_terminal_round': transitions[-1]['round'],
                  'parent_face_id': transition['parent_face_id'].tolist(),
                  'child_areas': transition['child_areas'].tolist(), 'evaluation': transition['evaluation'],
                  'visible_face_ids': transition['visible'].tolist(), 'actions': transition['actions'].tolist(),
                  'action_status': [event['request_status'].get(int(face), 'hold')
                                    for face in transition['visible']],
                  'passively_split': [int(face) in passive_faces for face in transition['visible']],
                  'probabilities': _json_values(transition['probabilities']),
                  'decision_mask': transition['decision_mask'].tolist(),
                  'decision_order': transition['decision_order'].tolist(), 'round_budget': transition['round_budget'],
                  'action_mode': transition.get('action_mode', 'bernoulli'), 'stop_event': transition.get('stop_event'),
                  'sampling_mode': transition.get('sampling_mode'),
                  'decision_log_probabilities': _json_values(transition['decision_log_probabilities']),
                  'remaining_budget': transition['remaining_budget'].tolist(),
                  'candidate_info': transition['candidate_info'],
                  'observation_graphs': transition.get('observation_graphs'),
                  'candidate_features': transition['features'].tolist(),
                  'vertex_mapping': transition['vertex_mapping'].tolist(),
                  'feature_scales': transition['feature_scales'].tolist(), 'face_costs': transition['costs'].tolist(),
                  'reward_pixels': transition['reward_pixels'].tolist(),
                  'silhouette_pixels': transition['silhouette_pixels'].tolist(),
                  'rgb_before': _json_values(transition['rgb_before']), 'rgb_after': _json_values(transition['rgb_after']),
                  'sil_before': _json_values(transition['sil_before']), 'sil_after': _json_values(transition['sil_after']),
                  'grad_pixels': transition.get('grad_counts', np.zeros_like(transition['reward_pixels'])).tolist(),
                  'grad_before': _json_values(transition.get('grad_before', np.full_like(transition['rgb_before'], np.nan))),
                  'grad_after': _json_values(transition.get('grad_after', np.full_like(transition['rgb_after'], np.nan))),
                  'reward_component_reason_codes': {name: value['reason'].tolist() for name, value in transition.get('reward_components', {}).items()},
                  'reward_status_codes': transition.get('reward_status', np.where(np.isfinite(transition['reward']), 0, 1)).tolist(),
                  'local_reward': _json_values(transition['reward']), 'lineage_return': _json_values(values)}
        record.update(action_counts(transition))
        if transition.get('paired_reward_diagnostics') is not None:
            record['paired_reward_diagnostics'] = _json_reward_diagnostics(transition['paired_reward_diagnostics'])
        with open(os.path.join(opt.refine_experiment_output, 'round_{:04d}.json'.format(transition['round'])), 'w') as output:
            json.dump(record, output, indent=2, allow_nan=False)
    snapshot(True)
    with open(os.path.join(opt.refine_experiment_output, 'metadata.json'), 'w') as output:
        json.dump(dict(config, segment_status='complete', ema_initialization=ema_initialization, ema_warmup=ema_warmup,
                       reward_transition=reward_transition,
                       segment_start_round=transitions[0]['round'],
                       segment_terminal_round=transitions[-1]['round']), output, indent=2, allow_nan=False)
    trainer.log('[INFO] multi-round trajectory saved to ' + opt.refine_experiment_output)
