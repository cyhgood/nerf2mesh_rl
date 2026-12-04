"""Attribution primitives for fixed-region, paired UV refinement rewards.

This module does not run either branch. All observations must be rendered on
identical training views; face IDs in `refined` index the child mesh.
"""
import numpy as np

VERSION = 'fixed_old_face_paired_rgb_detail_v1'


def face_roles(event, face_count):
    """Return independent flags: a budget-rejected request can also be passive."""
    active = np.zeros(face_count, dtype=bool)
    passive = np.zeros(face_count, dtype=bool)
    budget_rejected = np.zeros(face_count, dtype=bool)
    budget_not_considered = np.zeros(face_count, dtype=bool)
    def index(face):
        face = int(face)
        if face < 0 or face >= face_count:
            raise ValueError('Event face outside pre-refinement mesh')
        return face
    for edge in event['edge_events']:
        active[index(edge['requester_face'])] = True
    for face in event['passive_faces']:
        passive[index(face)] = True
    for face, status in event['request_status'].items():
        if status == 'budget':
            budget_rejected[index(face)] = True
        elif status == 'budget_not_considered':
            budget_not_considered[index(face)] = True
    return {'active': active, 'passive': passive, 'unsplit': ~(active | passive),
            'budget_rejected': budget_rejected, 'budget_not_considered': budget_not_considered}


def compare_fixed_regions(before, control, refined, parents, face_count):
    """Compare matching valid pixels on the same pre-refinement face.

    Each view is a mapping with flat `face`, `rgb`, `detail` and `detail_valid`
    arrays. The target and rendering conventions must already match. A pixel
    contributes only if the control still sees the old face and the refined
    view sees one of its children. RGB and detail have separate valid masks;
    detail additionally requires a valid center in all three renders.
    """
    if not (len(before) == len(control) == len(refined)):
        raise ValueError('Paired observations must contain the same views')
    parents = np.asarray(parents, dtype=np.int64)
    if parents.ndim != 1 or np.any(parents < 0) or np.any(parents >= face_count):
        raise ValueError('Invalid child to old-face mapping')
    counts = {key: np.zeros(face_count, np.int64) for key in ('rgb', 'detail')}
    sums = {key: np.zeros((2, face_count), np.float64) for key in counts}
    exclusions = {'pixels': 0, 'invalid_old_face': 0, 'control_owner_mismatch': 0,
                  'refined_parent_mismatch': 0, 'rgb_nonfinite': 0,
                  'detail_missing_or_nonfinite': 0}
    for first, other, child in zip(before, control, refined):
        observations = [first, other, child]
        arrays = []
        for item in observations:
            if not all(k in item for k in ('face', 'rgb', 'detail', 'detail_valid')):
                raise ValueError('Missing fixed-region observation fields')
            values = {k: np.asarray(item[k]) for k in ('face', 'rgb', 'detail', 'detail_valid')}
            if values['face'].ndim != 1 or any(v.shape != values['face'].shape for v in values.values()):
                raise ValueError('Fixed-region observation arrays must be flat and aligned')
            if values['face'].dtype.kind not in 'iu':
                raise ValueError('Face IDs must be integers')
            if values['detail_valid'].dtype.kind != 'b':
                raise ValueError('Detail validity must be boolean')
            arrays.append(values)
        if any(len(x['face']) != len(arrays[0]['face']) for x in arrays):
            raise ValueError('Paired images do not have matching pixel counts')
        first, other, child = arrays
        old, baseline, new = first['face'], other['face'], child['face']
        old_valid = (old >= 0) & (old < face_count)
        control_match = baseline == old
        child_valid = (new >= 0) & (new < len(parents))
        child_parent = np.full(new.shape, -1, dtype=np.int64)
        child_parent[child_valid] = parents[new[child_valid]]
        child_match = child_valid & (child_parent == old)
        common = old_valid & control_match & child_match
        rgb_valid = common & np.isfinite(first['rgb']) & np.isfinite(other['rgb']) & np.isfinite(child['rgb'])
        detail_valid = common.copy()
        for item in arrays:
            detail_valid &= item['detail_valid'].astype(bool) & np.isfinite(item['detail'])
        exclusions['pixels'] += len(old)
        exclusions['invalid_old_face'] += int((~old_valid).sum())
        exclusions['control_owner_mismatch'] += int((old_valid & ~control_match).sum())
        exclusions['refined_parent_mismatch'] += int((old_valid & ~child_match).sum())
        exclusions['rgb_nonfinite'] += int((common & ~rgb_valid).sum())
        exclusions['detail_missing_or_nonfinite'] += int((common & ~detail_valid).sum())
        for key, valid in (('rgb', rgb_valid), ('detail', detail_valid)):
            ids = old[valid].astype(np.int64)
            counts[key] += np.bincount(ids, minlength=face_count)
            for i, obs in enumerate((other, child)):
                sums[key][i] += np.bincount(ids, weights=obs[key][valid], minlength=face_count)
    result = {'version': VERSION, 'exclusions': exclusions,
              'exclusion_counts_overlap': True}
    for key in counts:
        means = np.full((2, face_count), np.nan)
        np.divide(sums[key], counts[key][None, :], out=means, where=counts[key][None, :] > 0)
        result[key] = {'count': counts[key], 'control': means[0], 'refined': means[1],
                       'improvement': means[0] - means[1], 'missing': counts[key] == 0}
    return result


def paired_reward(regions, costs, rgb_weight, detail_weight, cost_weight):
    """Use a single paired reward, preserving missing components explicitly."""
    costs = np.asarray(costs, dtype=np.float64)
    weights = np.asarray([rgb_weight, detail_weight, cost_weight], dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Reward weights must be finite and nonnegative')
    if costs.ndim != 1 or not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError('Invalid face costs')
    result = np.zeros(len(costs), dtype=np.float64)
    observed = np.zeros(len(costs), dtype=bool)
    components = {}
    for name, weight in (('rgb', rgb_weight), ('detail', detail_weight)):
        row = regions[name]
        raw = np.asarray(row['improvement'], dtype=np.float64)
        valid = ~np.asarray(row['missing'], dtype=bool) & np.isfinite(raw)
        if raw.shape != costs.shape or valid.shape != costs.shape:
            raise ValueError('Reward component and costs have different face counts')
        weighted = raw * weight
        result += np.where(valid, weighted, 0.)
        observed |= valid & (weight > 0)
        components[name] = {'valid': valid, 'raw': raw, 'weighted': weighted}
    components['face_cost'] = {'valid': np.ones(len(costs), dtype=bool),
                               'raw': costs.copy(), 'weighted': -cost_weight * costs}
    result -= cost_weight * costs
    return np.where(observed, result, np.nan), components
