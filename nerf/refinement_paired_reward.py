"""Attribution primitives for fixed-region, paired UV refinement rewards.

This module does not run either branch. All observations must be rendered on
identical training views; face IDs in `refined` index the child mesh.
"""
import numpy as np

VERSION = 'fixed_old_face_paired_rgb_detail_v1'


def isolation_fingerprints(trainer, policy, policy_optimizer, critic, generator, vertex_state):
    """Audit live states without modifying them; intentionally costly on GPU."""
    import random
    import torch
    from nerf.refinement_uv_evaluation import _live_state, _state_hash

    rng = {'python': random.getstate(), 'numpy': np.random.get_state(),
           'torch': torch.get_rng_state(),
           'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    live = _live_state(trainer)
    live.update(policy=policy.state_dict(), policy_optimizer=policy_optimizer.state_dict(),
                critic=critic.state_dict() if critic is not None else None,
                generator=generator.get_state(), random_state=rng, vertex_state=vertex_state)
    return {key: _state_hash(value) for key, value in live.items()}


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
    fixed_counts = {key: np.zeros(face_count, np.int64) for key in counts}
    fixed_sums = {key: np.zeros((3, face_count), np.float64) for key in counts}
    coverage = {key: np.zeros(face_count, np.int64) for key in
                ('old_pixels', 'control_changed_face', 'refined_changed_parent',
                 'control_uncovered', 'refined_uncovered', 'rgb_nonfinite', 'detail_missing',
                 'detail_missing_before', 'detail_missing_control', 'detail_missing_refined')}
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
        if np.any(baseline >= face_count) or np.any(new >= len(parents)):
            raise ValueError('Rendered face index outside branch topology')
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
        fixed_rgb = old_valid.copy()
        fixed_detail = old_valid.copy()
        for item in arrays:
            fixed_rgb &= np.isfinite(item['rgb'])
            fixed_detail &= item['detail_valid'] & np.isfinite(item['detail'])
        for key, mask in (('old_pixels', old_valid),
                          ('control_changed_face', old_valid & (baseline >= 0) & ~control_match),
                          ('refined_changed_parent', old_valid & child_valid & ~child_match),
                          ('control_uncovered', old_valid & (baseline < 0)),
                          ('refined_uncovered', old_valid & (new < 0)),
                          ('rgb_nonfinite', old_valid & ~fixed_rgb),
                          ('detail_missing', old_valid & ~fixed_detail),
                          ('detail_missing_before', old_valid & ~(first['detail_valid'] & np.isfinite(first['detail']))),
                          ('detail_missing_control', old_valid & ~(other['detail_valid'] & np.isfinite(other['detail']))),
                          ('detail_missing_refined', old_valid & ~(child['detail_valid'] & np.isfinite(child['detail'])))):
            coverage[key] += np.bincount(old[mask].astype(np.int64), minlength=face_count)
        for key, mask in (('rgb', fixed_rgb), ('detail', fixed_detail)):
            ids = old[mask].astype(np.int64)
            fixed_counts[key] += np.bincount(ids, minlength=face_count)
            for i, obs in enumerate(arrays):
                fixed_sums[key][i] += np.bincount(ids, weights=obs[key][mask], minlength=face_count)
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
    fixed = {'coverage': coverage, 'exclusions_overlap': True}
    for key in fixed_counts:
        means = np.full((3, face_count), np.nan)
        np.divide(fixed_sums[key], fixed_counts[key][None, :], out=means,
                  where=fixed_counts[key][None, :] > 0)
        fixed[key] = {'count': fixed_counts[key], 'before': means[0], 'control': means[1],
                      'refined': means[2], 'improvement': means[1] - means[2],
                      'missing': fixed_counts[key] == 0}
    result['fixed_old_pixel_region'] = fixed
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


def run_control(trainer, dataset, indices, seed, selection_views, reward_views, vertex_state, ema_beta, alternate, observe):
    """Run a disposable UV control with cloned training state and restored RNGs.

    The raster context is shared sequentially, not copied. A minimal disposable
    context, rather than a shallow Trainer copy, owns only cloned training
    objects. Trainer methods must not close over the live model. A copy failure
    aborts rather than falling back to live state.
    """
    import copy
    import random
    import time
    import types
    import torch
    from nerf.refinement_experiment import _train_branch
    from nerf.refinement_uv_alternation import train_uv_alternating

    random_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    started = time.perf_counter()
    device = trainer.device
    is_cuda = torch.device(device).type == 'cuda'
    if is_cuda:
        torch.cuda.synchronize(device)
        allocated_before = torch.cuda.memory_allocated(device)
        historical_peak = torch.cuda.max_memory_allocated(device)
    else:
        allocated_before = None
    try:
        for name in ('train_step', 'eval_step', 'post_train_step'):
            method = getattr(trainer, name)
            if getattr(method, '__self__', None) is not trainer or getattr(method.__func__, '__closure__', None):
                raise ValueError('Paired control requires trainer class-bound {} for isolation'.format(name))
        memo = {}
        context = getattr(trainer.model, 'glctx', None)
        if context is not None:
            memo[id(context)] = context
        model, optimizer, scheduler, scaler = copy.deepcopy(
            (trainer.model, trainer.optimizer, trainer.lr_scheduler, trainer.scaler), memo)
        # Do not copy Trainer: its destructor owns log_ptr, and other resources
        # such as writers, EMA and metrics must not be shared with this branch.
        # Only the fields used by the Stage 1 step/observation paths are copied.
        messages = []
        branch = types.SimpleNamespace(model=model, optimizer=optimizer, lr_scheduler=scheduler,
                                       scaler=scaler, device=trainer.device, global_step=trainer.global_step,
                                       log=lambda *args, **kwargs: messages.append(' '.join(map(str, args))))
        for name in ('train_step', 'eval_step', 'post_train_step'):
            setattr(branch, name, types.MethodType(getattr(trainer, name).__func__, branch))
        for name in ('criterion', 'criterion_lpips', 'stage1_depth_source'):
            if hasattr(trainer, name):
                setattr(branch, name, copy.deepcopy(getattr(trainer, name), memo))
        if getattr(scheduler, 'optimizer', None) is not optimizer:
            raise RuntimeError('Paired control scheduler does not reference its cloned optimizer')
        branch.opt = copy.deepcopy(trainer.opt)
        # Avoid an independently copied model option object.
        if hasattr(model, 'opt'):
            model.opt = branch.opt
        if {id(p) for g in optimizer.param_groups for p in g['params']} & {id(p) for p in trainer.model.parameters()}:
            raise RuntimeError('Paired control optimizer shares live parameters')
        local_vertex = {k: np.asarray(v).copy() for k, v in vertex_state.items()}
        if alternate:
            losses = train_uv_alternating(branch, dataset, indices, seed, True,
                                          selection_views, local_vertex, ema_beta)
        else:
            losses = _train_branch(branch, dataset, indices, seed, local_vertex, ema_beta, reset_optimizer=False)
        observations = observe(branch, dataset, reward_views)
        if is_cuda:
            torch.cuda.synchronize(device)
            peak = int(torch.cuda.max_memory_allocated(device))
            # Do not reset the process-wide high-water mark: that would alter
            # the live trainer's metrics. A new high-water mark identifies the
            # control peak; otherwise it cannot be measured from this counter.
            peak_extra = max(0, peak - allocated_before) if peak > historical_peak else None
        else:
            peak_extra = None
        return observations, {'seconds': time.perf_counter() - started,
                              'cuda_peak_extra_bytes': peak_extra,
                              'cuda_peak_definition': ('peak allocated bytes above pre-control allocation when it exceeds the '
                                                       'previous process high-water mark; otherwise unknown (null), including CPU'),
                              'training_losses': losses, 'messages': messages,
                              'training_indices': [int(value) for value in indices], 'training_seed': int(seed),
                              'selection_views': [int(value) for value in selection_views],
                              'reward_views': [int(value) for value in reward_views]}
    finally:
        random.setstate(random_state[0]); np.random.set_state(random_state[1]); torch.set_rng_state(random_state[2])
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
