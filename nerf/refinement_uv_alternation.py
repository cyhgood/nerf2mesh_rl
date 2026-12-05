"""Conservative local UV relaxation between appearance optimization phases."""
from contextlib import contextmanager
import copy
import time

import numpy as np
import torch

from nerf.refinement_candidates import visibility_counts
from nerf.refinement_experiment import _train_branch

UV_ALTERNATION_VERSION = 'local_symmetric_dirichlet_v1'


def _det(edges):
    return edges[..., 0, 0] * edges[..., 1, 1] - edges[..., 0, 1] * edges[..., 1, 0]


def _edges(points):
    return points[:, 1:] - points[:, :1]


def _pinned(geometry, corners, count):
    """Pin chart boundaries and all UV copies of any seam geometry vertex."""
    uv_ids, vertex_ids = corners.ravel(), geometry.ravel()
    mapping = np.unique(np.stack((uv_ids, vertex_ids), axis=1), axis=0)
    if len(np.unique(mapping[:, 0])) != len(mapping):
        raise ValueError('uv_corner_geometry_alias')
    g, copies = np.unique(mapping[:, 1], return_counts=True)
    pinned = np.ones(count, dtype=bool)
    pinned[uv_ids] = np.isin(vertex_ids, g[copies > 1])
    edges = np.sort(corners[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError('nonmanifold_uv_edge')
    pinned[unique[counts == 1].ravel()] = True
    return pinned


UV_MIN_ABS_DETERMINANT = 1e-12


def uv_feasible_step(uv, direction, faces, max_step):
    """Bound a ray by atlas edges and the first signed-area threshold crossing."""
    uv = np.asarray(uv, dtype=np.longdouble)
    direction = np.asarray(direction, dtype=np.longdouble)
    limits = np.full(uv.shape, np.inf, dtype=np.longdouble)
    np.divide(1 - uv, direction, out=limits, where=direction > 0)
    np.divide(-uv, direction, out=limits, where=direction < 0)
    index = np.unravel_index(np.argmin(limits), limits.shape)
    boundary = limits[index]

    e = _edges(uv[faces])
    d = _edges(direction[faces])
    det = _det(e)
    sign = np.sign(det)
    a = sign * _det(d)
    b = sign * (d[:, 0, 0] * e[:, 1, 1] + e[:, 0, 0] * d[:, 1, 1]
                - d[:, 0, 1] * e[:, 1, 0] - e[:, 0, 1] * d[:, 1, 0])
    c = np.abs(det) - UV_MIN_ABS_DETERMINANT
    roots = np.full(len(faces), np.inf, dtype=np.longdouble)
    linear = (a == 0) & (b < 0)
    roots[linear] = -c[linear] / b[linear]
    disc = b * b - 4 * a * c
    quadratic = (a != 0) & (disc >= 0)
    q = np.zeros_like(a)
    q[quadratic] = -.5 * (b[quadratic] + np.copysign(np.sqrt(disc[quadratic]), b[quadratic]))
    for numerator, denominator in ((q, a), (c, q)):
        candidate = np.full_like(a, np.inf)
        np.divide(numerator, denominator, out=candidate, where=quadratic & (denominator != 0))
        candidate[candidate <= 0] = np.inf
        roots = np.minimum(roots, candidate)
    face = int(np.argmin(roots))
    area_bound = roots[face]
    if boundary <= area_bound:
        bound, reason, item = boundary, 'atlas_boundary', {'vertex': int(index[0]), 'axis': int(index[1])}
    else:
        bound, reason, item = area_bound, 'triangle_area', {'face': face}
    details = {'atlas_boundary': {'upper_bound': float(boundary) if np.isfinite(boundary) else None,
                                   'vertex': int(index[0]), 'axis': int(index[1])},
               'triangle_area': {'upper_bound': float(area_bound) if np.isfinite(area_bound) else None,
                                 'face': face}}
    if not np.isfinite(bound):
        return {'reason': 'configured_step', 'upper_bound': None, 'initial_step': float(max_step), **details}
    return {'reason': reason if .99 * bound < max_step else 'configured_step', **item,
            'upper_bound': float(bound), 'initial_step': float(min(max_step, max(0., .99 * bound))),
            'safety_factor': .99, **details}


def uv_face_issues(det, reference_det=None):
    finite = np.isfinite(det)
    issues = {'nonfinite_uv_area': ~finite, 'degenerate_uv': finite & (det == 0),
              'uv_area_below_threshold': finite & (det != 0) & (np.abs(det) <= UV_MIN_ABS_DETERMINANT)}
    if reference_det is not None:
        issues['invalid_uv_reference_orientation'] = (~np.isfinite(reference_det) |
                                                       (np.abs(reference_det) <= UV_MIN_ABS_DETERMINANT))
        issues['flipped_uv'] = (finite & (np.abs(det) > UV_MIN_ABS_DETERMINANT) &
                                ~issues['invalid_uv_reference_orientation'] &
                                (np.sign(det) != np.sign(reference_det)))
    return issues


def uv_safety_reason(uv, faces, reference_det, pinned, reference_uv):
    """Check all UV faces, including positive-area overlap across charts."""
    if not np.isfinite(uv).all():
        return 'nonfinite_uv'
    if np.any((uv < 0) | (uv > 1)):
        return 'outside_atlas'
    if not np.array_equal(uv[pinned], reference_uv[pinned]):
        return 'moved_chart_boundary_or_seam'
    triangles = uv[faces]
    area = _det(_edges(triangles))
    for reason, mask in uv_face_issues(area, reference_det).items():
        if mask.any():
            return reason
    for _, _, overlap in uv_sat_batches(triangles):
        if np.any((overlap > UV_OVERLAP_TOLERANCE).all(axis=1)):
            return 'uv_triangle_overlap'
    return None


UV_OVERLAP_TOLERANCE = 8 * np.finfo(np.float64).eps


def uv_sat_batches(triangles, padding=0.):
    """Yield unordered candidate pairs and their six signed projection overlaps."""
    lower, upper = triangles.min(axis=1), triangles.max(axis=1)
    order = np.argsort(lower[:, 0], kind='stable')
    axes = np.roll(triangles, -1, axis=1) - triangles
    axes = np.stack((-axes[..., 1], axes[..., 0]), axis=-1)
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    ranked_min = lower[order, 0]
    for rank, left in enumerate(order):
        end = np.searchsorted(ranked_min, upper[left, 0] + padding, side='right' if padding else 'left')
        right = order[rank + 1:end]
        right = right[(lower[right, 1] < upper[left, 1] + padding) &
                      (upper[right, 1] > lower[left, 1] - padding)]
        if not len(right):
            continue
        pair_axes = np.concatenate((np.broadcast_to(axes[left], (len(right), 3, 2)), axes[right]), axis=1)
        a = np.einsum('pki,vi->pkv', pair_axes, triangles[left])
        b = np.einsum('pki,pvi->pkv', pair_axes, triangles[right])
        overlap = np.minimum(a.max(-1), b.max(-1)) - np.maximum(a.min(-1), b.min(-1))
        yield left, right, overlap


def _reference(vertices, faces, uv_det):
    edges = _edges(vertices[faces])
    length = torch.linalg.vector_norm(edges[:, 0], dim=1)
    cross = torch.linalg.vector_norm(torch.cross(edges[:, 0], edges[:, 1], dim=1), dim=1)
    if not torch.isfinite(edges).all() or (length <= 1e-12).any() or (cross <= 1e-12).any():
        raise ValueError('degenerate_geometry')
    x = (edges[:, 0] * edges[:, 1]).sum(1) / length
    # One global, fixed scale keeps dimensionless UVs and 3D lengths comparable.
    scale = (uv_det.abs().sum() / cross.sum()).sqrt()
    local = torch.stack((length, torch.zeros_like(length), x, cross / length), dim=1).reshape(-1, 2, 2)
    return torch.linalg.inv(local * scale), cross / cross.sum()


def relax_uv(model, observations, steps, lr, *, rgb_loss=None, distortion_weight=1., gradient_diagnostics=False, rgb_tolerance=None, fallback_ratio=None, solver='adam'):
    """Optimize only UV coordinates using frozen training-view RGB weights."""
    if solver not in ('adam', 'lbfgs') or (solver == 'lbfgs' and rgb_loss is not None):
        raise ValueError('L-BFGS supports the distortion-only objective')
    if rgb_tolerance is not None and (rgb_loss is None or not np.isfinite(rgb_tolerance) or rgb_tolerance < 0):
        raise ValueError('RGB tolerance requires an RGB objective and a finite nonnegative value')
    if fallback_ratio is not None and (rgb_tolerance is None or not np.isfinite(fallback_ratio) or fallback_ratio < 1):
        raise ValueError('RGB fallback requires an RGB tolerance and a finite distortion ratio at least 1')
    started = time.perf_counter()
    reference_uv = model.uv_vertices.detach().cpu().numpy().astype(np.float64)
    corners = model.uv_faces.detach().cpu().numpy()
    geometry = model.triangles.detach().cpu().numpy()
    rows = []
    for faces, losses, *_ in observations:
        valid_pixels = (faces >= 0) & (faces < len(geometry)) & np.isfinite(losses)
        rows.append((faces[valid_pixels], losses[valid_pixels]))
    sums, pixels, _ = visibility_counts(rows, len(geometry))
    valid = (pixels > 0) & np.isfinite(sums)
    means = np.divide(sums, pixels, out=np.zeros_like(sums), where=valid)
    positive = means[valid & (means > 0)]
    scale = float(np.median(positive)) if len(positive) else 1.
    weights = 1 + np.where(valid, np.clip(means / max(scale, 1e-12), 0, 4), 0)
    record = {
        'version': UV_ALTERNATION_VERSION, 'solver': solver, 'objective_mode': 'rgb_distortion' if rgb_loss else 'distortion',
        'distortion_weight': distortion_weight, 'rgb_nonincrease_tolerance': rgb_tolerance,
        'fallback_distortion_max_ratio': fallback_ratio, 'fallback_attempted': 0, 'fallback_accepted': 0,
        'fallback_rejected': 0, 'attempt_losses': [], 'attempted': 0, 'accepted': 0, 'rejected': 0, 'reasons': {},
        'weight_source': 'training selection views, current render mean per-face RGB SmoothL1; 1 + clip(error / positive median, 0, 4)',
        'energy': 'sum normalized 3D area times weight times (||J||_F^2 + ||J^-1||_F^2)',
        'valid_pixels': int(pixels[valid].sum()), 'observed_faces': int(valid.sum()),
        'zero_error_faces': int((valid & (means == 0)).sum()), 'missing_faces': int((~valid).sum()),
        'error_scale': scale, 'energy_before': None, 'energy_after': None,
    }
    try:
        pinned = _pinned(geometry, corners, len(reference_uv))
        ref_det = _det(_edges(reference_uv[corners]))
        reason = uv_safety_reason(reference_uv, corners, ref_det, pinned, reference_uv)
        if reason:
            raise ValueError(reason)
        vertices = (model.vertices + model.vertices_offsets).detach().double()
        param = torch.nn.Parameter(model.uv_vertices.detach().clone())
        fixed = torch.as_tensor(pinned, device=param.device)
        faces = model.uv_faces.long()
        inv, area = _reference(vertices, model.triangles.long(), torch.as_tensor(ref_det, device=param.device))
    except ValueError as error:
        record['skipped'] = str(error)
        record['seconds'] = time.perf_counter() - started
        return record
    if pinned.all():
        record['skipped'] = 'no_unpinned_uv_vertices'
        record['seconds'] = time.perf_counter() - started
        return record
    weight = area * torch.as_tensor(weights, device=param.device)
    if solver == 'lbfgs':
        record['history_scope'] = 'one UV phase only; reset on next round or replay after interruption'
        record['failed_search_behavior'] = ('restore pre-search UV and retain prior accepted steps; '
                                            'continue atlas-only training and compute reward')

    optimizer = torch.optim.Adam([param], lr=lr)

    def losses():
        jacobian = inv @ _edges(param.double()[faces])
        distortion = (weight * jacobian.square().sum((1, 2)) *
                      (1 + _det(jacobian).square().reciprocal())).sum()
        rgb = rgb_loss(param) if rgb_loss else None
        weighted = distortion_weight * distortion
        return rgb, distortion, weighted, weighted + rgb if rgb is not None else weighted

    def numbers(terms):
        keys = ('rgb', 'distortion', 'weighted_distortion', 'objective')
        values = [float(term.detach()) if term is not None else None for term in terms]
        return {key: value if value is not None and np.isfinite(value) else None
                for key, value in zip(keys, values)}

    with torch.no_grad():
        initial = numbers(losses())
    record['loss_before'] = initial
    record['energy_before'] = initial['distortion']
    current = initial
    history = []
    if solver == 'lbfgs':
        record['line_search'] = []
        record['feasibility'] = 'candidate endpoints only; no continuous collision guarantee'
    for _ in range(steps):
        if solver == 'lbfgs':
            record['attempted'] += 1
            before = param.detach().clone()
            state = copy.deepcopy(history)
            terms = losses()
            gradient = torch.autograd.grad(terms[-1], param)[0].detach()
            gradient[fixed] = 0
            if not torch.isfinite(gradient).all() or not torch.isfinite(terms[-1]):
                record['rejected'] += 1
                record['reasons']['nonfinite_energy_or_gradient'] = 1
                break
            q = gradient.clone()
            scalars = []
            for delta, change, rho in reversed(history):
                alpha = rho * (delta * q).sum()
                scalars.append(alpha)
                q -= alpha * change
            if history:
                delta, change, _ = history[-1]
                q *= (delta * change).sum() / (change * change).sum()
            for (delta, change, rho), alpha in zip(history, reversed(scalars)):
                q += delta * (alpha - rho * (change * q).sum())
            direction = -q
            slope = float((gradient * direction).sum())
            if not np.isfinite(slope) or slope >= 0:
                record['rejected'] += 1
                record['reasons']['non_descent_direction'] = 1
                break
            search = {'initial_energy': current['objective'], 'directional_derivative': slope, 'candidates': []}
            search['feasible_step'] = uv_feasible_step(before.cpu().numpy(), direction.cpu().numpy(), corners, lr)
            record['line_search'].append(search)
            accepted = False
            for backtrack in range(12):
                step_size = search['feasible_step']['initial_step'] * (.5 ** backtrack)
                with torch.no_grad():
                    param.copy_(before + step_size * direction)
                    param[fixed] = before[fixed]
                    candidate = param.detach().cpu().numpy().astype(np.float64)
                    reason = ('no_uv_coordinate_change' if torch.equal(param, before) else
                              uv_safety_reason(candidate, corners, ref_det, pinned, reference_uv))
                    trial = None if reason else numbers(losses())
                    if reason is None and (trial['objective'] is None or
                                           trial['objective'] > current['objective'] + 1e-4 * step_size * slope):
                        reason = 'nonfinite_or_armijo'
                search['candidates'].append({'step_size': step_size, 'energy': trial['objective'] if trial else None,
                                             'reason': reason})
                if reason is None:
                    accepted = True
                    break
            if not accepted:
                with torch.no_grad():
                    param.copy_(before)
                history = state
                record['rejected'] += 1
                record['reasons']['no_acceptable_step'] = 1
                break
            updated = losses()
            new_gradient = torch.autograd.grad(updated[-1], param)[0].detach()
            new_gradient[fixed] = 0
            delta, change = param.detach() - before, new_gradient - gradient
            curvature = (delta * change).sum()
            if torch.isfinite(curvature) and curvature > 1e-12:
                history.append((delta.clone(), change.clone(), 1. / curvature))
                history = history[-10:]
            current = numbers(updated)
            record['accepted'] += 1
            continue
        record['attempted'] += 1
        before = param.detach().clone()
        state = copy.deepcopy(optimizer.state_dict())
        optimizer.zero_grad()
        attempt = {'before': current, 'candidate': None, 'rgb_gradient_max_abs': None}
        record['attempt_losses'].append(attempt)
        reason = None
        try:
            terms = losses()
            if current['objective'] is None:
                reason = 'nonfinite_initial_objective'
            elif rgb_loss:
                rgb = terms[0]
                gradient = torch.autograd.grad(rgb, param, retain_graph=True, allow_unused=True)[0] if rgb.requires_grad else None
                if gradient is None:
                    reason = 'rgb_uv_gradient_disconnected'
                elif not torch.isfinite(gradient[~fixed]).all():
                    reason = 'nonfinite_rgb_uv_gradient'
                else:
                    attempt['rgb_gradient_max_abs'] = gradient[~fixed].abs().max().item()
                    if attempt['rgb_gradient_max_abs'] == 0:
                        reason = 'zero_rgb_uv_gradient'
            if gradient_diagnostics and rgb_loss and gradient is not None:
                dist_gradient = torch.autograd.grad(terms[2], param, retain_graph=True, allow_unused=True)[0]
                if dist_gradient is not None:
                    g_rgb = gradient.detach()[~fixed].double()
                    g_dist = dist_gradient.detach()[~fixed].double()
                    finite = bool(torch.isfinite(g_rgb).all() and torch.isfinite(g_dist).all())
                    rgb_norm = float(torch.linalg.vector_norm(g_rgb)) if finite else None
                    dist_norm = float(torch.linalg.vector_norm(g_dist)) if finite else None
                    cosine = float((g_rgb * g_dist).sum() / (rgb_norm * dist_norm)) if finite and rgb_norm and dist_norm else None
                    attempt['gradient_diagnostics'] = {
                        'movable_vertices': int((~fixed).sum()), 'finite': finite,
                        'rgb_nonzero_values': int(torch.count_nonzero(g_rgb)),
                        'distortion_nonzero_values': int(torch.count_nonzero(g_dist)),
                        'rgb_l2': rgb_norm, 'weighted_distortion_l2': dist_norm,
                        'distortion_over_rgb_norm': dist_norm / rgb_norm if finite and rgb_norm else None,
                        'cosine': cosine, 'rgb_dot_accepted_displacement': None,
                        'distortion_dot_accepted_displacement': None,
                    }
            if reason is None:
                terms[-1].backward()
                with torch.no_grad():
                    param.grad[fixed] = 0
                    optimizer.step()
                    param[fixed] = before[fixed]
                    candidate = param.detach().cpu().numpy().astype(np.float64)
                    reason = ('no_uv_coordinate_change' if torch.equal(param, before) else
                              uv_safety_reason(candidate, corners, ref_det, pinned, reference_uv))
                    if reason is None:
                        attempt['candidate'] = numbers(losses())
                        updated = attempt['candidate']['objective']
                        if updated is None or updated > current['objective']:
                            reason = 'nonfinite_or_increased_objective'
                        elif rgb_tolerance is not None:
                            candidate_rgb, old_rgb = attempt['candidate']['rgb'], current['rgb']
                            if candidate_rgb is None or old_rgb is None:
                                reason = 'nonfinite_rgb_loss'
                            elif candidate_rgb > old_rgb + rgb_tolerance:
                                reason = 'rgb_loss_increased'
        except RuntimeError as error:
            if not rgb_loss:
                raise
            reason = 'rgb_uv_runtime_error'
            attempt['error'] = str(error)
        attempt['rejection_reason'] = reason
        if reason:
            with torch.no_grad():
                param.copy_(before)
            optimizer.load_state_dict(state)
            record['rejected'] += 1
            record['reasons'][reason] = record['reasons'].get(reason, 0) + 1
            if reason != 'rgb_loss_increased' or fallback_ratio is None:
                break
            record['fallback_attempted'] += 1
            fallback = {'before': current, 'candidate': None, 'rejection_reason': None,
                        'distortion_limit': initial['distortion'] * fallback_ratio}
            attempt['fallback'] = fallback
            direction = gradient.detach().clone()
            direction[fixed] = 0
            norm = torch.linalg.vector_norm(direction[~fixed])
            fallback_reason = None
            try:
                if not torch.isfinite(norm) or norm <= 0:
                    fallback_reason = 'nonfinite_or_zero_rgb_direction'
                else:
                    with torch.no_grad():
                        param.copy_(before - lr * direction / norm)
                        candidate = param.detach().cpu().numpy().astype(np.float64)
                        fallback_reason = ('no_uv_coordinate_change' if torch.equal(param, before) else
                                           uv_safety_reason(candidate, corners, ref_det, pinned, reference_uv))
                        if fallback_reason is None:
                            fallback['candidate'] = numbers(losses())
                            values = fallback['candidate']
                            if values['rgb'] is None or values['distortion'] is None or values['objective'] is None:
                                fallback_reason = 'nonfinite_fallback_loss'
                            elif values['rgb'] >= current['rgb']:
                                fallback_reason = 'fallback_rgb_not_decreased'
                            elif values['distortion'] > fallback['distortion_limit']:
                                fallback_reason = 'fallback_distortion_limit'
            except RuntimeError as error:
                fallback_reason = 'fallback_runtime_error'
                fallback['error'] = str(error)
            fallback['rejection_reason'] = fallback_reason
            if fallback_reason:
                with torch.no_grad():
                    param.copy_(before)
                optimizer.load_state_dict(state)
                record['fallback_rejected'] += 1
                record['reasons'][fallback_reason] = record['reasons'].get(fallback_reason, 0) + 1
                break
            fallback_delta = param.detach() - before
            fallback['uv_displacement'] = {'changed_vertices': int(torch.count_nonzero(fallback_delta.norm(dim=1))),
                                           'max': float(fallback_delta.norm(dim=1).max())}
            record['fallback_accepted'] += 1
            current = fallback['candidate']
            continue
        if 'gradient_diagnostics' in attempt:
            delta = (param.detach() - before)[~fixed].double()
            if attempt['gradient_diagnostics']['finite']:
                attempt['gradient_diagnostics']['rgb_dot_accepted_displacement'] = float((g_rgb * delta).sum())
                attempt['gradient_diagnostics']['distortion_dot_accepted_displacement'] = float((g_dist * delta).sum())
        current = attempt['candidate']
        record['accepted'] += 1
    if solver == 'lbfgs' and record['accepted'] == 0:
        with torch.no_grad():
            param.copy_(torch.as_tensor(reference_uv, device=param.device, dtype=param.dtype))
        current = initial
        record['stage_status'] = 'no_accepted_update'
    elif solver == 'lbfgs':
        record['stage_status'] = 'updated'
    model.uv_vertices = param.detach()
    displacement = np.linalg.norm(model.uv_vertices.cpu().numpy() - reference_uv, axis=1)
    record['uv_displacement'] = {'changed_vertices': int(np.count_nonzero(displacement)),
                                 'max': float(displacement.max()), 'mean_movable': float(displacement[~pinned].mean())}
    record['loss_after'] = current
    record['energy_after'] = current['distortion']
    record['seconds'] = time.perf_counter() - started
    return record


@contextmanager
def _freeze(parameters):
    flags = [parameter.requires_grad for parameter in parameters]
    for parameter in parameters:
        parameter.grad = None
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, trainable in zip(parameters, flags):
            parameter.requires_grad_(trainable)


def _rgb_objective(trainer, dataset, views):
    if not views:
        raise ValueError('RGB-driven UV requires training selection views')
    model = trainer.model

    def loss(uv):
        original = model.uv_vertices
        # Use a plain differentiable tensor so nn.Module never registers it
        # as a model parameter or inserts it into the mesh optimizer.
        model.uv_vertices = uv.view_as(uv)
        try:
            sums, count = [], 0
            for view in views:
                data = dataset.collate([view])
                data['images'] = data['images'].reshape(data['H'], data['W'], -1).clone()
                prediction, _, target, _ = trainer.eval_step(data)
                errors = torch.nn.functional.smooth_l1_loss(prediction.float(), target.float(), reduction='none')
                sums.append(errors.sum())
                count += errors.numel()
            return torch.stack(sums).sum() / count
        finally:
            model.uv_vertices = original

    return loss


def train_uv_alternating(trainer, dataset, indices, seed, enabled, views, vertex_state, ema_beta, *, objective=None, rgb_tolerance=None, fallback_ratio=None, solver=None):
    """Matched geometry and appearance phases, with optional UV-only work."""
    from nerf.refinement_multiround import _observe_silhouette

    pre = trainer.opt.refine_uv_pre_steps
    if not 0 < pre < len(indices):
        raise ValueError('UV alternation requires positive geometry/atlas and atlas-only steps')
    model = trainer.model
    atlas = {id(p) for p in model.uv_appearance.parameters()}
    excluded = [p for group in trainer.optimizer.param_groups for p in group['params']
                if id(p) not in atlas and p is not model.vertices_offsets]
    with _freeze(excluded):
        first = _train_branch(trainer, dataset, indices[:pre], seed, vertex_state, ema_beta, reset_optimizer=False)
    uv_record = None
    if enabled:
        uv_started = time.perf_counter()
        observations = _observe_silhouette(trainer, dataset, views, training_dataset=True)
        objective = objective or getattr(trainer.opt, 'refine_uv_objective', 'distortion')
        if objective == 'rgb_distortion':
            def fixed_state():
                return (model.vertices, model.vertices_offsets, model.triangles, model.uv_faces,
                        *model.uv_appearance.parameters())

            before = [tensor.detach().clone() for tensor in fixed_state()]
            with _freeze(list(model.parameters())):
                try:
                    uv_record = relax_uv(model, observations, trainer.opt.refine_uv_alternate_steps,
                                         trainer.opt.refine_uv_alternate_lr,
                                         rgb_loss=_rgb_objective(trainer, dataset, views),
                                         distortion_weight=trainer.opt.refine_uv_distortion_weight,
                                         gradient_diagnostics=getattr(trainer.opt, 'refine_uv_gradient_diagnostics', False),
                                         rgb_tolerance=(rgb_tolerance if rgb_tolerance is not None else
                                                        getattr(trainer.opt, 'refine_uv_rgb_tolerance', 0.)
                                                        if getattr(trainer.opt, 'refine_uv_rgb_nonincrease', False) and
                                                        not getattr(trainer.opt, 'refine_uv_rgb_compare', False) else None),
                                         fallback_ratio=(fallback_ratio if fallback_ratio is not None else
                                                         getattr(trainer.opt, 'refine_uv_fallback_distortion_max_ratio', 1.01)
                                                         if getattr(trainer.opt, 'refine_uv_rgb_fallback', False) and
                                                         not getattr(trainer.opt, 'refine_uv_rgb_compare', False) else None))
                except RuntimeError as error:
                    uv_record = {'objective_mode': objective, 'attempted': 0, 'accepted': 0, 'rejected': 0,
                                 'reasons': {}, 'skipped': 'rgb_uv_runtime_error', 'error': str(error),
                                 'seconds': time.perf_counter() - uv_started}
            if not all(torch.equal(tensor, saved) for tensor, saved in zip(fixed_state(), before)):
                raise RuntimeError('RGB-driven UV changed fixed geometry, UV indices or atlas tensors')
            uv_record['fixed_parameters_unchanged'] = True
            uv_record['rgb_definition'] = 'white-composited full-image RGB SmoothL1 beta=1, pixel-weighted over training selection views'
        else:
            fixed = [model.vertices, model.vertices_offsets, model.triangles, model.uv_faces,
                     *model.uv_appearance.parameters()]
            fixed_before = [value.detach().clone() for value in fixed]
            uv_record = relax_uv(model, observations, trainer.opt.refine_uv_alternate_steps,
                                 trainer.opt.refine_uv_alternate_lr,
                                 solver=solver or getattr(trainer.opt, 'refine_uv_solver', 'adam'))
            if not all(torch.equal(value, saved) for value, saved in zip(fixed, fixed_before)):
                raise RuntimeError('UV solver changed fixed geometry, topology or atlas tensors')
            uv_record['fixed_parameters_unchanged'] = True
        uv_record['training_views'] = list(views)
        uv_record['stage_seconds'] = time.perf_counter() - uv_started
        uv_record['optimizer'] = ('fresh local L-BFGS history; rejected candidates restore UV; stage ends before checkpoint'
                                  if uv_record.get('solver') == 'lbfgs' else
                                  'fresh local Adam; rejected step restores moments; stage ends before checkpoint')

    with _freeze([model.vertices_offsets, *excluded]):
        last = _train_branch(trainer, dataset, indices[pre:], (seed + 1) % 2**32, reset_optimizer=False)
    return {'geometry_atlas': first, 'atlas_only': last, 'uv': uv_record}
