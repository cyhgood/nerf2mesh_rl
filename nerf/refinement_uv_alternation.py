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


def relax_uv(model, observations, steps, lr):
    """Optimize only UV coordinates using frozen training-view RGB weights."""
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
        'version': UV_ALTERNATION_VERSION, 'attempted': 0, 'accepted': 0, 'rejected': 0, 'reasons': {},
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
    optimizer = torch.optim.Adam([param], lr=lr)

    def energy():
        jacobian = inv @ _edges(param.double()[faces])
        return (weight * jacobian.square().sum((1, 2)) * (1 + _det(jacobian).square().reciprocal())).sum()

    value = float(energy().detach())
    record['energy_before'] = value if np.isfinite(value) else None
    for _ in range(steps):
        record['attempted'] += 1
        before = param.detach().clone()
        state = copy.deepcopy(optimizer.state_dict())
        optimizer.zero_grad()
        energy().backward()
        with torch.no_grad():
            param.grad[fixed] = 0
            optimizer.step()
            param[fixed] = before[fixed]
            candidate = param.detach().cpu().numpy().astype(np.float64)
            reason = ('no_uv_coordinate_change' if torch.equal(param, before) else
                      uv_safety_reason(candidate, corners, ref_det, pinned, reference_uv))
            if reason is None:
                updated = float(energy())
                if not np.isfinite(updated) or updated > value:
                    reason = 'nonfinite_or_increased_energy'
            if reason:
                param.copy_(before)
                optimizer.load_state_dict(state)
                record['rejected'] += 1
                record['reasons'][reason] = record['reasons'].get(reason, 0) + 1
                # Restored Adam would propose the same rejected step.
                break
            value = updated
            record['accepted'] += 1
    model.uv_vertices = param.detach()
    record['energy_after'] = value if np.isfinite(value) else None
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


def train_uv_alternating(trainer, dataset, indices, seed, enabled, views, vertex_state, ema_beta):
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
        uv_record = relax_uv(trainer.model, observations, trainer.opt.refine_uv_alternate_steps,
                             trainer.opt.refine_uv_alternate_lr)
        uv_record['training_views'] = list(views)
        uv_record['stage_seconds'] = time.perf_counter() - uv_started
        uv_record['optimizer'] = 'fresh local Adam; rejected step restores moments; stage ends before checkpoint'

    with _freeze([model.vertices_offsets, *excluded]):
        last = _train_branch(trainer, dataset, indices[pre:], (seed + 1) % 2**32, reset_optimizer=False)
    return {'geometry_atlas': first, 'atlas_only': last, 'uv': uv_record}
