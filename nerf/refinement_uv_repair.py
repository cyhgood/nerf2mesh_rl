"""Repair a restored UV bootstrap without changing its geometry."""
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from nerf.refinement_uv_alternation import (
    UV_MIN_ABS_DETERMINANT, _pinned, uv_face_issues, uv_safety_reason,
)
from nerf.uv_refinement import UVAppearance, unwrap_initial_uv, validate_uv_optimizer


class UVRepairError(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def _signed_uv_det(uv, corners):
    tri = np.asarray(uv, dtype=np.float64)[corners]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _surface_areas(vertices, geometry):
    tri = np.asarray(vertices, dtype=np.float64)[geometry]
    return np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2


def layout_diagnostics(world, geometry, uv, corners, resolution, reference_det=None):
    signed = _signed_uv_det(uv, corners)
    areas_3d = _surface_areas(world, geometry)
    diagnostics = {}
    for reason, mask in uv_face_issues(signed, reference_det).items():
        ids = np.flatnonzero(mask)
        if not len(ids):
            continue
        diagnostics[reason] = {
            'count': len(ids),
            'examples': [{'face_id': int(i), 'geometry_vertex_indices': geometry[i].tolist(),
                          'uv_corner_indices': corners[i].tolist(),
                          'uv_coordinates': uv[corners[i]].tolist(),
                          'signed_uv_area': float(signed[i] / 2) if np.isfinite(signed[i]) else None,
                          'signed_texel_area': float(signed[i] * resolution**2 / 2) if np.isfinite(signed[i]) else None,
                          'reference_signed_uv_area': float(reference_det[i] / 2)
                          if reference_det is not None and np.isfinite(reference_det[i]) else None,
                          'area_3d': float(areas_3d[i])} for i in ids[:8]],
        }
    return diagnostics


def layout_issue(geometry, uv, corners):
    try:
        _pinned(geometry, corners, len(uv))
    except ValueError as error:
        return str(error)
    signed = _signed_uv_det(uv, corners)
    coords = uv.astype(np.float64, copy=False)
    # A new parameterization has no previous UV orientation to preserve.
    issue = uv_safety_reason(coords, corners, None, np.zeros(len(uv), dtype=bool), coords)
    if issue:
        return issue
    # A chart may be mirrored as a unit. Along a shared index edge, its two
    # oriented face interiors must nevertheless be on opposite sides.
    directed = corners[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    edges = np.sort(directed, axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    ranked = edges[order]
    ends = np.r_[0, np.flatnonzero(np.any(ranked[1:] != ranked[:-1], axis=1)) + 1, len(edges)]
    starts = ends[:-1][np.diff(ends) == 2]
    side = np.repeat(np.sign(signed), 3) * np.where(directed[:, 0] < directed[:, 1], 1, -1)
    if np.any(side[order[starts]] == side[order[starts + 1]]):
        return 'inconsistent_shared_edge_orientation'
    return None



@torch.no_grad()
def rebake_uv_appearance(model, uv, corners):
    import nvdiffrast.torch as dr
    from scipy.ndimage import distance_transform_edt

    source = model.uv_appearance
    h, w = source.base_logits.shape[-2:]
    vt = torch.as_tensor(uv, device=model.vertices.device, dtype=torch.float32)
    ft = torch.as_tensor(corners, device=vt.device, dtype=torch.int32).contiguous()
    clip = torch.cat((2 * vt - 1, torch.zeros_like(vt[:, :1]), torch.ones_like(vt[:, :1])), dim=1)
    raster, _ = dr.rasterize(model.glctx, clip.unsqueeze(0), ft, (h, w))
    mask = raster[0, ..., 3] > 0
    if not mask.any():
        raise ValueError('Repaired atlas did not rasterize any texels')
    lookup, _ = dr.interpolate(model.uv_vertices.unsqueeze(0), raster, model.uv_faces.int().contiguous())
    grid = (lookup * 2 - 1).clamp(-1, 1)
    new = UVAppearance(h, w).to(device=vt.device, dtype=source.base_logits.dtype)
    mask_np = mask.cpu().numpy()
    nearest = distance_transform_edt(~mask_np, return_distances=False, return_indices=True)
    for name in ('base_logits', 'direction_coefficients'):
        original = getattr(source, name)
        baked = F.grid_sample(original, grid.to(original.dtype), mode='bilinear',
                              padding_mode='border', align_corners=False)
        if not torch.isfinite(baked[:, :, mask]).all():
            raise ValueError('Repaired atlas contains nonfinite samples')
        fill_y, fill_x = (torch.as_tensor(index, device=vt.device) for index in nearest)
        getattr(new, name).copy_(baked[:, :, fill_y, fill_x])
    return vt, ft, new, {'rasterized_texels': int(mask.sum()), 'rasterized_faces': int(raster[0, ..., 3][mask].unique().numel())}


def repair_uv_layout(trainer):
    model = trainer.model
    geometry = model.triangles.cpu().numpy()
    world = (model.vertices + model.vertices_offsets.detach()).cpu().numpy()
    old_uv, old_corners = model.uv_vertices.cpu().numpy(), model.uv_faces.cpu().numpy()
    original_issue = layout_issue(geometry, old_uv, old_corners)
    try:
        legacy, legacy_faces, _ = unwrap_initial_uv(model.vertices.cpu().numpy(), geometry)
        source_probe = {'layout_issue': layout_issue(geometry, legacy, legacy_faces),
                        'uv_exact_match': np.array_equal(old_uv, legacy),
                        'corner_indices_exact_match': np.array_equal(old_corners, legacy_faces)}
    except ValueError as error:
        source_probe = {'error': str(error)}
    resolution = model.uv_appearance.base_logits.shape[-1]
    rejected = Counter()
    report = {'minimum_abs_uv_area': UV_MIN_ABS_DETERMINANT / 2, 'atlas_resolution': resolution,
              'candidate_reference': 'no old UV sign comparison for a fresh layout; check shared UV edge winding',
              'original_layout_issue': original_issue, 'legacy_xatlas_source_probe': source_probe, 'attempts': []}
    areas = _surface_areas(world, geometry)
    bad = np.flatnonzero((areas == 0) | ~np.isfinite(areas))
    if len(bad):
        report['invalid_geometry'] = {'count': len(bad), 'examples': [
            {'face_id': int(i), 'geometry_vertex_indices': geometry[i].tolist(),
             'area_3d': float(areas[i]) if np.isfinite(areas[i]) else None} for i in bad[:8]]}
        raise UVRepairError('Input geometry contains zero-area or nonfinite 3D faces; UV re-unwrap cannot repair geometry',
                            report)
    base = model.vertices.cpu().numpy()
    # Changing chart cost/surface used for charting can resolve a collapsed
    # parameterization without touching the actual geometry or thresholds.
    for surface, positions, iterations, max_cost in (
            ('optimized', world, 4, 2.), ('optimized', world, 8, 2.),
            ('optimized_normalized', world, 8, 1.), ('base_normalized', base, 8, 1.)):
        attempt = {'surface': surface, 'chart_iterations': iterations, 'chart_max_cost': max_cost}
        report['attempts'].append(attempt)
        if surface.endswith('_normalized'):
            positions = np.asarray(positions, dtype=np.float64)
            extent = np.ptp(positions, axis=0).max()
            if not np.isfinite(extent) or extent <= 0:
                attempt['issue'] = 'invalid_charting_extent'
                rejected[attempt['issue']] += 1
                continue
            positions = (positions - positions.min(axis=0)) / extent
            attempt['input_extent'] = float(extent)
        try:
            uv, corners, _ = unwrap_initial_uv(positions, geometry, repair_resolution=resolution,
                                              repair_iterations=iterations, repair_max_cost=max_cost)
            attempt['face_issues'] = layout_diagnostics(world, geometry, uv, corners, resolution)
            issue = layout_issue(geometry, uv, corners)
            if issue is None and _pinned(geometry, corners, len(uv)).all():
                issue = 'no_unpinned_uv_vertices'
        except ValueError as error:
            issue = str(error)
        attempt['issue'] = issue
        if issue:
            rejected[issue] += 1
            continue
        break
    else:
        report['rejected_layouts'] = dict(rejected)
        raise UVRepairError(f'xatlas could not produce a safe repaired atlas: {dict(rejected)}', report)

    vt, ft, appearance, bake = rebake_uv_appearance(model, uv, corners)
    old = model.uv_appearance
    optimizer = trainer.optimizer
    validate_uv_optimizer(optimizer, model)
    replacements = dict(zip(old.parameters(), appearance.parameters()))
    for group in optimizer.param_groups:
        group['params'] = [replacements.get(parameter, parameter) for parameter in group['params']]
    for parameter in replacements:
        optimizer.state.pop(parameter, None)
    model.uv_vertices, model.uv_faces, model.uv_appearance = vt, ft, appearance
    validate_uv_optimizer(optimizer, model)
    return {'version': 'full_xatlas_reunwrap_rebake_v1', 'original_layout_issue': original_issue,
            'repaired_layout_issue': None, 'chart_iterations': iterations, 'rejected_layouts': dict(rejected),
            'diagnostics': report, 'legacy_xatlas_source_probe': source_probe,
            'atlas_optimizer_state': 'reset moments and steps for both rebaked atlas tensors; retained all other states',
            'appearance_transfer': 'old UV lookup by geometry face and barycentric coordinates; both float tensors bilinearly resampled',
            **bake}
