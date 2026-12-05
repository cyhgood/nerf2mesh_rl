"""Repair a restored UV bootstrap without changing its geometry."""
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from nerf.refinement_uv_alternation import (
    UV_MIN_ABS_DETERMINANT, UV_OVERLAP_TOLERANCE, _pinned, uv_face_issues, uv_safety_reason, uv_sat_batches,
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



def _empty_tile(occupied, width, height):
    if width > occupied.shape[1] or height > occupied.shape[0]:
        return None
    integral = np.pad(occupied, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    sums = (integral[height:, width:] - integral[:-height, width:] -
            integral[height:, :-width] + integral[:-height, :-width])
    available = np.flatnonzero(sums == 0)
    if not len(available):
        return None
    y, x = np.unravel_index(available[0], sums.shape)
    return int(x), int(y)


def _triangle_cell_occupancy(triangles, resolution):
    """Conservative triangle/texel-cell SAT, with neighboring texels reserved."""
    from scipy.ndimage import maximum_filter

    occupied = np.zeros((resolution, resolution), dtype=bool)
    for tri in triangles * resolution:
        x0, y0 = np.maximum(0, np.floor(tri.min(axis=0)).astype(int) - 1)
        x1, y1 = np.minimum(resolution, np.ceil(tri.max(axis=0)).astype(int) + 1)
        xx, yy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        possible = ((xx + .5 >= tri[:, 0].min()) & (xx - .5 <= tri[:, 0].max()) &
                    (yy + .5 >= tri[:, 1].min()) & (yy - .5 <= tri[:, 1].max()))
        for edge in np.roll(tri, -1, axis=0) - tri:
            axis = np.array([-edge[1], edge[0]])
            axis /= np.linalg.norm(axis)
            bounds = tri @ axis
            centers = xx * axis[0] + yy * axis[1]
            radius = .5 * np.abs(axis).sum() + 1e-9
            possible &= (centers + radius >= bounds.min()) & (centers - radius <= bounds.max())
        occupied[y0:y1, x0:x1] |= possible
    return maximum_filter(occupied, size=3, mode='constant')


def local_overlap_layout(geometry, uv, corners, resolution, diagnostics):
    """Isolate a small cover of overlapping faces in reserved atlas tiles."""
    triangles = uv.astype(np.float64)[corners]
    pairs = [(int(left), int(right)) for left, rights, margins in uv_sat_batches(triangles)
             for right in rights[(margins > UV_OVERLAP_TOLERANCE).all(axis=1)]]
    diagnostics['overlap_pairs'] = len(pairs)
    diagnostics['overlap_examples'] = [list(pair) for pair in pairs[:12]]
    if not pairs:
        return None
    signed = _signed_uv_det(uv, corners)
    remaining = pairs
    moved = []
    while remaining:
        degrees = Counter(face for pair in remaining for face in pair)
        face = min(degrees, key=lambda i: (-degrees[i], abs(signed[i]), i))
        moved.append(face)
        remaining = [pair for pair in remaining if face not in pair]
    diagnostics['selected_face_ids'] = sorted(moved)
    kept = np.ones(len(corners), dtype=bool)
    kept[moved] = False
    # Bounding-box occupancy is conservative, even for subpixel faces, and
    # leaves a one-texel guard for existing bilinear sampling footprints.
    padding = 2
    occupied = np.zeros((resolution, resolution), dtype=bool)
    lows = np.maximum(0, np.floor(triangles[kept].min(axis=1) * resolution).astype(int) - 1)
    highs = np.minimum(resolution, np.ceil(triangles[kept].max(axis=1) * resolution).astype(int) + 1)
    for (x0, y0), (x1, y1) in zip(lows, highs):
        occupied[y0:y1, x0:x1] = True
    # Pack larger bounding boxes first. Retry with a uniform modest reduction
    # of only the moved triangles, without changing the safety thresholds.
    moved.sort(key=lambda i: (-float(np.prod(np.ptp(triangles[i], axis=0))), i))
    diagnostics['packing_attempts'] = []
    exact_occupancy = None
    for method, scale in (('bounding_boxes', 1.), ('triangle_cells', 1.),
                          ('triangle_cells', .75), ('triangle_cells', .5)):
        if method == 'triangle_cells' and exact_occupancy is None:
            exact_occupancy = _triangle_cell_occupancy(triangles[kept], resolution)
        used = (occupied if method == 'bounding_boxes' else exact_occupancy).copy()
        tiles, added = [], []
        changed = corners.copy()
        for face in moved:
            tri = (triangles[face] - triangles[face].min(axis=0)) * (resolution * scale)
            width, height = np.ceil(tri.max(axis=0)).astype(int) + 2 * padding + 1
            tile = _empty_tile(used, width, height)
            if tile is None:
                break
            x, y = tile
            used[y:y+height, x:x+width] = True
            changed[face] = len(uv) + 3 * len(added) + np.arange(3)
            added.append((tri + [x + padding, y + padding]) / resolution)
            tiles.append({'face_id': face, 'xywh': [x, y, int(width), int(height)]})
        attempt = {'scale': scale, 'occupancy': method, 'placed': len(tiles)}
        diagnostics['packing_attempts'].append(attempt)
        if len(tiles) != len(moved):
            attempt['issue'] = 'no_empty_guarded_tile'
            continue
        coords = np.concatenate((uv, np.asarray(added).reshape(-1, 2).astype(uv.dtype)))
        issue = layout_issue(geometry, coords, changed)
        if issue is None and np.any(np.sign(_signed_uv_det(coords, changed)) != np.sign(signed)):
            issue = 'flipped_uv'
        if issue is None and _pinned(geometry, changed, len(coords)).all():
            issue = 'no_unpinned_uv_vertices'
        if issue:
            attempt['issue'] = issue
            continue
        diagnostics.update(tiles=tiles, moved_face_count=len(moved), retained_face_count=int(kept.sum()),
                           linear_uv_scale=scale, added_uv_vertex_count=3 * len(moved),
                           original_uv_coordinates_unchanged=True, guard_texels=padding)
        return coords, changed, tiles
    return None


@torch.no_grad()
def rebake_uv_appearance(model, uv, corners, *, tiles=None):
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
    regions = []
    if tiles is None:
        regions.append((slice(None), slice(None), mask.cpu().numpy()))
    else:
        for tile in tiles:
            x, y, width, height = tile['xywh']
            ys, xs = slice(y, y + height), slice(x, x + width)
            face_mask = (raster[0, ys, xs, 3] == tile['face_id'] + 1).cpu().numpy()
            if not face_mask.any():
                raise ValueError(f"Local rebake has no texels for face {tile['face_id']}")
            regions.append((ys, xs, face_mask))
    fills = [(ys, xs, [torch.as_tensor(index, device=vt.device) for index in
                        distance_transform_edt(~keep, return_distances=False, return_indices=True)])
             for ys, xs, keep in regions]
    for name in ('base_logits', 'direction_coefficients'):
        original = getattr(source, name)
        baked = F.grid_sample(original, grid.to(original.dtype), mode='bilinear',
                              padding_mode='border', align_corners=False)
        if not torch.isfinite(baked[:, :, mask]).all():
            raise ValueError('Repaired atlas contains nonfinite samples')
        target = getattr(new, name)
        if tiles is not None:
            target.copy_(original)
        for ys, xs, (fill_y, fill_x) in fills:
            target[:, :, ys, xs] = baked[:, :, ys, xs][:, :, fill_y, fill_x]

    return vt, ft, new, {'rasterized_texels': int(mask.sum()), 'rasterized_faces': int(raster[0, ..., 3][mask].unique().numel())}


def repair_uv_layout(trainer, *, local_only=False):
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
    if local_only and original_issue != 'uv_triangle_overlap':
        raise UVRepairError('Local overlap repair requires an input whose safety issue is uv_triangle_overlap', report)
    if original_issue == 'uv_triangle_overlap':
        local = {}
        report['local_repair'] = local
        layout = local_overlap_layout(geometry, old_uv, old_corners, resolution, local)
        if layout is not None:
            try:
                vt, ft, appearance, bake = rebake_uv_appearance(model, layout[0], layout[1], tiles=layout[2])
            except ValueError as error:
                local['rebake_issue'] = str(error)
            else:
                _install_repaired_atlas(trainer, vt, ft, appearance)
                return {'version': 'local_overlap_tiles_rebake_v1', 'original_layout_issue': original_issue,
                        'repaired_layout_issue': None, 'diagnostics': report, 'local_repair': local,
                        'legacy_xatlas_source_probe': source_probe,
                        'atlas_optimizer_state': ATLAS_OPTIMIZER_RESET,
                        'appearance_transfer': 'resample both float tensors through source face UVs in reserved tiles; preserve other texels',
                        **bake}
    if local_only:
        raise UVRepairError('Local overlap repair could not produce a safe rebaked atlas', report)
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
    _install_repaired_atlas(trainer, vt, ft, appearance)
    return {'version': 'full_xatlas_reunwrap_rebake_v1', 'original_layout_issue': original_issue,
            'repaired_layout_issue': None, 'chart_iterations': iterations, 'rejected_layouts': dict(rejected),
            'diagnostics': report, 'legacy_xatlas_source_probe': source_probe,
            'atlas_optimizer_state': ATLAS_OPTIMIZER_RESET,
            'appearance_transfer': 'old UV lookup by geometry face and barycentric coordinates; both float tensors bilinearly resampled',
            **bake}



ATLAS_OPTIMIZER_RESET = 'reset moments and steps for both rebaked atlas tensors; retained all other states'


def _install_repaired_atlas(trainer, vt, ft, appearance):
    model = trainer.model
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
