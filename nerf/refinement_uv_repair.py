"""Repair a restored UV bootstrap without changing its geometry."""
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from nerf.refinement_uv_alternation import _pinned, uv_safety_reason
from nerf.uv_refinement import UVAppearance, unwrap_initial_uv, validate_uv_optimizer


def layout_issue(geometry, uv, corners):
    try:
        _pinned(geometry, corners, len(uv))
    except ValueError as error:
        return str(error)
    tri = np.asarray(uv, dtype=np.float64)[corners]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    signed = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    coords = uv.astype(np.float64, copy=False)
    issue = uv_safety_reason(coords, corners, signed, np.zeros(len(uv), dtype=bool), coords)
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
    for iterations in (4, 8):
        try:
            uv, corners, _ = unwrap_initial_uv(world, geometry, repair_resolution=resolution,
                                              repair_iterations=iterations)
            issue = layout_issue(geometry, uv, corners)
            if issue is None and _pinned(geometry, corners, len(uv)).all():
                issue = 'no_unpinned_uv_vertices'
        except ValueError as error:
            issue = str(error)
        if issue:
            rejected[issue] += 1
            continue
        break
    else:
        raise ValueError(f'xatlas could not produce a safe repaired atlas: {dict(rejected)}')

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
            'legacy_xatlas_source_probe': source_probe,
            'atlas_optimizer_state': 'reset moments and steps for both rebaked atlas tensors; retained all other states',
            'appearance_transfer': 'old UV lookup by geometry face and barycentric coordinates; both float tensors bilinearly resampled',
            **bake}
