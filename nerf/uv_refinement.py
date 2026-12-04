"""UV topology, appearance, and Adam migration for joint Stage 1 refinement."""
import copy
import numpy as np
import torch


def remap_split_uv(old_faces, old_uvs, old_uv_faces, new_faces, parents, event):
    """Propagate a per-corner UV mesh through a recorded local split.

    Output UV face order follows *new_faces*, never an inferred face ordering.
    Adjacent faces share a UV midpoint only when both their UV endpoint indices
    agree; duplicated endpoint indices on an atlas seam remain independent.
    """
    faces = np.asarray(old_faces)
    uvs = np.asarray(old_uvs)
    uv_faces = np.asarray(old_uv_faces)
    out_faces = np.asarray(new_faces)
    parent = np.asarray(parents)
    if (faces.ndim != 2 or faces.shape[1] != 3 or uv_faces.shape != faces.shape or
            uvs.ndim != 2 or uvs.shape[1] != 2 or out_faces.ndim != 2 or
            out_faces.shape[1] != 3 or parent.shape != (len(out_faces),)):
        raise ValueError('Geometry, UV faces and parent map have incompatible shapes')
    if (not np.issubdtype(faces.dtype, np.integer) or not np.issubdtype(uv_faces.dtype, np.integer) or
            not np.issubdtype(out_faces.dtype, np.integer) or not np.issubdtype(parent.dtype, np.integer) or
            np.any(faces < 0) or np.any(uv_faces < 0) or np.any(uv_faces >= len(uvs)) or
            np.any(parent < 0) or np.any(parent >= len(faces)) or not np.isfinite(uvs).all()):
        raise ValueError('Invalid geometry indices, UV indices or parent mapping')
    if any(len(set(map(int, row))) != 3 for row in faces):
        raise ValueError('Degenerate parent faces cannot be remapped')
    counts = np.bincount(parent, minlength=len(faces))
    if np.any((counts != 1) & (counts != 2)):
        raise ValueError('Each old face must map to one kept face or two children')
    edges = {}
    seen_midpoints = set()
    for record in event.get('edge_events', []):
        edge = tuple(map(int, record['edge']))
        midpoint = int(record['midpoint_vertex'])
        affected = list(map(int, record['affected_faces']))
        if (len(edge) != 2 or edge[0] == edge[1] or midpoint < 0 or midpoint in seen_midpoints or
                len(set(affected)) != len(affected) or not affected):
            raise ValueError('Invalid or duplicate split-edge event')
        seen_midpoints.add(midpoint)
        for face in affected:
            if face < 0 or face >= len(faces) or face in edges or not set(edge).issubset(faces[face]):
                raise ValueError('Edge event does not match parent geometry')
            edges[face] = (edge, midpoint)
    if set(edges) != set(np.flatnonzero(counts == 2)):
        raise ValueError('Split-edge events and parent mapping disagree')
    uv_list = [row.copy() for row in uvs]
    midpoint_map = {}
    output_uv = np.empty_like(out_faces, dtype=np.int64)
    child_sets = {face: [] for face in edges}
    for output_id, (face, geometry) in enumerate(zip(parent, out_faces)):
        face = int(face)
        corner_map = {int(g): int(u) for g, u in zip(faces[face], uv_faces[face])}
        if face in edges:
            edge, midpoint = edges[face]
            if midpoint in corner_map:
                raise ValueError('Split midpoint cannot be an old face vertex')
            uv_edge = tuple(sorted((corner_map[edge[0]], corner_map[edge[1]])))
            key = (midpoint, uv_edge)
            if key not in midpoint_map:
                midpoint_map[key] = len(uv_list)
                uv_list.append((uvs[uv_edge[0]] + uvs[uv_edge[1]]) * .5)
            corner_map[midpoint] = midpoint_map[key]
            allowed = (set(faces[face]) - set(edge)) | {midpoint}
            child_sets[face].append(set(map(int, geometry)))
            if len(set(map(int, geometry))) != 3 or not allowed.issubset(geometry):
                raise ValueError('Child geometry does not correspond to recorded split')
        elif set(map(int, geometry)) != set(map(int, faces[face])) or len(set(map(int, geometry))) != 3:
            raise ValueError('Kept face geometry does not match its parent')
        try:
            output_uv[output_id] = [corner_map[int(vertex)] for vertex in geometry]
        except KeyError as error:
            raise ValueError('Child geometry references an unexpected vertex') from error
    for face, children in child_sets.items():
        edge, midpoint = edges[face]
        opposite = set(map(int, faces[face])) - set(edge)
        expected = [opposite | {midpoint, endpoint} for endpoint in edge]
        if len(children) != 2 or not all(child in children for child in expected):
            raise ValueError('Split children do not cover both parent half-faces')
    return np.asarray(uv_list, dtype=uvs.dtype).reshape(-1, 2), output_uv


def migrate_adam_vertex_parameter(optimizer, old_parameter, new_parameter, vertex_mapping):
    """Replace one vertex parameter in-place and preserve all other optimizer state.

    Mapping is [new_vertex_count, 2]: old vertices map to [i, i]; new
    midpoints map to their two old endpoints. Old Adam moments are copied; new
    midpoint moments are initialized to zero. The scalar Adam step is shared
    by the parameter, so new vertices inherit its bias-correction step.
    Unsupported states fail before mutating the optimizer.
    """
    if type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW):
        raise ValueError('Only standard torch Adam/AdamW state migration is supported')
    if (old_parameter.ndim != 2 or new_parameter.ndim != 2 or old_parameter.shape[1:] != new_parameter.shape[1:] or
            old_parameter.device != new_parameter.device or old_parameter.dtype != new_parameter.dtype):
        raise ValueError('Vertex parameter shapes must match except for the first dimension')
    old_n, new_n = len(old_parameter), len(new_parameter)
    mapping = np.asarray(vertex_mapping)
    if (mapping.shape != (new_n, 2) or not np.issubdtype(mapping.dtype, np.integer) or new_n < old_n or
            np.any(mapping < 0) or np.any(mapping >= old_n) or
            not np.array_equal(mapping[:old_n], np.repeat(np.arange(old_n)[:, None], 2, axis=1)) or
            np.any(mapping[old_n:, 0] == mapping[old_n:, 1])):
        raise ValueError('Vertex mapping must preserve old indices and identify distinct midpoint endpoints')
    locations = [(group, i) for group in optimizer.param_groups for i, p in enumerate(group['params']) if p is old_parameter]
    if len(locations) != 1 or any(p is new_parameter for g in optimizer.param_groups for p in g['params']):
        raise ValueError('Old vertex parameter must occur exactly once and new parameter must be absent')
    old_state = optimizer.state.get(old_parameter, {})
    migrated = {}
    if old_state and not {'step', 'exp_avg', 'exp_avg_sq'}.issubset(old_state):
        raise ValueError('Adam vertex state is incomplete')
    allowed = {'step', 'exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'}
    if set(old_state) - allowed:
        raise ValueError('Unsupported Adam state fields: {}'.format(sorted(set(old_state) - allowed)))
    for key, value in old_state.items():
        if key == 'step':
            if torch.is_tensor(value) and value.numel() != 1:
                raise ValueError('Adam step must be scalar')
            migrated[key] = value.clone() if torch.is_tensor(value) else copy.deepcopy(value)
        else:
            if not torch.is_tensor(value) or value.shape != old_parameter.shape:
                raise ValueError('Adam moment shape does not match old vertex parameter')
            moment = torch.zeros_like(new_parameter, dtype=value.dtype, device=value.device)
            moment[:old_n].copy_(value)
            migrated[key] = moment
    group, index = locations[0]
    group['params'][index] = new_parameter
    optimizer.state.pop(old_parameter, None)
    if migrated:
        optimizer.state[new_parameter] = migrated
    return {'old_vertices': old_n, 'new_vertices': new_n, 'new_moment_initialization': 'zero',
            'adam_step': 'shared old parameter step; midpoint bias correction is not reset'}


def validate_split_vertex_mapping(old_vertices, new_vertices, event, atol=1e-6):
    """Prove local split vertices match the recorded old IDs and midpoints."""
    old = np.asarray(old_vertices)
    new = np.asarray(new_vertices)
    if (old.ndim != 2 or old.shape[1] != 3 or new.ndim != 2 or new.shape[1] != 3 or
            len(new) < len(old) or not np.isfinite(old).all() or not np.isfinite(new).all() or
            not np.isfinite(atol) or atol < 0):
        raise ValueError('Invalid vertex geometry or tolerance')
    if not np.allclose(new[:len(old)], old, rtol=0, atol=atol):
        raise ValueError('Old vertex order or positions changed during refinement')
    mapping = np.repeat(np.arange(len(new), dtype=np.int64)[:, None], 2, axis=1)
    seen = set()
    for record in event.get('edge_events', []):
        endpoints = np.asarray(record['edge'])
        midpoint = int(record['midpoint_vertex'])
        if (endpoints.shape != (2,) or not np.issubdtype(endpoints.dtype, np.integer) or
                np.any(endpoints < 0) or np.any(endpoints >= len(old)) or endpoints[0] == endpoints[1] or
                midpoint < len(old) or midpoint >= len(new) or midpoint in seen):
            raise ValueError('Invalid edge endpoints or new midpoint index')
        if not np.allclose(new[midpoint], (old[endpoints[0]] + old[endpoints[1]]) * .5, rtol=0, atol=atol):
            raise ValueError('New vertex is not the recorded edge midpoint')
        mapping[midpoint] = endpoints
        seen.add(midpoint)
    if seen != set(range(len(old), len(new))):
        raise ValueError('New vertices are missing explicit midpoint mappings')
    return mapping


class UVAppearance(torch.nn.Module):
    """Standalone trainable atlas primitive; not yet connected to the renderer.

    UV atlas convention: tensor row zero corresponds to v=0, u=0 is column zero.
    Linear view basis uses normalized world-space camera-to-surface ray direction
    (the existing Stage 1 ``rays_d`` convention). RGB is sigmoid(base logits +
    per-channel dot product of direction with three coefficient channels).
    """
    def __init__(self, height, width):
        super().__init__()
        if height < 1 or width < 1:
            raise ValueError('Atlas dimensions must be positive')
        self.base_logits = torch.nn.Parameter(torch.zeros(1, 3, height, width))
        self.direction_coefficients = torch.nn.Parameter(torch.zeros(1, 9, height, width))

    def forward(self, uv, directions):
        import torch.nn.functional as F
        if uv.ndim != 2 or uv.shape[1] != 2 or directions.shape != (len(uv), 3):
            raise ValueError('Atlas inputs must be [N,2] UV and [N,3] world directions')
        if not torch.isfinite(uv).all() or not torch.isfinite(directions).all():
            raise ValueError('Atlas coordinates and directions must be finite')
        if torch.any((uv < 0) | (uv > 1)):
            raise ValueError('UV coordinates must be within [0,1]')
        norms = torch.linalg.vector_norm(directions, dim=-1, keepdim=True)
        if torch.any(norms <= 1e-12):
            raise ValueError('Viewing directions must be nonzero')
        grid = (uv * 2 - 1).reshape(1, -1, 1, 2)
        # align_corners=False maps the UV interval to texel boundaries, matching
        # the conventional normalized texture extent; border avoids black edges.
        base = F.grid_sample(self.base_logits, grid, mode='bilinear', padding_mode='border',
                             align_corners=False)[0, :, :, 0].T
        coeff = F.grid_sample(self.direction_coefficients, grid, mode='bilinear', padding_mode='border',
                              align_corners=False)[0, :, :, 0].T.reshape(-1, 3, 3)
        return torch.sigmoid(base + (coeff * (directions / norms).unsqueeze(1)).sum(-1))


UV_STATE_VERSION = 'stage1_uv_world_direction_v1'


def unwrap_initial_uv(vertices, triangles, *, repair_resolution=None, repair_iterations=4, repair_max_cost=2.0):
    """Unwrap once, rejecting any xatlas change to geometric face corners."""
    import xatlas
    v, f = np.asarray(vertices), np.asarray(triangles)
    if (v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or
            not np.isfinite(v).all() or not np.issubdtype(f.dtype, np.integer) or
            np.any(f < 0) or np.any(f >= len(v))):
        raise ValueError('Invalid mesh for UV unwrap')
    atlas = xatlas.Atlas()
    atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32))
    chart = xatlas.ChartOptions()
    pack = xatlas.PackOptions()
    if repair_resolution is None:
        chart.max_iterations = 0
    else:
        chart.fix_winding = True
        chart.max_iterations = repair_iterations
        chart.max_cost = repair_max_cost
        pack.padding = 4
        pack.resolution = repair_resolution
    atlas.generate(chart_options=chart, pack_options=pack)
    if repair_resolution is not None and atlas.atlas_count > 1:
        raise ValueError('Repaired layout requires more than one xatlas page')
    mapping, uv_faces, uv = atlas[0]
    mapping, uv_faces, uv = np.asarray(mapping), np.asarray(uv_faces), np.asarray(uv)
    if (mapping.ndim != 1 or uv_faces.shape != f.shape or uv.shape != (len(mapping), 2) or
            np.any(mapping < 0) or np.any(mapping >= len(v)) or np.any(uv_faces < 0) or
            np.any(uv_faces >= len(mapping)) or not np.isfinite(uv).all() or
            np.any(uv < 0) or np.any(uv > 1) or not np.array_equal(mapping[uv_faces], f)):
        raise ValueError('xatlas UV faces do not preserve geometry face order and corners')
    return uv.astype(np.float32), uv_faces.astype(np.int64), mapping.astype(np.int64)


def shade_uv_fragments(appearance, uv_vertices, uv_faces, rast, directions, interpolate):
    """Evaluate visible raster fragments; interpolate is e.g. nvdiffrast.interpolate.

    `rast[...,3]` contains the 1-based geometry face ID. UV faces must have the
    same order as geometry faces, and interpolation uses their separate UV
    vertex indices. The caller is responsible for antialias and compositing.
    """
    if (rast.ndim != 4 or rast.shape[0] != 1 or rast.shape[-1] != 4 or
            uv_vertices.ndim != 2 or uv_vertices.shape[-1] != 2 or
            uv_faces.ndim != 2 or uv_faces.shape[-1] != 3 or
            directions.shape != (*rast.shape[1:3], 3)):
        raise ValueError('Invalid UV raster or direction dimensions')
    visible = rast[0, ..., 3] > 0
    if visible.any() and int(rast[0, ..., 3].max().item()) > len(uv_faces):
        raise ValueError('Raster contains a face outside the UV topology')
    uv, _ = interpolate(uv_vertices.unsqueeze(0), rast, uv_faces.int().contiguous())
    if uv.shape != (*rast.shape[:3], 2):
        raise ValueError('UV interpolation returned invalid dimensions')
    output = torch.zeros((*rast.shape[1:3], 3), dtype=appearance.base_logits.dtype,
                         device=appearance.base_logits.device)
    if visible.any():
        output[visible] = appearance(uv[0][visible].clamp(0, 1), directions[visible])
    return output


def refine_uv_transaction(model, optimizer, candidates, candidate_order=None,
                          max_added_faces=None, decision_fn=None, *, validate_area=False):
    """Stage local geometry and UV updates, then commit Adam parameter swap.

    Only the one-cascade bounded-mesh path is implemented. Geometry is built
    off-model and corner/vertex mappings are checked before any model or
    optimizer mutation. Any exception during commit restores both. Policy RNG
    and decision_fn side effects are owned by the caller and must be discarded
    on error; an exception must never be treated as a completed RL decision.
    """
    from meshutils import subdivide_longest_edges
    names = ('vertices', 'triangles', 'vertices_offsets', 'v_cumsum', 'f_cumsum',
             'triangles_errors', 'triangles_errors_cnt', 'parent_face_id', 'refinement_event',
             'uv_vertices', 'uv_faces', 'uv_appearance')
    missing = [name for name in names if not hasattr(model, name)]
    if missing:
        raise ValueError('UV transaction requires model fields: ' + ', '.join(missing))
    if len(model.v_cumsum) != 2 or len(model.f_cumsum) != 2:
        raise ValueError('UV transaction currently supports exactly one mesh cascade')
    old_param = model.vertices_offsets
    if (model.v_cumsum[0] != 0 or model.f_cumsum[0] != 0 or
            model.v_cumsum[-1] != len(model.vertices) or model.f_cumsum[-1] != len(model.triangles)):
        raise ValueError('Mesh cascade ranges do not match geometry')
    atlas_params = list(model.uv_appearance.parameters())
    optimizer_params = [p for group in optimizer.param_groups for p in group['params']]
    if any(sum(p is q for q in optimizer_params) != 1 for p in atlas_params):
        raise ValueError('Optimizer must contain every UV atlas parameter exactly once')
    old_vertices = (model.vertices + old_param.detach()).detach().cpu().numpy()
    old_faces = model.triangles.detach().cpu().numpy()
    old_uv = model.uv_vertices.detach().cpu().numpy()
    old_uv_faces = model.uv_faces.detach().cpu().numpy()
    new_vertices, new_faces, parents, event = subdivide_longest_edges(
        old_vertices, old_faces, candidates, return_event=True, candidate_order=candidate_order,
        max_added_faces=max_added_faces, decision_fn=decision_fn)
    mapping = validate_split_vertex_mapping(old_vertices, new_vertices, event)
    new_uv, new_uv_faces = remap_split_uv(old_faces, old_uv, old_uv_faces, new_faces, parents, event)
    if validate_area:
        validate_uv_area_partition(old_uv, old_uv_faces, new_uv, new_uv_faces, parents)
    device = model.vertices.device
    new_param = torch.nn.Parameter(torch.zeros((len(new_vertices), 3), dtype=old_param.dtype, device=old_param.device))
    state_before = optimizer.state.get(old_param)
    group_slots = [(group, i) for group in optimizer.param_groups for i, p in enumerate(group['params']) if p is old_param]
    if len(group_slots) != 1:
        raise ValueError('Old vertex offset parameter not uniquely present in optimizer')
    saved = {name: getattr(model, name) for name in names if name != 'uv_appearance'}
    try:
        details = migrate_adam_vertex_parameter(optimizer, old_param, new_param, mapping)
        model.vertices = torch.as_tensor(new_vertices.copy(), dtype=model.vertices.dtype, device=device).contiguous()
        model.triangles = torch.as_tensor(new_faces.copy(), dtype=model.triangles.dtype, device=device).contiguous()
        model.vertices_offsets = new_param
        model.uv_vertices = torch.as_tensor(new_uv.copy(), dtype=model.uv_vertices.dtype, device=device).contiguous()
        model.uv_faces = torch.as_tensor(new_uv_faces.copy(), dtype=model.uv_faces.dtype, device=device).contiguous()
        model.v_cumsum = np.array([0, len(new_vertices)], dtype=np.int64)
        model.f_cumsum = np.array([0, len(new_faces)], dtype=np.int64)
        model.triangles_errors = torch.zeros(len(new_faces), dtype=model.triangles_errors.dtype, device=device)
        model.triangles_errors_cnt = torch.zeros(len(new_faces), dtype=model.triangles_errors_cnt.dtype, device=device)
        model.parent_face_id = torch.as_tensor(parents.copy(), dtype=torch.long, device=device)
        model.refinement_event = event
    except Exception:
        group, index = group_slots[0]
        group['params'][index] = old_param
        optimizer.state.pop(new_param, None)
        if state_before is not None:
            optimizer.state[old_param] = state_before
        for name, value in saved.items():
            setattr(model, name, value)
        raise
    return {'parent_face_id': parents, 'vertex_mapping': mapping, 'event': event,
            'optimizer_migration': details}


def _mesh_fingerprint(vertices, faces):
    import hashlib
    v = vertices.detach().cpu().contiguous().numpy().astype('<f4', copy=False)
    f = faces.detach().cpu().contiguous().numpy().astype('<i8', copy=False)
    digest = hashlib.sha256()
    digest.update(np.asarray(v.shape, dtype='<i8').tobytes()); digest.update(v.tobytes())
    digest.update(np.asarray(f.shape, dtype='<i8').tobytes()); digest.update(f.tobytes())
    return digest.hexdigest()


def capture_uv_state(model):
    """Serialize UV state only; caller must atomically save the matching mesh."""
    vertices = model.uv_vertices.detach().cpu().clone()
    faces = model.uv_faces.detach().cpu().clone()
    weights = {name: value.detach().cpu().clone() for name, value in model.uv_appearance.state_dict().items()}
    return {'version': UV_STATE_VERSION, 'mesh_sha256': _mesh_fingerprint(model.vertices, model.triangles),
            'uv_vertices': vertices, 'uv_faces': faces, 'appearance': weights}


def restore_uv_state(model, saved):
    """Validate the complete UV state and construct atlas before mutating model."""
    if saved.get('version') != UV_STATE_VERSION:
        raise ValueError('Unsupported or missing UV state version')
    if saved.get('mesh_sha256') != _mesh_fingerprint(model.vertices, model.triangles):
        raise ValueError('UV state does not match geometry topology and vertices')
    uv, indices, weights = saved.get('uv_vertices'), saved.get('uv_faces'), saved.get('appearance')
    if (not torch.is_tensor(uv) or uv.ndim != 2 or uv.shape[1] != 2 or not torch.is_floating_point(uv) or
            not torch.isfinite(uv).all() or torch.any((uv < 0) | (uv > 1)) or not torch.is_tensor(indices) or
            indices.shape != model.triangles.shape or indices.dtype not in (torch.int32, torch.int64) or
            (indices.numel() and (indices.min() < 0 or indices.max() >= len(uv))) or not isinstance(weights, dict) or
            set(weights) != {'base_logits', 'direction_coefficients'}):
        raise ValueError('Invalid UV vertices, face indices or appearance fields')
    base, coeff = weights['base_logits'], weights['direction_coefficients']
    if (not torch.is_tensor(base) or base.ndim != 4 or base.shape[0] != 1 or base.shape[1] != 3 or
            min(base.shape[2:]) < 1 or not torch.is_tensor(coeff) or coeff.shape != (1, 9, *base.shape[2:]) or
            not torch.isfinite(base).all() or not torch.isfinite(coeff).all()):
        raise ValueError('Invalid UV atlas parameter shapes or values')
    device = model.vertices.device
    atlas = UVAppearance(base.shape[2], base.shape[3]).to(device=device, dtype=base.dtype)
    atlas.load_state_dict(weights, strict=True)
    model.uv_vertices = uv.to(device=device).clone()
    model.uv_faces = indices.to(device=device, dtype=model.triangles.dtype).clone()
    model.uv_appearance = atlas


def freeze_color_networks(model):
    """Keep original networks in the state dict but exclude them from training."""
    for name in ('encoder_color', 'color_net', 'specular_net'):
        module = getattr(model, name, None)
        if module is None:
            raise ValueError('UV initialization requires original color module ' + name)
        for param in module.parameters():
            param.requires_grad_(False)


@torch.no_grad()
def initialize_uv_joint(model, resolution, *, uv_layout=None):
    """One-time xatlas unwrap and diffuse bake from the already loaded NeRF."""
    import nvdiffrast.torch as dr
    from scipy.ndimage import distance_transform_edt
    if resolution < 2 or getattr(model, 'bound', 2) > 1:
        raise ValueError('UV joint initialization requires resolution >= 2 and one bounded mesh')
    if len(model.v_cumsum) != 2 or len(model.f_cumsum) != 2:
        raise ValueError('UV joint initialization supports one mesh cascade')
    vertices = (model.vertices + model.vertices_offsets.detach()).detach()
    if uv_layout is None:
        uv, uv_faces, _ = unwrap_initial_uv(vertices.cpu().numpy(), model.triangles.cpu().numpy())
    else:
        uv, uv_faces = uv_layout
    device = vertices.device
    vt = torch.as_tensor(uv, dtype=torch.float32, device=device)
    ft = torch.as_tensor(uv_faces, dtype=torch.int32, device=device)
    clip = torch.cat((2 * vt - 1, torch.zeros_like(vt[:, :1]), torch.ones_like(vt[:, :1])), dim=-1)
    raster, _ = dr.rasterize(model.glctx, clip.unsqueeze(0), ft, (resolution, resolution))
    xyz, _ = dr.interpolate(vertices.unsqueeze(0), raster, model.triangles)
    mask = raster[0, ..., 3] > 0
    if not mask.any():
        raise ValueError('UV unwrap did not rasterize any atlas texels')
    points = xyz[0][mask]
    diffuse = torch.cat([model.geo_feat(chunk).float()[:, :3] for chunk in points.split(640000)], dim=0)
    if not torch.isfinite(diffuse).all():
        raise ValueError('Stage 0 diffuse bake contains nonfinite colors')
    image = torch.zeros(resolution, resolution, 3, device=device)
    image[mask] = diffuse.clamp(1e-4, 1 - 1e-4)
    filled = image.cpu().numpy()
    mask_numpy = mask.cpu().numpy()
    nearest = distance_transform_edt(~mask_numpy, return_distances=False, return_indices=True)
    filled = filled[tuple(nearest)]
    atlas = UVAppearance(resolution, resolution).to(device)
    atlas.base_logits.copy_(torch.logit(torch.as_tensor(filled, device=device)).permute(2, 0, 1)[None])
    freeze_color_networks(model)
    model.uv_vertices = vt
    model.uv_faces = ft
    model.uv_appearance = atlas
    model.uv_joint_enabled = True
    model.refinement_event = None
    return {'version': UV_STATE_VERSION, 'resolution': resolution,
            'initialization': 'Stage 0 diffuse logits baked once; world ray coefficients initialized to zero',
            'valid_texels': int(mask.sum().item()), 'background_fill': 'nearest valid UV texel'}


def validate_uv_checkpoint(saved, resolution):
    """Reject partial or internally inconsistent UV and model state."""
    uv_state = saved.get('uv_state')
    model_state = saved.get('model')
    if not isinstance(uv_state, dict) or not isinstance(model_state, dict):
        raise ValueError('UV checkpoint requires both UV and model states')
    weights = uv_state.get('appearance', {})
    if set(weights) != {'base_logits', 'direction_coefficients'}:
        raise ValueError('UV checkpoint has incomplete atlas parameters')
    for name, value in weights.items():
        key = 'uv_appearance.' + name
        if (not torch.is_tensor(value) or key not in model_state or not torch.is_tensor(model_state[key]) or
                not torch.equal(value.cpu(), model_state[key].cpu())):
            raise ValueError('UV checkpoint atlas copies do not match: ' + name)
    if weights['base_logits'].shape != (1, 3, resolution, resolution):
        raise ValueError('UV checkpoint atlas resolution does not match configuration')


def validate_uv_optimizer(optimizer, model):
    """Check Adam state, trainable atlas groups and excluded frozen colors."""
    params = [p for group in optimizer.param_groups for p in group['params']]
    for parameter in [model.vertices_offsets] + list(model.uv_appearance.parameters()):
        if sum(p is parameter for p in params) != 1:
            raise ValueError('UV optimizer parameter missing or duplicated')
        for key, value in optimizer.state.get(parameter, {}).items():
            if key != 'step' and torch.is_tensor(value) and value.shape != parameter.shape:
                raise ValueError('UV optimizer state shape mismatch: ' + key)
    for name in ('encoder_color', 'color_net', 'specular_net'):
        for parameter in getattr(model, name).parameters():
            if parameter.requires_grad or any(p is parameter for p in params):
                raise ValueError('Original color network is not frozen and excluded: ' + name)


def restore_uv_bootstrap(trainer, checkpoint, resolution):
    """Restore one independent continuation, including live optimizer state."""
    from nerf.stage1_topology_checkpoint import restore_topology
    from nerf.refinement_scaler import validate_scaler_compatibility, restore_scaler

    model = trainer.model
    validate_uv_checkpoint(checkpoint, resolution)
    validate_scaler_compatibility(trainer, checkpoint, 'UV bootstrap')
    topology = checkpoint['stage1_topology']
    if len(topology['v_cumsum']) != 2 or len(topology['f_cumsum']) != 2:
        raise ValueError('UV bootstrap requires exactly one mesh cascade')
    restore_topology(model, copy.deepcopy(topology), checkpoint['model']['vertices_offsets'], trainer.device)
    restore_uv_state(model, checkpoint['uv_state'])
    freeze_color_networks(model)
    model.uv_joint_enabled = True
    model.refinement_event = None
    model.load_state_dict(checkpoint['model'], strict=True)
    trainer.optimizer = trainer.optimizer_fn(model)
    trainer.lr_scheduler = trainer.lr_scheduler_fn(trainer.optimizer)
    trainer.optimizer.load_state_dict(copy.deepcopy(checkpoint['mesh_optimizer']))
    trainer.lr_scheduler.load_state_dict(copy.deepcopy(checkpoint['mesh_scheduler']))
    validate_uv_optimizer(trainer.optimizer, model)
    restore_scaler(trainer, checkpoint, 'UV bootstrap')
    trainer.global_step = int(checkpoint['global_step'])


def uv_triangle_areas(uv_vertices, uv_faces):
    """Unsigned UV areas in normalized atlas coordinates, indexed by geometry face."""
    corners = np.asarray(uv_vertices, dtype=np.float64)[uv_faces]
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    return .5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def validate_uv_area_partition(old_vertices, old_faces, new_vertices, new_faces, parents):
    original = uv_triangle_areas(old_vertices, old_faces)
    children = uv_triangle_areas(new_vertices, new_faces)
    total = np.bincount(parents, weights=children, minlength=len(original))
    if not np.allclose(original, total, rtol=1e-6, atol=1e-7):
        raise ValueError('UV child areas do not sum to parent areas')
