"""Target FFT and optional local UV detail recovery observations."""
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from nerf.refinement_texture import _full_stencil

FFT_FEATURE_VERSION = 'face_target_rgb_fft_highpass_v1'
FFT_POLICY_VERSION = 'face_gnn_fft_categorical_v1'
FFT_REWARD_VERSION = 'rgb_silhouette_face_cost_fft_observation_v1'
FFT_DEFINITION = ('training target RGB in configured color space; grayscale 0.299/0.587/0.114; '
                  'nonfinite and alpha<0.999 filled from nearest opaque target pixel before full-image '
                  'orthonormal FFT; radial high pass in cycles/pixel; inverse FFT magnitude normalized '
                  'per view to [0,1], epsilon 1e-8; valid opaque 3x3 target stencil and current face ID; '
                  'pixel-weighted across views; not the paper local 3x3 FFT')

FFT_DETAIL_FEATURE_VERSION = 'face_target_fft_uv_detail_v1'
FFT_DETAIL_POLICY_VERSION = 'face_gnn_fft_uv_detail_categorical_v1'
FFT_DETAIL_CRITIC_VERSION = 'fft_uv_detail_face_value_gnn_budget_v1'
DETAIL_DEFINITION = (
    'training views only; float32 RGB in configured rendering color space (sRGB or linear), '
    'at observation resolution after SSAA downsampling; signed per-channel 3x3 center-minus-box-mean '
    '(center 8/9, neighbors -1/9); discard border and any stencil with nonfinite RGB, '
    'target alpha or rendered opacity below 0.999, or raster IDs that are nonfinite, negative or differ from center; '
    'Smooth L1 beta=1 between signed responses, averaged over RGB channels and valid pixels per face; '
    'pixel-weighted across views; no gradient backpropagation')


FFT_ADJACENT_FEATURE_VERSION = 'face_target_fft_uv_detail_adjacent_v2'
FFT_ADJACENT_POLICY_VERSION = 'face_gnn_fft_uv_detail_adjacent_categorical_v2'
FFT_ADJACENT_CRITIC_VERSION = 'fft_uv_detail_adjacent_face_value_gnn_budget_v2'
ADJACENT_DETAIL_DEFINITION = DETAIL_DEFINITION.replace(
    'or differ from center', 'or belong neither to the center face nor to a face sharing a two-face geometry edge')


FFT_PAIRED_FEATURE_VERSION = 'face_target_fft_uv_detail_paired_v3'
FFT_PAIRED_POLICY_VERSION = 'face_gnn_fft_uv_detail_paired_categorical_v3'
FFT_PAIRED_CRITIC_VERSION = 'fft_uv_detail_paired_face_value_gnn_budget_v3'
PAIRED_DETAIL_DEFINITION = (
    'training views only; float32 RGB in configured rendering color space (sRGB or linear), '
    'at observation resolution after SSAA downsampling; signed per-channel center-minus-neighbor '
    'RGB for each in-bounds neighbor in the 3x3 stencil, excluding the center; both pixels must be '
    'finite with target alpha and rendered opacity at least 0.999 and valid raster face IDs; '
    'neighbor must be on the same face or share a two-face geometry edge with the center face; '
    'Smooth L1 beta=1 between signed differences, mean over RGB and then valid neighbors per center; '
    'mean over valid centers per raster face across views; no gradient backpropagation')


FFT_CAPACITY_FEATURE_VERSION = 'face_target_fft_uv_detail_capacity_v4'
FFT_CAPACITY_POLICY_VERSION = 'face_gnn_fft_uv_detail_capacity_categorical_v4'
FFT_CAPACITY_CRITIC_VERSION = 'fft_uv_detail_capacity_face_value_gnn_budget_v4'
CAPACITY_WINDOW = 'paired_capacity'
CAPACITY_DEFINITION = (
    'unsigned area from per-face UV corners times atlas width times height estimates texel area; '
    'screen coverage is the mean visible raster pixel count across all selection views including zeros; '
    'ratio is mean screen pixels / max(estimated texel area, 1e-6); '
    'each channel uses log1p clipped at 16; missing atlas and screen values have separate flags'
)


def is_paired_window(window):
    return window in ('paired', CAPACITY_WINDOW)


FFT_CHECKPOINT_FEATURES = {
    FFT_POLICY_VERSION: FFT_FEATURE_VERSION,
    FFT_DETAIL_POLICY_VERSION: FFT_DETAIL_FEATURE_VERSION,
    FFT_ADJACENT_POLICY_VERSION: FFT_ADJACENT_FEATURE_VERSION,
    FFT_PAIRED_POLICY_VERSION: FFT_PAIRED_FEATURE_VERSION,
    FFT_CAPACITY_POLICY_VERSION: FFT_CAPACITY_FEATURE_VERSION,
}
FFT_DETAIL_WINDOWS = {
    FFT_DETAIL_POLICY_VERSION: 'same_face', FFT_ADJACENT_POLICY_VERSION: 'adjacent',
    FFT_PAIRED_POLICY_VERSION: 'paired', FFT_CAPACITY_POLICY_VERSION: CAPACITY_WINDOW,
}


def detail_versions(window):
    if window == 'same_face':
        return FFT_DETAIL_FEATURE_VERSION, FFT_DETAIL_POLICY_VERSION, FFT_DETAIL_CRITIC_VERSION, DETAIL_DEFINITION
    if window == 'adjacent':
        return (FFT_ADJACENT_FEATURE_VERSION, FFT_ADJACENT_POLICY_VERSION,
                FFT_ADJACENT_CRITIC_VERSION, ADJACENT_DETAIL_DEFINITION)
    if window == 'paired':
        return FFT_PAIRED_FEATURE_VERSION, FFT_PAIRED_POLICY_VERSION, FFT_PAIRED_CRITIC_VERSION, PAIRED_DETAIL_DEFINITION
    if window == CAPACITY_WINDOW:
        return (FFT_CAPACITY_FEATURE_VERSION, FFT_CAPACITY_POLICY_VERSION, FFT_CAPACITY_CRITIC_VERSION,
                PAIRED_DETAIL_DEFINITION + '; ' + CAPACITY_DEFINITION)
    raise ValueError('Unknown detail window mode: ' + window)


def detail_face_neighbors(triangles):
    """One face ID per geometric edge, with -1 for boundary/non-manifold edges."""
    faces = triangles.detach().cpu().numpy()
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    ranked = edges[order]
    boundaries = np.r_[0, np.flatnonzero(np.any(ranked[1:] != ranked[:-1], axis=1)) + 1, len(edges)]
    starts = boundaries[:-1][np.diff(boundaries) == 2]
    left, right = order[starts], order[starts + 1]
    valid = (left // 3 != right // 3) & (edges[left, 0] != edges[left, 1])
    left, right = left[valid], right[valid]
    neighbors = np.full(len(edges), -1, dtype=np.int64)
    neighbors[left], neighbors[right] = right // 3, left // 3
    return torch.as_tensor(neighbors.reshape(-1, 3), device=triangles.device)


def target_fft(rgb, alpha, cutoff=.08):
    rgb = torch.as_tensor(rgb).detach().float().cpu()
    alpha = torch.as_tensor(alpha).detach().float().cpu()
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or tuple(alpha.shape) != tuple(rgb.shape[:2]):
        raise ValueError('FFT requires H x W RGB and alpha with matching dimensions')
    if not np.isfinite(cutoff) or not 0 < cutoff < np.sqrt(.5):
        raise ValueError('FFT cutoff must be in (0, sqrt(0.5)) cycles/pixel')
    valid = torch.isfinite(rgb).all(-1) & torch.isfinite(alpha) & (alpha >= .999)
    if not bool(valid.any()):
        return np.zeros(alpha.shape, dtype=np.float32), np.zeros(alpha.shape, dtype=bool)
    mask = valid.numpy()
    nearest = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    data = rgb.numpy(); filled = data[tuple(nearest)]
    gray = torch.from_numpy(filled) @ torch.tensor([.299, .587, .114])
    h, w = gray.shape
    fy = torch.fft.fftfreq(h).reshape(h, 1); fx = torch.fft.fftfreq(w).reshape(1, w)
    spectrum = torch.fft.fft2(gray, norm='ortho')
    magnitude = torch.fft.ifft2(spectrum * ((fy.square() + fx.square()).sqrt() >= cutoff), norm='ortho').abs()
    low, high = magnitude.min(), magnitude.max()
    normalized = (magnitude - low) / (high - low).clamp_min(1e-8)
    return normalized.numpy(), _full_stencil(valid).numpy()


def add_fft_features(graph, observations, cutoff, detail=False, detail_window='same_face', *, model=None):
    faces_count = len(graph['face_to_node'])
    sums = np.zeros(faces_count, np.float64); counts = np.zeros(faces_count, np.int64)
    view_counts = np.zeros(faces_count, np.int64)
    for obs in observations:
        faces = np.asarray(obs[0]); strength = np.asarray(obs[5]); valid = np.asarray(obs[6], bool)
        if faces.shape != strength.shape or faces.shape != valid.shape:
            raise ValueError('FFT feature and raster shape mismatch')
        valid = valid & (faces >= 0) & (faces < faces_count) & np.isfinite(strength)
        counts += np.bincount(faces[valid], minlength=faces_count)
        sums += np.bincount(faces[valid], weights=strength[valid], minlength=faces_count)
        view_counts[np.unique(faces[valid])] += 1
    ids = graph['node_to_face']; valid = counts[ids] > 0
    raw = np.zeros(len(ids), np.float64)
    np.divide(sums[ids], counts[ids], out=raw, where=valid)
    positives = raw[valid & graph['candidate_mask'] & (raw > 0)]
    scale = float(np.median(positives)) if len(positives) else 1.
    pixel_positive = counts[ids][valid & graph['candidate_mask']]
    pixel_scale = float(np.median(pixel_positive)) if len(pixel_positive) else 1.
    normalized = np.minimum(np.log1p(raw / scale), 5.)
    normalized_pixels = np.minimum(np.log1p(counts[ids] / pixel_scale), 5.)
    graph['node_features'] = np.column_stack((graph['node_features'], normalized, normalized_pixels, ~valid)).astype(np.float32)
    graph['texture_raw'] = np.where(valid, raw, np.nan)[:, None]
    graph['texture_valid'] = valid; graph['texture_pixel_count'] = counts[ids]
    graph['metadata']['texture_feature_version'] = FFT_FEATURE_VERSION
    graph['metadata']['texture_definition'] = FFT_DEFINITION
    graph['metadata']['candidate_info']['texture'] = {'feature_version': FFT_FEATURE_VERSION, 'cutoff': cutoff,
        'strength_scale': scale, 'pixel_count_scale': pixel_scale, 'valid_nodes': int(valid.sum()),
        'valid_pixels': int(counts.sum()), 'mean': float(raw[valid].mean()) if valid.any() else None,
        'min': float(raw[valid].min()) if valid.any() else None,
        'max': float(raw[valid].max()) if valid.any() else None, 'definition': FFT_DEFINITION}
    graph['metadata']['node_feature_names'] += ['fft_strength_log', 'fft_pixel_count_log', 'fft_missing']
    if detail:
        add_detail_features(graph, observations, detail_window)
    if detail_window == CAPACITY_WINDOW:
        add_uv_capacity(graph, observations, model)
    return graph


def _face_links(faces, covered, neighbors):
    from torch.nn import functional as F

    # Padding row handles invalid center IDs without indexing actual faces.
    lookup = torch.where(covered & torch.isfinite(faces), faces, len(neighbors)).long()
    return F.pad(neighbors, (0, 0, 0, 1), value=-1)[lookup]


def _paired_detail(prediction, target, faces, neighbors, finite, foreground, covered):
    from torch.nn import functional as F

    valid = finite & foreground & covered
    links = _face_links(faces, covered, neighbors)
    totals = torch.zeros_like(faces, dtype=torch.float32)
    pairs = torch.zeros_like(faces, dtype=torch.uint8)
    stats = {'in_bounds_pairs': 0}
    keys = ('nonfinite_pair', 'target_foreground_pair', 'mesh_coverage_pair',
            'face_pair', 'face_pair_on_otherwise_valid', 'nonfinite_error_pair')
    failures = torch.zeros(len(keys), device=faces.device, dtype=torch.int64)
    h, w = faces.shape
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        center = (slice(max(0, -dy), min(h, h - dy)), slice(max(0, -dx), min(w, w - dx)))
        neighbor = (slice(max(0, dy), min(h, h + dy)), slice(max(0, dx), min(w, w + dx)))
        neighbor_faces = faces[neighbor]
        allowed = ((faces[center] == neighbor_faces) |
                   ((neighbor_faces[..., None] == links[center]).any(-1) & (neighbor_faces >= 0)))
        valid_pixels = valid[center] & valid[neighbor]
        error = F.smooth_l1_loss(prediction[center] - prediction[neighbor],
                                 target[center] - target[neighbor], reduction='none', beta=1.).mean(-1)
        finite_error = torch.isfinite(error)
        accepted = valid_pixels & allowed & finite_error
        totals[center] += torch.where(accepted, error, 0)
        pairs[center] += accepted.to(pairs.dtype)
        stats['in_bounds_pairs'] += error.numel()
        rejected = [~(mask[center] & mask[neighbor]) for mask in (finite, foreground, covered)]
        failures += torch.stack([mask.sum() for mask in (*rejected, ~allowed, valid_pixels & ~allowed, ~finite_error)])
    observed = pairs > 0
    error = totals / pairs.clamp_min(1)
    stats.update(zip(keys, failures.cpu().tolist()))
    valid_centers, no_neighbors, valid_pairs = torch.stack([
        observed.sum(), (valid & ~observed).sum(), pairs.sum()]).cpu().tolist()
    stats.update(image_centers=h * w, out_of_bounds_pairs=8 * h * w - stats['in_bounds_pairs'],
                 valid_centers=valid_centers, valid_centers_without_pairs=no_neighbors, valid_pairs=valid_pairs)
    return error.cpu().numpy().reshape(-1), observed.cpu().numpy().reshape(-1), stats, pairs.cpu().numpy().reshape(-1)


def detail_observation(prediction, target, alpha, opacity, faces, *, neighbors=None, return_stats=False, window='same_face'):
    """Return flat center errors and validity, with diagnostics and pair counts in paired mode."""
    from torch.nn import functional as F

    prediction, target = prediction.detach().float(), target.detach().float()
    faces, alpha, opacity = (x.detach() for x in (faces, alpha, opacity))
    if (prediction.shape != target.shape or target.ndim != 3 or target.shape[-1] != 3 or
            any(x.shape != target.shape[:2] for x in (faces, alpha, opacity))):
        raise ValueError('Detail recovery requires matching RGB images, alpha and raster IDs')
    finite = (torch.isfinite(prediction).all(-1) & torch.isfinite(target).all(-1) &
              torch.isfinite(alpha) & torch.isfinite(opacity) & torch.isfinite(faces))
    foreground = alpha >= .999
    covered = (opacity >= .999) & (faces >= 0)
    if neighbors is not None:
        covered &= faces < len(neighbors)
    if is_paired_window(window):
        if neighbors is None:
            raise ValueError('Paired detail requires geometry adjacency')
        return _paired_detail(prediction, target, faces, neighbors, finite, foreground, covered)
    valid = finite & foreground & covered
    h, w = valid.shape
    errors = torch.zeros_like(alpha, dtype=torch.float32)
    mask = torch.zeros_like(valid)
    interior_count = max(h - 2, 0) * max(w - 2, 0)
    counts = dict(image_centers=h * w, image_border=h * w - interior_count, interior_centers=interior_count,
                  nonfinite_window=0, target_foreground_window=0, mesh_coverage_window=0, face_window=0,
                  face_window_on_otherwise_valid=0, nonfinite_error=0, valid_windows=0)
    if interior_count:
        center = faces[1:-1, 1:-1]
        allowed = torch.ones_like(center, dtype=torch.bool)
        adjacent = None
        if neighbors is not None:
            adjacent = _face_links(center, covered[1:-1, 1:-1], neighbors)
        for y in range(3):
            for x in range(3):
                neighbor = faces[y:y+h-2, x:x+w-2]
                match = neighbor == center
                if adjacent is not None:
                    match |= (neighbor[..., None] == adjacent).any(-1) & (neighbor >= 0)
                allowed &= match
        valid_stencil = _full_stencil(valid)[1:-1, 1:-1]
        interior = valid_stencil & allowed

        def highpass(rgb):
            rgb = torch.where(valid[..., None], rgb, 0).permute(2, 0, 1).unsqueeze(0)
            return rgb[:, :, 1:-1, 1:-1] - F.avg_pool2d(rgb, kernel_size=3, stride=1)

        loss = F.smooth_l1_loss(highpass(prediction), highpass(target), reduction='none', beta=1.).mean(1)[0]
        interior &= torch.isfinite(loss)
        errors[1:-1, 1:-1] = torch.where(interior, loss, 0)
        mask[1:-1, 1:-1] = interior
        if return_stats:
            failures = [~_full_stencil(condition)[1:-1, 1:-1] for condition in (finite, foreground, covered)]
            values = torch.stack([item.sum() for item in
                                  (*failures, ~allowed, valid_stencil & ~allowed, ~torch.isfinite(loss), interior)])
            keys = ('nonfinite_window', 'target_foreground_window', 'mesh_coverage_window', 'face_window',
                    'face_window_on_otherwise_valid', 'nonfinite_error', 'valid_windows')
            counts.update(zip(keys, values.cpu().tolist()))
    result = errors.cpu().numpy().reshape(-1), mask.cpu().numpy().reshape(-1)
    return (*result, counts) if return_stats else result


def add_detail_features(graph, observations, window='same_face'):
    sums = np.zeros(len(graph['face_to_node']), np.float64)
    counts = np.zeros(len(sums), np.int64)
    pairs = np.zeros(len(sums), np.int64) if is_paired_window(window) else None
    for obs in observations:
        faces, error, valid = np.asarray(obs[0]), np.asarray(obs[7]), np.asarray(obs[8], bool)
        if faces.shape != error.shape or faces.shape != valid.shape:
            raise ValueError('Detail feature and raster shape mismatch')
        valid = valid & (faces >= 0) & (faces < len(sums)) & np.isfinite(error)
        counts += np.bincount(faces[valid], minlength=len(sums))
        sums += np.bincount(faces[valid], weights=error[valid], minlength=len(sums))
        if pairs is not None:
            per_center = np.asarray(obs[10])
            if per_center.shape != faces.shape:
                raise ValueError('Detail pair count and raster shape mismatch')
            pairs += np.bincount(faces[valid], weights=per_center[valid], minlength=len(sums)).astype(np.int64)
    ids = graph['node_to_face']
    pixels = counts[ids]
    valid = pixels > 0
    raw = np.divide(sums[ids], pixels, out=np.zeros(len(ids), np.float64), where=valid)
    observed_candidates = graph['candidate_mask'] & valid
    positives = raw[observed_candidates & (raw > 0)]
    scale = float(np.median(positives)) if len(positives) else 1.
    pixel_scale = float(np.median(pixels[observed_candidates])) if observed_candidates.any() else 1.
    normalized = np.minimum(np.log1p(raw / scale), 5.)
    normalized_pixels = np.minimum(np.log1p(pixels / pixel_scale), 5.)
    graph['node_features'] = np.column_stack((graph['node_features'], normalized, normalized_pixels, ~valid)).astype(np.float32)
    graph.update(detail_raw=np.where(valid, raw, np.nan), detail_valid=valid, detail_pixel_count=pixels)
    if pairs is not None:
        graph['detail_pair_count'] = pairs[ids]
    metadata = graph['metadata']
    feature_version, _, _, definition = detail_versions(window)
    metadata['texture_feature_version'] = feature_version
    metadata['texture_definition'] = FFT_DEFINITION + '; ' + definition
    metadata['node_feature_names'] += ['detail_error_log', 'detail_pixel_count_log', 'detail_missing']
    window_counts = {}
    for obs in observations:
        if len(obs) > 9:
            for key, count in obs[9].items():
                window_counts[key] = window_counts.get(key, 0) + count
    candidate_count = int(graph['candidate_mask'].sum())
    observed_count = int(observed_candidates.sum())
    metadata['candidate_info']['detail'] = {
        'window': window, 'definition': definition, 'error_scale': scale, 'pixel_count_scale': pixel_scale,
        'candidate_faces': candidate_count, 'valid_candidate_faces': observed_count,
        'valid_candidate_fraction': observed_count / candidate_count if candidate_count else None,
        'window_counts': window_counts, 'window_filter_counts_overlap': True,
        'valid_nodes': int(valid.sum()), 'valid_pixels': int(pixels.sum()),
        'normalization': 'independent positive candidate medians (fallback 1), log1p clipped at 5',
    }
    if pairs is not None:
        detail = metadata['candidate_info']['detail']
        detail['valid_centers'] = int(pixels.sum())
        detail['valid_pairs'] = int(pairs[ids].sum())
        detail['pair_counts'] = detail.pop('window_counts')
        detail['pair_filter_counts_overlap'] = detail.pop('window_filter_counts_overlap')


def add_uv_capacity(graph, observations, model):
    from nerf.refinement_candidates import visibility_counts
    from nerf.uv_refinement import uv_triangle_areas

    if model is None or not model.uv_joint_enabled or not observations:
        raise ValueError('UV capacity requires a joint UV model and training-view observations')
    uv = model.uv_vertices.detach().cpu().numpy()
    faces = model.uv_faces.detach().cpu().numpy()
    ids = graph['node_to_face']
    if faces.shape != (len(graph['face_to_node']), 3):
        raise ValueError('UV corner indices must align with the geometry faces')
    indices = faces[ids]
    valid_indices = ((indices >= 0) & (indices < len(uv))).all(axis=1)
    areas = np.full(len(ids), np.nan)
    atlas_valid = np.zeros(len(ids), dtype=bool)
    rows = np.flatnonzero(valid_indices)
    corners = uv[indices[rows]]
    in_bounds = (np.isfinite(corners) & (corners >= 0) & (corners <= 1)).all(axis=(1, 2))
    rows = rows[in_bounds]
    areas[rows] = uv_triangle_areas(uv, indices[rows])
    atlas_valid[rows] = areas[rows] > 0
    height, width = model.uv_appearance.base_logits.shape[-2:]
    texel_area = np.where(atlas_valid, areas * (width * height), np.nan)
    _, pixels, view_counts = visibility_counts(observations, len(faces))
    screen_valid = pixels[ids] > 0
    screen = np.where(screen_valid, pixels[ids] / len(observations), np.nan)
    ratio_valid = atlas_valid & screen_valid
    ratio = np.divide(screen, np.maximum(texel_area, 1e-6),
                      out=np.full(len(ids), np.nan), where=ratio_valid)
    raw = np.column_stack((areas, texel_area, screen, ratio))
    normalized = np.minimum(np.log1p(np.nan_to_num(raw[:, 1:], nan=0.)), 16.)
    graph['node_features'] = np.column_stack(
        (graph['node_features'], normalized, ~atlas_valid, ~screen_valid)).astype(np.float32)
    graph.update(uv_capacity_raw=raw, uv_capacity_valid=np.column_stack((atlas_valid, screen_valid, ratio_valid)),
                 uv_capacity_visible_pixels=pixels[ids], uv_capacity_visible_views=view_counts[ids])
    metadata = graph['metadata']
    metadata['node_feature_names'] += ['uv_texel_area_log', 'screen_pixels_mean_log', 'screen_per_texel_area_log',
                                       'uv_capacity_missing', 'uv_screen_missing']
    candidates = graph['candidate_mask']
    metadata['candidate_info']['uv_capacity'] = {
        'definition': CAPACITY_DEFINITION, 'atlas_width': width, 'atlas_height': height,
        'selection_views': len(observations), 'candidate_faces': int(candidates.sum()),
        'valid_atlas_candidates': int((candidates & atlas_valid).sum()),
        'visible_candidates': int((candidates & screen_valid).sum()),
        'valid_ratio_candidates': int((candidates & ratio_valid).sum()),
    }
