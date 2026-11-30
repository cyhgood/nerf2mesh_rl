"""Target-only full-image high-frequency observations, never used as a loss."""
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


def add_fft_features(graph, observations, cutoff):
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
    return graph
