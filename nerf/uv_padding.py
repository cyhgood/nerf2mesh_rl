"""Nearest-neighbour UV texture padding with explicit shape checks."""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import cKDTree


def quantize_uv_features(feats):
    feats = np.asarray(feats)
    if feats.ndim != 3 or feats.shape[2] != 6 or min(feats.shape[:2]) < 1:
        raise ValueError('UV feats must have shape [H, W, 6] with positive H and W; got {}'.format(feats.shape))
    if not np.isfinite(feats).all():
        raise ValueError('UV texture features contain nonfinite values before quantization')
    return (np.clip(feats, 0, 1) * 255).astype(np.uint8)


def pad_uv_features(feats, mask, neighbors_factory=cKDTree):
    feats, mask = np.asarray(feats), np.asarray(mask)
    if feats.ndim != 3 or feats.shape[2] != 6 or min(feats.shape[:2]) < 1:
        raise ValueError('UV feats must have shape [H, W, 6] with positive H and W; got {}'.format(feats.shape))
    if mask.ndim != 2 or mask.shape != feats.shape[:2] or mask.dtype != np.bool_:
        raise ValueError('UV mask must be boolean [H, W] matching feats; got shape {} dtype {}'.format(mask.shape, mask.dtype))
    if not np.isfinite(feats).all():
        raise ValueError('UV feats contain nonfinite values')
    if not mask.any():
        raise ValueError('UV rasterization produced an empty mask; cannot export texture')
    inpaint_region = binary_dilation(mask, iterations=3) & ~mask
    search_region = mask & ~binary_erosion(mask, iterations=2)
    search_coords = np.column_stack(np.nonzero(search_region))
    inpaint_coords = np.column_stack(np.nonzero(inpaint_region))
    if search_coords.ndim != 2 or search_coords.shape[1] != 2 or inpaint_coords.ndim != 2 or inpaint_coords.shape[1] != 2:
        raise ValueError('UV coordinates must be [N, 2]; search={}, inpaint={}'.format(search_coords.shape, inpaint_coords.shape))
    stats = {'feats_shape': list(feats.shape), 'mask_shape': list(mask.shape),
             'search_coords_shape': list(search_coords.shape), 'inpaint_coords_shape': list(inpaint_coords.shape),
             'indices_shape': None, 'covered_pixels': int(mask.sum())}
    if not len(inpaint_coords):
        return feats, stats
    if not len(search_coords):
        raise ValueError('UV padding has {} target pixels but no covered source pixels'.format(len(inpaint_coords)))
    neighbors = neighbors_factory(search_coords)
    distances, indices = neighbors.query(inpaint_coords, k=[1])
    indices, distances = np.asarray(indices), np.asarray(distances)
    stats['indices_shape'] = list(indices.shape)
    if (indices.shape != (len(inpaint_coords), 1) or distances.shape != indices.shape or
            not np.issubdtype(indices.dtype, np.integer) or not np.isfinite(distances).all() or
            np.any(indices < 0) or np.any(indices >= len(search_coords))):
        raise ValueError('Invalid UV nearest-neighbor result: indices={}, distances={}, sources={}, targets={}'.format(
            indices.shape, distances.shape, len(search_coords), len(inpaint_coords)))
    feats[tuple(inpaint_coords.T)] = feats[tuple(search_coords[indices[:, 0]].T)]
    return feats, stats
