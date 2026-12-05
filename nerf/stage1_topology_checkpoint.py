"""Capture the non-buffer Stage 1 mesh along with its accumulated face errors."""
import numpy as np
import torch
from torch import nn


def capture_topology(model):
    parent = getattr(model, 'parent_face_id', None)
    return {'vertices': model.vertices.detach().cpu().clone(),
            'triangles': model.triangles.detach().cpu().clone(),
            'v_cumsum': np.asarray(model.v_cumsum).copy(),
            'f_cumsum': np.asarray(model.f_cumsum).copy(),
            'triangles_errors': model.triangles_errors.detach().cpu().clone(),
            'triangles_errors_cnt': model.triangles_errors_cnt.detach().cpu().clone(),
            'parent_face_id': None if parent is None else parent.detach().cpu().clone()}


def restore_topology(model, topology, offset, device):
    v, f = topology['vertices'], topology['triangles']
    vc, fc = np.asarray(topology['v_cumsum']), np.asarray(topology['f_cumsum'])
    errors, counts = topology['triangles_errors'], topology['triangles_errors_cnt']
    parent = topology.get('parent_face_id')
    if (v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or
            offset.shape != v.shape or errors.shape != (len(f),) or counts.shape != (len(f),) or
            not torch.isfinite(v).all() or not torch.isfinite(offset).all() or
            not torch.isfinite(errors).all() or not torch.isfinite(counts).all() or
            (len(f) and (int(f.min()) < 0 or int(f.max()) >= len(v))) or
            len(vc) != len(fc) or len(vc) < 2 or vc[0] != 0 or fc[0] != 0 or
            vc[-1] != len(v) or fc[-1] != len(f) or
            np.any(np.diff(vc) < 0) or np.any(np.diff(fc) < 0) or
            (parent is not None and parent.shape != (len(f),))):
        raise ValueError('Invalid Stage 1 checkpoint mesh topology or vertex offsets')
    model.vertices = v.to(device).contiguous()
    model.triangles = f.to(device).int().contiguous()
    model.vertices_offsets = nn.Parameter(torch.zeros_like(model.vertices))
    model.v_cumsum, model.f_cumsum = vc.copy(), fc.copy()
    model.triangles_errors = errors.to(device).contiguous()
    model.triangles_errors_cnt = counts.to(device).contiguous()
    model.parent_face_id = None if parent is None else parent.to(device)
    model.triangles_errors_id = None
