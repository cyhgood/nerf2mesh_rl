from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from nerf.refinement_uv_alternation import _pinned, relax_uv, uv_safety_reason


def fan():
    vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [.5, .5, 0.]])
    faces = torch.tensor([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    uv = vertices[:, :2].clone()
    uv[4] = torch.tensor([.35, .4])
    model = SimpleNamespace(vertices=vertices, triangles=faces, uv_faces=faces.clone(),
                            uv_vertices=uv, vertices_offsets=torch.zeros_like(vertices))
    return model


def test_boundary_flip_and_chart_overlap():
    model = fan()
    uv = model.uv_vertices.numpy().astype(np.float64)
    faces = model.uv_faces.numpy()
    pinned = _pinned(faces, faces, len(uv))
    np.testing.assert_array_equal(pinned, [True, True, True, True, False])
    det = np.ones(len(faces))
    assert uv_safety_reason(uv, faces, det, pinned, uv) is None
    folded = uv.copy()
    folded[4] = [1, .5]
    assert uv_safety_reason(folded, faces, det, pinned, uv) == 'flipped_or_degenerate_uv'
    outside = uv.copy()
    outside[4, 0] = 1.1
    assert uv_safety_reason(outside, faces, det, pinned, uv) == 'outside_atlas'
    moved_seam = uv.copy()
    moved_seam[0] = [.05, .03]
    assert uv_safety_reason(moved_seam, faces, det, pinned, uv) == 'moved_chart_boundary_or_seam'
    overlapping = np.array([[0., 0.], [.9, 0.], [0., .9], [.1, .1], [.8, .1], [.1, .8]])
    assert uv_safety_reason(overlapping, np.arange(6).reshape(2, 3), np.ones(2),
                            np.ones(6, bool), overlapping) == 'uv_triangle_overlap'


def test_uv_step_decreases_energy_and_rejected_adam_step_rolls_back():
    model = fan()
    uv = model.uv_vertices.clone()
    observations = [(np.array([0, 1, 1]), np.array([0., .4, .6]))]
    result = relax_uv(model, observations, 2, .005)
    assert result['accepted'] == 2
    assert result['energy_after'] < result['energy_before']
    assert result['zero_error_faces'] == 1
    assert result['missing_faces'] == 2
    assert result['valid_pixels'] == 3
    torch.testing.assert_close(model.uv_vertices[:4], uv[:4], rtol=0, atol=0)
    model = fan()
    with mock.patch('nerf.refinement_uv_alternation.uv_safety_reason', side_effect=[None, 'uv_triangle_overlap']), \
         mock.patch.object(torch.optim.Adam, 'load_state_dict', autospec=True) as rollback:
        result = relax_uv(model, observations, 1, .005)
        assert rollback.call_args.args[1]['state'] == {}
    assert result['rejected'] == 1
    assert result['reasons'] == {'uv_triangle_overlap': 1}
    torch.testing.assert_close(model.uv_vertices, uv, rtol=0, atol=0)
