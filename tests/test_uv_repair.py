from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from nerf.refinement_uv_repair import layout_issue, repair_uv_layout
from nerf.uv_refinement import UVAppearance, unwrap_initial_uv


def fan():
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]], dtype=np.float32)
    return xy, np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])


def test_real_xatlas_repair_options_keep_corner_indices():
    pytest.importorskip('xatlas')
    xy, faces = fan()
    world = np.pad(xy, ((0, 0), (0, 1)))
    uv, corners, mapping = unwrap_initial_uv(world, faces, repair_resolution=128)
    np.testing.assert_array_equal(mapping[corners], faces)
    assert layout_issue(faces, uv, corners) is None


def test_repair_rejects_overlap_then_keeps_geometry_adam_and_scheduler():
    xy, faces = fan()
    folded = xy.copy()
    folded[4] = [1., .45]
    assert layout_issue(faces, folded, faces) is not None
    model = SimpleNamespace(vertices=torch.as_tensor(np.pad(xy, ((0, 0), (0, 1)))),
                            triangles=torch.as_tensor(faces), uv_vertices=torch.as_tensor(folded),
                            uv_faces=torch.as_tensor(faces), uv_appearance=UVAppearance(4, 4),
                            vertices_offsets=torch.nn.Parameter(torch.zeros(5, 3)))
    for key in ('encoder_color', 'color_net', 'specular_net'):
        setattr(model, key, torch.nn.Linear(1, 1).requires_grad_(False))
    optimizer = torch.optim.Adam([model.vertices_offsets, *model.uv_appearance.parameters()])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
    loss = sum(parameter.sum() for parameter in optimizer.param_groups[0]['params'])
    loss.backward()
    optimizer.step()
    scheduler.step()
    geometry_state = optimizer.state[model.vertices_offsets]
    old = model.uv_appearance
    patched = UVAppearance(4, 4)
    trainer = SimpleNamespace(model=model, optimizer=optimizer, lr_scheduler=scheduler)
    with mock.patch('nerf.refinement_uv_repair.unwrap_initial_uv',
                    side_effect=[(folded, faces, None), (folded, faces, None), (xy, faces, None)]), \
         mock.patch('nerf.refinement_uv_repair.rebake_uv_appearance',
                    return_value=(torch.as_tensor(xy), torch.as_tensor(faces), patched, {})):
        report = repair_uv_layout(trainer)
    assert report['chart_iterations'] == 8
    assert report['rejected_layouts']
    assert report['legacy_xatlas_source_probe']['uv_exact_match']
    assert report['repaired_layout_issue'] is None
    assert int(optimizer.state[model.vertices_offsets]['step']) == 1
    assert optimizer.state[model.vertices_offsets] is geometry_state
    assert scheduler.last_epoch == 1
    assert model.uv_appearance is patched
    assert all(parameter not in optimizer.state for parameter in (*old.parameters(), *patched.parameters()))


def test_rebake_transfers_base_and_directional_tensors(monkeypatch):
    import sys
    from nerf.refinement_uv_repair import rebake_uv_appearance

    uv, faces = fan()
    source = UVAppearance(2, 2)
    with torch.no_grad():
        source.base_logits[0, :, 0, 0] = .3
        source.direction_coefficients[0, :, 0, 0] = -.4
    model = SimpleNamespace(uv_appearance=source, vertices=torch.zeros(5, 3), glctx=None,
                            uv_vertices=torch.from_numpy(uv), uv_faces=torch.from_numpy(faces))
    raster = torch.zeros(1, 2, 2, 4)
    raster[0, 0, 0, 3] = 1
    lookup = torch.full((1, 2, 2, 2), .25)

    def interpolate(values, sampled_raster, indices):
        torch.testing.assert_close(values[0], model.uv_vertices)
        torch.testing.assert_close(indices, model.uv_faces.int())
        assert sampled_raster is raster
        return lookup, None

    dr = SimpleNamespace(rasterize=lambda *args: (raster, None), interpolate=interpolate)
    monkeypatch.setitem(sys.modules, 'nvdiffrast', SimpleNamespace(torch=dr))
    monkeypatch.setitem(sys.modules, 'nvdiffrast.torch', dr)
    _, _, rebaked, stats = rebake_uv_appearance(model, uv, faces)
    torch.testing.assert_close(rebaked.base_logits, torch.full_like(rebaked.base_logits, .3))
    torch.testing.assert_close(rebaked.direction_coefficients, torch.full_like(rebaked.direction_coefficients, -.4))
    assert stats['rasterized_texels'] == 1
