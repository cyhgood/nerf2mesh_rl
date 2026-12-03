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


def test_candidate_diagnostics_distinguish_degenerate_small_and_flipped_uv():
    from nerf.refinement_uv_repair import layout_diagnostics
    from nerf.refinement_uv_alternation import uv_safety_reason

    geometry = np.arange(12).reshape(4, 3)
    uv = np.array([[0, 0], [.1, 0], [.2, 0],
                   [0, 0], [.1, 0], [0, 1e-12],
                   [0, 0], [0, .1], [.1, 0],
                   [0, 0], [.1, 0], [0, .1]], dtype=np.float64)
    world = np.tile([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]], (4, 1))
    diagnostics = layout_diagnostics(world, geometry, uv, geometry, 512, np.ones(4))
    assert set(diagnostics) == {'degenerate_uv', 'uv_area_below_threshold', 'flipped_uv'}
    for reason, index in (('degenerate_uv', 0), ('uv_area_below_threshold', 1), ('flipped_uv', 2)):
        row, = diagnostics[reason]['examples']
        assert row['face_id'] == index
        assert row['area_3d'] == 1.
        np.testing.assert_array_equal(row['uv_coordinates'], uv[geometry[index]])
    assert diagnostics['degenerate_uv']['examples'][0]['signed_uv_area'] == 0.
    assert 0 < diagnostics['uv_area_below_threshold']['examples'][0]['signed_uv_area'] <= 5e-13
    assert diagnostics['flipped_uv']['examples'][0]['signed_uv_area'] < 0.
    single = uv[geometry[2]]
    assert uv_safety_reason(single, np.array([[0, 1, 2]]), None, np.ones(3, bool), single) is None
    assert uv_safety_reason(single, np.array([[0, 1, 2]]), np.ones(1), np.ones(3, bool), single) == 'flipped_uv'


def test_rewrap_exhaustion_reports_each_candidate_and_uses_normalized_fallbacks():
    from nerf.refinement_uv_repair import UVRepairError
    xy, faces = fan()
    invalid = xy.copy()
    invalid[4] = [.5, 0.]
    world = np.pad(xy, ((0, 0), (0, 1))) * 200
    model = SimpleNamespace(vertices=torch.as_tensor(world), triangles=torch.as_tensor(faces),
                            uv_vertices=torch.as_tensor(invalid), uv_faces=torch.as_tensor(faces),
                            uv_appearance=UVAppearance(4, 4), vertices_offsets=torch.zeros(5, 3))
    with mock.patch('nerf.refinement_uv_repair.unwrap_initial_uv', return_value=(invalid, faces, None)) as unwrap:
        with pytest.raises(UVRepairError, match='degenerate_uv') as caught:
            repair_uv_layout(SimpleNamespace(model=model))
    report = caught.value.diagnostics
    assert report['rejected_layouts'] == {'degenerate_uv': 4}
    assert report['attempts'][0]['face_issues']['degenerate_uv']['examples'][0]['face_id'] == 0
    for call in unwrap.call_args_list[-2:]:
        assert np.ptp(call.args[0], axis=0).max() == 1.
        assert call.kwargs['repair_max_cost'] == 1.


def test_local_repair_isolates_one_overlapping_face_and_keeps_rest_exact():
    from nerf.refinement_uv_repair import local_overlap_layout

    regular, fan_faces = fan()
    uv = np.vstack((regular * .2 + .04, [[.6, .6], [.75, .6], [.6, .75], [.63, .68]])).astype(np.float32)
    faces = np.vstack((fan_faces, [[5, 6, 7], [5, 6, 8]]))
    assert layout_issue(faces, uv, faces) == 'uv_triangle_overlap'
    diagnostics = {}
    repaired_uv, repaired_faces, tiles = local_overlap_layout(faces, uv, faces, 128, diagnostics)
    assert layout_issue(faces, repaired_uv, repaired_faces) is None
    assert diagnostics['overlap_pairs'] == 1
    assert diagnostics['selected_face_ids'] == [5]
    assert tiles[0]['face_id'] == 5
    np.testing.assert_array_equal(repaired_uv[:len(uv)], uv)
    np.testing.assert_array_equal(repaired_faces[:5], faces[:5])
    np.testing.assert_array_equal(repaired_faces[5], np.arange(len(uv), len(uv) + 3))

    model = SimpleNamespace(vertices=torch.tensor(np.pad(uv, ((0, 0), (0, 1)))),
                            triangles=torch.tensor(faces), uv_vertices=torch.tensor(uv),
                            uv_faces=torch.tensor(faces), uv_appearance=UVAppearance(128, 128),
                            vertices_offsets=torch.nn.Parameter(torch.zeros(len(uv), 3)))
    for key in ('encoder_color', 'color_net', 'specular_net'):
        setattr(model, key, torch.nn.Linear(1, 1).requires_grad_(False))
    optimizer = torch.optim.Adam([model.vertices_offsets, *model.uv_appearance.parameters()])
    trainer = SimpleNamespace(model=model, optimizer=optimizer)
    baked = (torch.tensor(repaired_uv), torch.tensor(repaired_faces), UVAppearance(128, 128), {})
    with mock.patch('nerf.refinement_uv_repair.unwrap_initial_uv', return_value=(uv, faces, None)) as unwrap, \
         mock.patch('nerf.refinement_uv_repair.rebake_uv_appearance', return_value=baked) as bake:
        report = repair_uv_layout(trainer)
    unwrap.assert_called_once()  # Legacy probe only; no full re-unwrap for the repair.
    assert bake.call_args.kwargs['tiles'] == tiles
    assert report['version'] == 'local_overlap_tiles_rebake_v1'
    np.testing.assert_array_equal(model.triangles.numpy(), faces)


def test_local_rebake_keeps_texels_outside_reserved_region(monkeypatch):
    import sys
    from nerf.refinement_uv_repair import rebake_uv_appearance

    uv, faces = fan()
    source = UVAppearance(4, 4)
    with torch.no_grad():
        source.base_logits[..., 0, 0] = .3
        source.direction_coefficients[..., 0, 0] = -.4
    model = SimpleNamespace(uv_appearance=source, vertices=torch.zeros(5, 3), glctx=None,
                            uv_vertices=torch.from_numpy(uv), uv_faces=torch.from_numpy(faces))
    raster = torch.zeros(1, 4, 4, 4)
    raster[0, 2, 2, 3] = 1
    lookup = torch.full((1, 4, 4, 2), .125)
    dr = SimpleNamespace(rasterize=lambda *args: (raster, None), interpolate=lambda *args: (lookup, None))
    monkeypatch.setitem(sys.modules, 'nvdiffrast', SimpleNamespace(torch=dr))
    monkeypatch.setitem(sys.modules, 'nvdiffrast.torch', dr)
    _, _, atlas, _ = rebake_uv_appearance(model, uv, faces, tiles=[{'face_id': 0, 'xywh': [2, 2, 2, 2]}])
    outside = torch.ones(4, 4, dtype=torch.bool)
    outside[2:, 2:] = False
    for original, patched, value in ((source.base_logits, atlas.base_logits, .3),
                                     (source.direction_coefficients, atlas.direction_coefficients, -.4)):
        torch.testing.assert_close(patched[..., outside], original[..., outside], rtol=0, atol=0)
        torch.testing.assert_close(patched[..., 2:, 2:], torch.full_like(patched[..., 2:, 2:], value))
    with pytest.raises(ValueError, match='no texels for face 1'):
        rebake_uv_appearance(model, uv, faces, tiles=[{'face_id': 1, 'xywh': [2, 2, 2, 2]}])
