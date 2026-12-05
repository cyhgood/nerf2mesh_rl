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
    assert uv_safety_reason(folded, faces, det, pinned, uv) == 'degenerate_uv'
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


def test_rgb_objective_backpropagates_through_atlas_sampling_and_keeps_fixed_state():
    from nerf.refinement_uv_alternation import _freeze, _rgb_objective
    from nerf.uv_refinement import UVAppearance, shade_uv_fragments

    model = fan()
    model.vertices_offsets.requires_grad_(True)
    model.uv_appearance = UVAppearance(8, 8)
    with torch.no_grad():
        model.uv_appearance.base_logits.copy_(torch.linspace(-2., 2., 8).view(1, 1, 1, 8).expand(1, 3, 8, 8))
        model.uv_appearance.direction_coefficients.fill_(.125)
    raster = torch.tensor([[[[.2, .3, 0., 1.]]]])
    direction = torch.tensor([[[1., 0., 0.]]])

    def interpolate(values, raster, faces):
        return (values[0, faces.long()[0]] * torch.tensor([[.2], [.3], [.5]])).sum(0).reshape(1, 1, 1, 2), None

    def evaluate(data):
        rgb = shade_uv_fragments(model.uv_appearance, model.uv_vertices, model.uv_faces, raster, direction, interpolate)
        return rgb, None, torch.full_like(rgb, .9), None

    trainer = SimpleNamespace(model=model, eval_step=evaluate)
    dataset = SimpleNamespace(collate=lambda views: {'H': 1, 'W': 1, 'images': torch.ones(1, 4)})
    uv = model.uv_vertices.clone()
    fixed = [model.vertices_offsets, *model.uv_appearance.parameters()]
    expected = [tensor.detach().clone() for tensor in fixed]
    rgb_loss = _rgb_objective(trainer, dataset, [0])
    with _freeze(fixed):
        result = relax_uv(model, [(np.array([0]), np.array([.2]))], 2, .005,
                          rgb_loss=rgb_loss, distortion_weight=.001)
    assert result['accepted'] > 0
    assert result['attempt_losses'][0]['rgb_gradient_max_abs'] > 0
    assert result['loss_after']['rgb'] < result['loss_before']['rgb']
    assert result['loss_after']['objective'] < result['loss_before']['objective']
    assert result['uv_displacement']['changed_vertices'] == 1
    for tensor, before in zip(fixed, expected):
        torch.testing.assert_close(tensor, before, atol=0, rtol=0)
        assert tensor.grad is None
    torch.testing.assert_close(model.uv_vertices[:4], uv[:4], atol=0, rtol=0)


def test_rgb_disconnected_rejects_without_uv_change():
    model = fan()
    before = model.uv_vertices.clone()
    result = relax_uv(model, [], 1, .01, rgb_loss=lambda uv: torch.tensor(.1), distortion_weight=.01)
    assert result['reasons'] == {'rgb_uv_gradient_disconnected': 1}
    assert result['accepted'] == 0
    torch.testing.assert_close(model.uv_vertices, before, atol=0, rtol=0)


def test_rgb_failure_during_candidate_render_restores_uv_and_adam():
    model = fan()
    before = model.uv_vertices.clone()
    calls = 0

    def render_loss(uv):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError('test renderer failure')
        return (uv[4, 0] - .6).square()

    with mock.patch.object(torch.optim.Adam, 'load_state_dict', autospec=True) as rollback:
        result = relax_uv(model, [], 1, .005, rgb_loss=render_loss, distortion_weight=.001)
    assert result['attempted'] == result['rejected'] == 1
    assert result['reasons'] == {'rgb_uv_runtime_error': 1}
    assert rollback.call_args.args[1]['state'] == {}
    torch.testing.assert_close(model.uv_vertices, before, atol=0, rtol=0)


def test_gradient_diagnostics_does_not_change_step_or_rng():
    def objective(uv):
        return (uv[4] - torch.tensor([.6, .7])).square().sum()

    observations = [(np.array([0, 1]), np.array([.1, .2]))]
    models = [fan(), fan()]
    torch.manual_seed(101)
    before = torch.get_rng_state().clone()
    plain = relax_uv(models[0], observations, 2, .005, rgb_loss=objective, distortion_weight=.01)
    after_plain = torch.get_rng_state().clone()
    torch.set_rng_state(before)
    diagnosed = relax_uv(models[1], observations, 2, .005, rgb_loss=objective,
                         distortion_weight=.01, gradient_diagnostics=True)
    torch.testing.assert_close(models[0].uv_vertices, models[1].uv_vertices, rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), after_plain, rtol=0, atol=0)
    assert plain['loss_after'] == diagnosed['loss_after']
    for step in diagnosed['attempt_losses']:
        gradient = step['gradient_diagnostics']
        assert gradient['finite'] and gradient['movable_vertices'] == 1
        assert gradient['rgb_l2'] > 0 and gradient['weighted_distortion_l2'] > 0
        assert -1 <= gradient['cosine'] <= 1
        assert np.isfinite(gradient['rgb_dot_accepted_displacement'])
        assert np.isfinite(gradient['distortion_dot_accepted_displacement'])


def test_rejected_gradient_step_has_no_accepted_displacement():
    model = fan()
    with mock.patch('nerf.refinement_uv_alternation.uv_safety_reason', side_effect=[None, 'uv_triangle_overlap']):
        result = relax_uv(model, [], 1, .005, rgb_loss=lambda uv: (uv[4] - .7).square().sum(),
                          distortion_weight=.01, gradient_diagnostics=True)
    diagnostic = result['attempt_losses'][0]['gradient_diagnostics']
    assert result['rejected'] == 1
    assert diagnostic['rgb_dot_accepted_displacement'] is None
    assert diagnostic['distortion_dot_accepted_displacement'] is None


def test_rgb_nonincrease_rejects_despite_falling_joint_objective():
    objective = lambda uv: .01 * uv[4, 0]
    baseline, constrained = fan(), fan()
    initial = constrained.uv_vertices.clone()
    unguarded = relax_uv(baseline, [], 1, .005, rgb_loss=objective, distortion_weight=1.)
    assert unguarded['accepted'] == 1
    assert unguarded['loss_after']['objective'] < unguarded['loss_before']['objective']
    assert unguarded['loss_after']['rgb'] > unguarded['loss_before']['rgb']
    with mock.patch.object(torch.optim.Adam, 'load_state_dict', autospec=True) as rollback:
        guarded = relax_uv(constrained, [], 1, .005, rgb_loss=objective,
                           distortion_weight=1., rgb_tolerance=0.)
    assert guarded['reasons'] == {'rgb_loss_increased': 1}
    assert guarded['accepted'] == 0 and guarded['rejected'] == 1
    assert guarded['loss_after'] == guarded['loss_before']
    assert rollback.call_args.args[1]['state'] == {}
    torch.testing.assert_close(constrained.uv_vertices, initial, atol=0, rtol=0)

    allowed = relax_uv(fan(), [], 1, .005, rgb_loss=objective,
                       distortion_weight=1., rgb_tolerance=.001)
    assert allowed['accepted'] == 1
    assert allowed['rgb_nonincrease_tolerance'] == .001


def test_rgb_nonincrease_allows_improvement_and_rejects_invalid_tolerances():
    import pytest
    result = relax_uv(fan(), [], 1, .005, rgb_loss=lambda uv: (uv[4, 0] - .7).square(),
                      distortion_weight=.001, rgb_tolerance=0.)
    assert result['accepted'] == 1
    assert result['loss_after']['rgb'] < result['loss_before']['rgb']
    for bad in (-1., float('nan')):
        with pytest.raises(ValueError, match='tolerance'):
            relax_uv(fan(), [], 1, .005, rgb_loss=lambda uv: uv.sum(), rgb_tolerance=bad)


def test_rgb_fallback_from_rollback_and_distortion_cap():
    objective = lambda uv: .01 * uv[4, 0]
    model = fan()
    initial = model.uv_vertices.clone()
    result = relax_uv(model, [], 1, .005, rgb_loss=objective, distortion_weight=1.,
                      rgb_tolerance=0., fallback_ratio=1.01)
    assert result['reasons']['rgb_loss_increased'] == 1
    assert result['fallback_attempted'] == result['fallback_accepted'] == 1
    assert result['loss_after']['rgb'] < result['loss_before']['rgb']
    assert result['loss_after']['distortion'] <= result['loss_before']['distortion'] * 1.01
    assert model.uv_vertices[4, 0] < initial[4, 0]
    torch.testing.assert_close(model.uv_vertices[:4], initial[:4], atol=0, rtol=0)
    constrained = fan()
    rejected = relax_uv(constrained, [], 1, .005, rgb_loss=objective, distortion_weight=1.,
                        rgb_tolerance=0., fallback_ratio=1.)
    assert rejected['fallback_rejected'] == 1
    assert rejected['reasons']['fallback_distortion_limit'] == 1
    torch.testing.assert_close(constrained.uv_vertices, initial, atol=0, rtol=0)


def test_fallback_unsafe_candidate_restores_state():
    model = fan()
    original = model.uv_vertices.clone()
    with mock.patch('nerf.refinement_uv_alternation.uv_safety_reason',
                    side_effect=[None, None, 'uv_triangle_overlap']):
        result = relax_uv(model, [], 1, .005, rgb_loss=lambda uv: .01 * uv[4, 0],
                          rgb_tolerance=0., fallback_ratio=1.1)
    assert result['fallback_rejected'] == 1
    assert result['reasons']['uv_triangle_overlap'] == 1
    torch.testing.assert_close(model.uv_vertices, original, rtol=0, atol=0)


def test_lbfgs_backtracking_accepts_safe_decrease_and_rolls_back_rejected_steps():
    model = fan()
    initial = model.uv_vertices.clone()
    result = relax_uv(model, [(np.array([0, 1]), np.array([.1, .4]))], 2, .01, solver='lbfgs')
    assert result['accepted'] > 0
    assert result['energy_after'] < result['energy_before']
    assert result['line_search'][0]['candidates'][-1]['reason'] is None
    assert result['line_search'][0]['candidates'][0]['step_size'] == result['line_search'][0]['feasible_step']['initial_step']
    assert 'endpoints only' in result['feasibility']
    torch.testing.assert_close(model.uv_vertices[:4], initial[:4], rtol=0, atol=0)

    model = fan()
    with mock.patch('nerf.refinement_uv_alternation.uv_safety_reason',
                    side_effect=[None] + ['uv_triangle_overlap'] * 12):
        rejected = relax_uv(model, [], 1, .01, solver='lbfgs')
    assert rejected['reasons'] == {'no_acceptable_step': 1}
    assert len(rejected['line_search'][0]['candidates']) == 12
    assert all(row['reason'] == 'uv_triangle_overlap' for row in rejected['line_search'][0]['candidates'])
    torch.testing.assert_close(model.uv_vertices, initial, rtol=0, atol=0)


def test_feasible_step_bounds_boundary_and_first_area_crossing():
    from nerf.refinement_uv_alternation import uv_feasible_step, UV_MIN_ABS_DETERMINANT
    faces = np.array([[0, 1, 2]])
    uv = np.array([[.2, .2], [.8, .2], [.2, .8]])
    direction = np.array([[0., 0.], [1., 0.], [0., 0.]])
    bound = uv_feasible_step(uv, direction, faces, 1.)
    assert bound['reason'] == 'atlas_boundary' and bound['vertex'] == 1
    assert np.isclose(bound['upper_bound'], .2)
    assert np.isclose(bound['initial_step'], .198)

    # Both moving edges reverse, so the endpoint can have the original
    # orientation after passing through a degenerate triangle twice.
    direction = np.array([[0., 0.], [-1., 0.], [0., -2.]])
    bound = uv_feasible_step(uv, direction, faces, 1.)
    assert bound['reason'] == 'triangle_area' and bound['face'] == 0
    assert bound['upper_bound'] < .3
    candidate = uv + bound['initial_step'] * direction
    edges = candidate[faces[0, 1:]] - candidate[faces[0, 0]]
    assert np.linalg.det(edges) > UV_MIN_ABS_DETERMINANT

    # A linear signed-area trajectory has the same threshold semantics.
    direction = np.array([[0., 0.], [0., 0.], [0., -1.]])
    bound = uv_feasible_step(uv, direction, faces, 1.)
    assert bound['reason'] == 'triangle_area'
    assert np.isclose(bound['upper_bound'], .6)


def test_lbfgs_failed_later_search_keeps_prior_accepted_update():
    model = fan()
    baseline = fan()
    one = relax_uv(baseline, [], 1, .01, solver='lbfgs')
    assert one['accepted'] == 1
    with mock.patch('nerf.refinement_uv_alternation.uv_safety_reason',
                    side_effect=[None, None] + ['uv_triangle_overlap'] * 12):
        result = relax_uv(model, [], 2, .01, solver='lbfgs')
    assert result['accepted'] == 1 and result['rejected'] == 1
    assert result['stage_status'] == 'updated'
    torch.testing.assert_close(model.uv_vertices, baseline.uv_vertices, rtol=0, atol=0)
