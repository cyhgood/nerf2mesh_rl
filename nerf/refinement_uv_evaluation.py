"""Short, independent continuations of one joint UV Stage 1 bootstrap."""
import hashlib
import json
import os
import time

import numpy as np
import torch

from nerf.refinement_candidates import CategoricalFaceDecisions, remap_vertex_ema, visibility_counts
from nerf.refinement_experiment import _train_branch
from nerf.refinement_fft import CAPACITY_WINDOW, add_fft_features
from nerf.refinement_gnn import RankedFFTFacePolicy, policy_graph_state
from nerf.refinement_graph import build_face_graph
from nerf.refinement_multibranch import _save_json, full_frame_metrics, load_trajectory_policy
from nerf.refinement_multiround import _areas, _observe_silhouette, _save
from nerf.refinement_rl import file_sha256
from nerf.stage1_topology_checkpoint import capture_topology
from nerf.uv_refinement import capture_uv_state, refine_uv_transaction, restore_uv_bootstrap


_LIVE_STATE_KEYS = ('model', 'stage1_topology', 'uv_state', 'mesh_optimizer',
                    'mesh_scheduler', 'scaler', 'global_step')


def _state_hash(value):
    """Hash contents without depending on serialized tensor storage identities."""
    digest = hashlib.sha256()

    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            visit(('tensor', str(tensor.dtype), tuple(tensor.shape)))
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            visit(('array', str(item.dtype), item.shape))
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            visit(('dict', len(item)))
            for key in sorted(item):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(json.dumps([type(item).__name__, len(item)]).encode())
            for child in item:
                visit(child)
        else:
            digest.update(json.dumps([item], allow_nan=False).encode())

    visit(value)
    return digest.hexdigest()


def _live_state(trainer):
    model = trainer.model
    return dict(model=model.state_dict(), stage1_topology=capture_topology(model),
                uv_state=capture_uv_state(model), mesh_optimizer=trainer.optimizer.state_dict(),
                mesh_scheduler=trainer.lr_scheduler.state_dict(), scaler=trainer.scaler.state_dict(),
                global_step=trainer.global_step)


def _parameter_change(before, after):
    delta = (after.detach() - before).abs()
    if not torch.isfinite(delta).all():
        raise RuntimeError('Nonfinite result in UV short evaluation')
    return {'changed_values': int(torch.count_nonzero(delta).item()), 'max_abs': float(delta.max().item()) if delta.numel() else 0.}


def _select(trainer, dataset, views, method, policy, vertex_state, budget, rng):
    model = trainer.model
    observations = _observe_silhouette(trainer, dataset, views, training_dataset=True,
                                       fft_cutoff=policy.fft_cutoff if method == 'fft_ppo' else None,
                                       fft_detail=method == 'fft_ppo' and policy.fft_detail,
                                       detail_window=policy.detail_window)
    sums, pixels, counts = visibility_counts(observations, len(model.triangles))
    vertices = (model.vertices + model.vertices_offsets.detach()).cpu().numpy()
    triangles = model.triangles.cpu().numpy()
    settings = policy.candidate_settings
    if method == 'fft_ppo':
        graph, ids, features, _ = build_face_graph(
            vertices, triangles, sums, pixels, counts, len(views), vertex_state['ema'], vertex_state['seen'],
            budget, budget, settings['fraction'], settings['min_area'], settings['self_loops'])
        add_fft_features(graph, observations, policy.fft_cutoff, detail=policy.fft_detail, detail_window=policy.detail_window, model=model)
        decisions = CategoricalFaceDecisions(policy, ids, features, budget, policy_graph_state(graph),
                                             deterministic=True, allow_stop=policy.allow_stop)
        info = graph['metadata']['candidate_info']
        detail = info.get('detail')
        if 'uv_capacity' in info:
            detail = dict(detail, uv_capacity=info['uv_capacity'])
        return ids, decisions, detail
    areas = _areas(vertices, triangles)
    ids = np.flatnonzero((pixels > 0) & np.isfinite(sums) & np.isfinite(areas) & (areas > settings['min_area']))
    if method == 'high_error':
        return ids[np.lexsort((ids, -(sums[ids] / pixels[ids])))], None, None
    return rng.permutation(ids), None, None


def _refine(trainer, order, decisions, budget, vertex_state, validate_area=False):
    model = trainer.model
    if not len(order):
        return 0, 0, None, []
    optimizer = trainer.optimizer
    old_vertex = model.vertices_offsets
    untouched = [(p, optimizer.state.get(p)) for group in optimizer.param_groups
                 for p in group['params'] if p is not old_vertex]
    scheduler_hash = _state_hash(trainer.lr_scheduler.state_dict())
    candidates = np.zeros(len(model.triangles), dtype=bool)
    candidates[order] = True
    result = refine_uv_transaction(model, optimizer, candidates, candidate_order=order,
                                   max_added_faces=budget, decision_fn=decisions, validate_area=validate_area)
    live = {id(p) for group in optimizer.param_groups for p in group['params']}
    if (_state_hash(trainer.lr_scheduler.state_dict()) != scheduler_hash or
            any(id(p) not in live or optimizer.state.get(p) is not state for p, state in untouched)):
        raise RuntimeError('UV refinement modified scheduler or unrelated optimizer state')
    event = result['event']
    actual = len(model.triangles) - len(candidates)
    if not 0 <= actual <= budget or actual != event['added_faces']:
        raise RuntimeError('UV topology does not match the recorded face budget')
    vertex_state['ema'], vertex_state['seen'], _ = remap_vertex_ema(
        vertex_state['ema'], vertex_state['seen'], event, len(model.vertices))
    return actual, event['considered_count'], result['optimizer_migration'], [
        int(face) for face in event['requested_faces'] if event['request_status'].get(int(face)) == 'executed']


def run_uv_comparison(trainer, train_data, val_data, checkpoint, *, atlas_trial=None, alternation_test_data=None):
    started_run = time.perf_counter()
    opt, model = trainer.opt, trainer.model
    from nerf.refinement_scaler import validate_scaler_compatibility
    validate_scaler_compatibility(trainer, checkpoint, 'UV comparison bootstrap')
    rounds, steps, budget = opt.refine_multibranch_rounds, opt.refine_experiment_steps, opt.refine_face_budget
    seeds = opt.refine_random_seeds
    selection, evaluation = opt.refine_selection_views, opt.refine_evaluation_views
    if min(rounds, steps, budget) < 1 or len(seeds) != 1 or not 0 <= seeds[0] < 2**32:
        raise ValueError('UV evaluation requires positive rounds, steps and budget and one valid random seed')
    for dataset, views in ((train_data, selection), (val_data, evaluation)):
        if (dataset.images is None or not views or len(set(views)) != len(views) or
                any(not 0 <= i < len(dataset.poses) for i in views)):
            raise ValueError('UV evaluation requires unique training selection and validation views with ground truth')

    alt_compare = getattr(opt, 'refine_uv_alternation_compare', False)
    rgb_compare = getattr(opt, 'refine_uv_rgb_compare', False)
    lbfgs_compare = getattr(opt, 'refine_uv_lbfgs_compare', False)
    if alt_compare:
        if (alternation_test_data is None or alternation_test_data.images is None or
                not 0 <= opt.refine_uv_test_view < len(alternation_test_data.poses)):
            raise ValueError('A valid fixed test view with ground truth is required')
        x, y, w, h = opt.refine_uv_test_crop
        test_geometry = alternation_test_data.collate([opt.refine_uv_test_view])
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > test_geometry['W'] or y + h > test_geometry['H']:
            raise ValueError('Fixed test crop must lie inside the test view')
        del test_geometry
        from nerf.refinement_uv_alternation import train_uv_alternating

    bootstrap_hash, mesh_hash, policy_hash = map(file_sha256, (opt.refine_fft_bootstrap, opt.mesh, opt.refine_multibranch_policy))
    source_hash = bootstrap_hash if atlas_trial is None else atlas_trial['actor_bootstrap_sha256']
    episode_compare = getattr(opt, 'refine_uv_episode_compare', False)
    if episode_compare:
        from nerf.refinement_uv_episode_actor import load_episode_actor
        policy, episode_evidence = load_episode_actor(trainer, opt.refine_multibranch_policy,
                                                      opt.refine_ppo_source_manifest, opt.refine_fft_bootstrap)
        source = episode_evidence['source']
        if (source['mesh_sha256'] != mesh_hash or source['stage0_sha256'] != checkpoint['stage0_sha256'] or
                source['dataset'] != os.path.realpath(opt.path) or
                source['selection_views'] != list(selection) or source['evaluation_views'] != list(evaluation)):
            raise ValueError('Evaluation settings do not match verified selected source')
    else:
        policy = load_trajectory_policy(opt.refine_multibranch_policy, source_hash, mesh_hash)
    if atlas_trial is not None:
        if (checkpoint.get('atlas_comparison') != atlas_trial or atlas_trial['policy_checkpoint_sha256'] != policy_hash or
                atlas_trial['initial_mesh_sha256'] != mesh_hash or atlas_trial['atlas_size'] != opt.stage1_uv_atlas_size):
            raise ValueError('Generated UV atlas bootstrap does not match the verified comparison family')
    if not isinstance(policy, RankedFFTFacePolicy):
        raise ValueError('UV evaluation requires a fixed FFT PPO actor')
    actor_hash = _state_hash(policy.state_dict())
    rng = np.random.RandomState(seeds[0])
    step_seeds = [(opt.seed + i) % 2**32 for i in range(rounds)]
    samples = [np.random.RandomState(seed).choice(len(train_data.poses), steps).tolist() for seed in step_seeds]

    output = opt.refine_experiment_output
    os.makedirs(output, exist_ok=False)
    report = {
        'bootstrap_sha256': bootstrap_hash, 'initial_mesh_sha256': mesh_hash,
        'stage0_sha256': checkpoint['stage0_sha256'], 'policy_checkpoint_sha256': policy_hash,
        'actor_bootstrap_sha256': source_hash, 'atlas_comparison': atlas_trial,
        'policy_weights_sha256': actor_hash, 'fft_detail_observation': policy.fft_detail,
        'fft_detail_window': policy.detail_window if policy.fft_detail else None, 'policy_selection': 'greedy categorical FFT with checkpoint stop setting',
        'uv_state_version': checkpoint['uv_state']['version'], 'atlas_size': opt.stage1_uv_atlas_size,
        'appearance': 'float UV base logits and directional coefficients',
        'selection_views': list(selection), 'selection_split': 'train',
        'evaluation_views': list(evaluation), 'evaluation_split': 'val',
        'training_indices': samples, 'training_seeds': step_seeds, 'initial_global_step': checkpoint['global_step'],
        'per_round_face_budget': budget, 'rounds': rounds, 'steps_per_round': steps, 'random_seed': seeds[0],
        'metrics': {'rgb_error': 'full-frame pixel-weighted RGB SmoothL1',
                    'silhouette_error': 'full-frame pixel-weighted absolute alpha error',
                    'gradient_error': 'Sobel SmoothL1 on fixed validation target foreground, reporting only'},
        'optimizer': 'restore checkpoint Adam, scheduler, and scaler once per branch; keep instances across rounds',
        'vertex_ema': 'checkpoint vertex EMA' if 'vertex_gradient_state' in checkpoint else 'zeros with unseen mask',
        'branches': {},
    }
    if episode_compare:
        report['episode_actor'] = episode_evidence
    expected = {key: _state_hash(checkpoint[key]) for key in _LIVE_STATE_KEYS}
    rgb_values = []
    extra_meters = {}
    if (atlas_trial is not None or episode_compare) and getattr(opt, 'refine_uv_perceptual_metrics', False):
        from nerf.utils import LPIPSMeter, SSIMMeter
        extra_meters = {'ssim': SSIMMeter(device=trainer.device), 'lpips_vgg': LPIPSMeter(device=trainer.device)}

    def collect_rgb(prediction, target):
        mse = (prediction.float() - target.float()).square().mean().item()
        row = {'psnr': -10 * float(np.log10(mse)) if mse else None}
        for name, meter in extra_meters.items():
            meter.clear()
            meter.update(prediction.float(), target.float())
            row[name] = float(meter.measure())
        rgb_values.append(row)

    def evaluate(shapes=None, masks=None):
        rgb_values.clear()
        observations = _observe_silhouette(trainer, val_data, evaluation, texture=True, texture_target_mask=True,
                                            rgb_consumer=collect_rgb if atlas_trial is not None or episode_compare else None)
        if shapes is None:
            shapes, masks = [x[4] for x in observations], [x[9].copy() for x in observations]
        metrics = full_frame_metrics(observations, evaluation, shapes, masks)
        if rgb_values:
            for row, extra in zip(metrics['per_view'], rgb_values):
                row.update(extra)
            for name in rgb_values[0]:
                values = [row[name] for row in rgb_values]
                metrics['overall'][name] = float(np.mean(values)) if all(v is not None for v in values) else None
        return metrics, shapes, masks

    repair_required = getattr(opt, 'refine_uv_repair_initial', False)
    if rgb_compare and not repair_required:
        raise ValueError('RGB UV comparison requires a repaired shared bootstrap')
    if repair_required:
        if not alt_compare:
            raise ValueError('UV bootstrap repair requires the four-arm comparison')
        from nerf.refinement_uv_repair import UVRepairError, repair_uv_layout

        restore_uv_bootstrap(trainer, checkpoint, opt.stage1_uv_atlas_size)
        def capture(views):
            rendered = []
            observations = _observe_silhouette(
                trainer, val_data, views, texture=True, texture_target_mask=True,
                rgb_consumer=lambda prediction, target: rendered.append(prediction.detach().cpu().float().clone()))
            return rendered, observations

        before, originals = capture(evaluation)
        original_id = bootstrap_hash
        try:
            repair = repair_uv_layout(trainer)
        except UVRepairError as error:
            path = os.path.join(output, 'uv_repair_diagnostics.json')
            _save_json(path, dict(error.diagnostics, original_bootstrap_sha256=original_id))
            raise RuntimeError(f'{error}; see {path}') from error
        after, repaired = capture(evaluation)
        shapes = [row[4] for row in originals]
        masks = [row[9].copy() for row in originals]
        repair.update(original_bootstrap_sha256=original_id, validation_views=list(evaluation),
                      before_metrics=full_frame_metrics(originals, evaluation, shapes, masks),
                      after_metrics=full_frame_metrics(repaired, evaluation, shapes, masks),
                      render_delta=[{'view_id': int(view), 'rgb_mae': (new - old).abs().mean().item(),
                                     'rgb_max_abs': (new - old).abs().max().item()}
                                    for view, old, new in zip(evaluation, before, after)])
        del before, after, originals, repaired
        repaired_path = os.path.join(output, 'repaired_bootstrap_stage1.pt')
        from nerf.refinement_scaler import precision_info
        checkpoint = dict(checkpoint, **_live_state(trainer), uv_initial_repair=repair,
                          precision=precision_info(trainer),
                          source_uv_initialization=checkpoint.get('uv_initialization'),
                          uv_initialization={'version': checkpoint['uv_state']['version'],
                                             'initialization': repair.get('appearance_transfer', 'repair')})
        _save(repaired_path, checkpoint)
        bootstrap_hash = file_sha256(repaired_path)
        checkpoint = torch.load(repaired_path, map_location='cpu')
        report.update(bootstrap_sha256=bootstrap_hash, uv_initial_repair=dict(repair, checkpoint=repaired_path))
        expected = {key: _state_hash(checkpoint[key]) for key in _LIVE_STATE_KEYS}

    if atlas_trial is not None or episode_compare:
        report['metrics']['psnr'] = 'mean per-view full-frame -10 log10(RGB MSE), unit range; null if any view has zero MSE'
        if extra_meters:
            report['metrics'].update(ssim='mean per-view torchmetrics SSIM with repository defaults',
                                     lpips_vgg='mean per-view LPIPS VGG with inputs normalized from [0,1] to [-1,1]')
        report['metric_color_space'] = getattr(opt, 'color_space', 'srgb')
    opt.refine = False  # Only the explicit UV topology transaction may refine.
    groups = (('no_refine', 'no_refine', False), ('fft_ppo', 'fft_ppo', False),
              ('no_refine_uv', 'no_refine', True), ('fft_ppo_uv', 'fft_ppo', True)) if alt_compare else (
              ('fft_ppo', 'fft_ppo', False), ('high_error', 'high_error', False),
              ('random', 'random', False), ('no_refine', 'no_refine', False))
    if alt_compare:
        report['uv_alternation'] = {'pre_steps': opt.refine_uv_pre_steps,
                                    'uv_steps': opt.refine_uv_alternate_steps,
                                    'atlas_only_steps': steps - opt.refine_uv_pre_steps,
                                    'uv_lr': opt.refine_uv_alternate_lr,
                                    'test_view': opt.refine_uv_test_view, 'test_crop_xywh': opt.refine_uv_test_crop,
                                    'test_psnr': 'full-image white-composited RGB PSNR in configured color space'}
    if rgb_compare:
        groups = (('no_refine', 'no_refine', False), ('fft_ppo', 'fft_ppo', False),
                  ('fft_ppo_uv', 'fft_ppo', True), ('fft_ppo_rgb_uv', 'fft_ppo', True))
        if getattr(opt, 'refine_uv_rgb_nonincrease', False):
            groups += (('fft_ppo_rgb_constrained_uv', 'fft_ppo', True),)
            report['uv_alternation']['rgb_nonincrease_tolerance'] = opt.refine_uv_rgb_tolerance
            if getattr(opt, 'refine_uv_rgb_fallback', False):
                groups += (('fft_ppo_rgb_fallback_uv', 'fft_ppo', True),)
                report['uv_alternation']['fallback_distortion_max_ratio'] = opt.refine_uv_fallback_distortion_max_ratio
        report['uv_alternation']['rgb_distortion_weight'] = opt.refine_uv_distortion_weight
    if lbfgs_compare:
        groups = (('fft_ppo', 'fft_ppo', False), ('fft_ppo_uv', 'fft_ppo', True),
                  ('fft_ppo_lbfgs_uv', 'fft_ppo', True))
        report['uv_alternation']['lbfgs_feasibility'] = 'candidate endpoints only; no continuous collision guarantee'
    if episode_compare:
        groups = (('uv_off', 'fft_ppo', False), ('uv_on', 'fft_ppo', True))
        report['uv_alternation']['lbfgs_feasibility'] = 'candidate endpoints only; no continuous collision guarantee'
    for group, method, enable_uv in groups:
        branch_started = time.perf_counter()
        restore_uv_bootstrap(trainer, checkpoint, opt.stage1_uv_atlas_size)
        initial = {key: _state_hash(value) for key, value in _live_state(trainer).items()}
        if initial != expected:
            raise RuntimeError('UV branch did not restore identical starting state: ' + method)
        optimizer, scheduler, scaler = trainer.optimizer, trainer.lr_scheduler, trainer.scaler
        vertex_state = checkpoint.get('vertex_gradient_state', {})
        vertex_state = {key: np.asarray(vertex_state.get(key, default), dtype=default.dtype).copy()
                        for key, default in (('ema', np.zeros(len(model.vertices))),
                                             ('seen', np.zeros(len(model.vertices), dtype=bool)))}
        if (any(value.shape != (len(model.vertices),) for value in vertex_state.values()) or
                not np.isfinite(vertex_state['ema']).all()):
            raise ValueError('UV bootstrap vertex EMA does not match its mesh')
        initial_atlas = {name: value.detach().clone() for name, value in model.uv_appearance.named_parameters()}
        def topology_state():
            return ((model.triangles, model.uv_faces) if enable_uv else
                    (model.triangles, model.uv_faces, model.uv_vertices))

        initial_topology = _state_hash(topology_state())
        if 'initial_metrics' not in report:
            report['initial_metrics'], shapes, masks = evaluate()
        branch = {'initial_state_sha256': initial, 'initial_topology_sha256': initial_topology, 'rounds': []}
        for index, (indices, seed) in enumerate(zip(samples, step_seeds), start=1):
            actual, considered, migration, detail, selected, actor_choices = 0, 0, None, None, [], []
            if method != 'no_refine':
                order, decisions, detail = _select(trainer, train_data, selection, method, policy, vertex_state, budget, rng)
                actual, considered, migration, selected = _refine(trainer, order, decisions, budget, vertex_state,
                                                          validate_area=alt_compare or atlas_trial is not None or policy.detail_window == CAPACITY_WINDOW)
                if decisions is not None:
                    actor_choices = list(decisions.decision_order)
            before_offsets = model.vertices_offsets.detach().clone()
            current_atlas = {name: value.detach().clone() for name, value in model.uv_appearance.named_parameters()}
            scheduler_epoch = scheduler.last_epoch
            if trainer.device.type == 'cuda':
                torch.cuda.synchronize(trainer.device)
            started = time.perf_counter()
            uv_record = None
            if alt_compare:
                phases = train_uv_alternating(trainer, train_data, indices, seed, enable_uv,
                                              selection, vertex_state, policy.candidate_settings['ema_beta'],
                                              objective='rgb_distortion' if group in ('fft_ppo_rgb_uv', 'fft_ppo_rgb_constrained_uv', 'fft_ppo_rgb_fallback_uv') else 'distortion',
                                              rgb_tolerance=opt.refine_uv_rgb_tolerance if group in ('fft_ppo_rgb_constrained_uv', 'fft_ppo_rgb_fallback_uv') else None,
                                              fallback_ratio=opt.refine_uv_fallback_distortion_max_ratio if group == 'fft_ppo_rgb_fallback_uv' else None,
                                              solver='lbfgs' if group in ('fft_ppo_lbfgs_uv', 'uv_on') else 'adam')
                uv_record = phases['uv']
            else:
                _train_branch(trainer, train_data, indices, seed, vertex_state, policy.candidate_settings['ema_beta'],
                              reset_optimizer=False)
            if trainer.device.type == 'cuda':
                torch.cuda.synchronize(trainer.device)
            optimization_seconds = time.perf_counter() - started
            training_seconds = optimization_seconds - (uv_record['stage_seconds'] if uv_record else 0.)
            if ((trainer.optimizer, trainer.lr_scheduler, trainer.scaler) != (optimizer, scheduler, scaler) or
                    scheduler.last_epoch != scheduler_epoch + steps or
                    trainer.global_step != checkpoint['global_step'] + index * steps):
                raise RuntimeError('UV training did not preserve optimizer and scheduler continuity')
            metrics, _, _ = evaluate(shapes, masks)
            topology_hash = _state_hash(topology_state())
            if method == 'no_refine' and topology_hash != initial_topology:
                raise RuntimeError('No-refine branch changed topology')
            branch['rounds'].append({
                'round': index, 'global_step': trainer.global_step, 'faces': len(model.triangles),
                'vertices': len(model.vertices), 'actual_added_faces': actual, 'considered_faces': considered,
                'selected_faces': selected, 'actor_selected_faces': actor_choices,
                'unused_face_budget': budget - actual if method != 'no_refine' else None,
                'detail_observation': detail, 'optimizer_migration': migration, 'scheduler_epoch': scheduler.last_epoch,
                'learning_rates': [group['lr'] for group in optimizer.param_groups],
                'topology_sha256': topology_hash, 'training_seconds': training_seconds,
                'uv_stage': uv_record, 'optimization_seconds': optimization_seconds, 'uv_coordinates_sha256': _state_hash(model.uv_vertices),
                'vertex_offset_update': _parameter_change(before_offsets, model.vertices_offsets),
                'atlas_update': {name: _parameter_change(current_atlas[name], value)
                                 for name, value in model.uv_appearance.named_parameters()},
                'metrics': metrics,
            })
        branch['final'] = branch['rounds'][-1]
        branch['total_added_faces'] = sum(row['actual_added_faces'] for row in branch['rounds'])
        branch['total_training_seconds'] = sum(row['training_seconds'] for row in branch['rounds'])
        if alt_compare:
            uv_stages = [row['uv_stage'] for row in branch['rounds'] if row['uv_stage']]
            branch['total_uv_seconds'] = sum(stage['stage_seconds'] for stage in uv_stages)
            if enable_uv:
                branch['uv_updates'] = {key: sum(stage[key] for stage in uv_stages)
                                        for key in ('attempted', 'accepted', 'rejected', 'fallback_attempted', 'fallback_accepted', 'fallback_rejected')
                                        if all(key in stage for stage in uv_stages)}
                reasons = {}
                for stage in uv_stages:
                    for reason, count in stage['reasons'].items():
                        reasons[reason] = reasons.get(reason, 0) + count
                    if 'skipped' in stage:
                        key = 'skipped:' + stage['skipped']
                        reasons[key] = reasons.get(key, 0) + 1
                branch['uv_updates']['reasons'] = reasons
        branch['atlas_update_from_bootstrap'] = {name: _parameter_change(initial_atlas[name], value)
                                                for name, value in model.uv_appearance.named_parameters()}
        branch['elapsed_seconds'] = time.perf_counter() - branch_started
        if alt_compare:
            branch['test'] = _save_fixed_test(trainer, alternation_test_data, group)
            branch['checkpoint'] = os.path.join(group, 'final_stage1.pt')
            _save(os.path.join(output, branch['checkpoint']),
                  dict(_live_state(trainer), stage=1, bootstrap_sha256=bootstrap_hash,
                       policy_checkpoint_sha256=policy_hash, uv_alternation=report['uv_alternation'],
                       rounds=branch['rounds']))
        report['branches'][group] = branch
        trainer.log('[INFO] Joint UV evaluation branch {} completed'.format(method))
    report['policy_unchanged'] = _state_hash(policy.state_dict()) == actor_hash
    if not report['policy_unchanged']:
        raise RuntimeError('Fixed FFT actor changed during evaluation')
    if episode_compare and (file_sha256(opt.refine_fft_bootstrap) != bootstrap_hash or
                            file_sha256(opt.refine_multibranch_policy) != policy_hash):
        raise RuntimeError('Bootstrap or episode checkpoint changed during evaluation')
    report['elapsed_seconds'] = time.perf_counter() - started_run
    if rgb_compare:
        baseline = report['branches']['fft_ppo']
        base_metrics = baseline['final']['metrics']['overall']
        base_psnr = baseline['test']['psnr']
        gains = {}
        for name in (name for name, _, enabled in groups if enabled):
            branch = report['branches'][name]
            metrics = branch['final']['metrics']['overall']
            gains[name] = {key: base_metrics[key] - metrics[key]
                           if base_metrics[key] is not None and metrics[key] is not None else None
                           for key in ('rgb_error', 'silhouette_error', 'gradient_error')}
            psnr = branch['test']['psnr']
            gains[name]['test_psnr'] = psnr - base_psnr if psnr is not None and base_psnr is not None else None
        report['quality_gain_vs_rl_no_uv'] = gains
    if repair_required:
        report['uv_update_failures'] = [name for name, _, enable_uv in groups
                                        if enable_uv and not (report['branches'][name]['uv_updates']['accepted'] +
                                                              report['branches'][name]['uv_updates'].get('fallback_accepted', 0))]
    _save_json(os.path.join(output, 'uv_short_evaluation.json'), report)
    if repair_required and report['uv_update_failures']:
        raise RuntimeError('Repaired comparison recorded no accepted UV steps in: ' +
                           ', '.join(report['uv_update_failures']) + '; see uv_short_evaluation.json')
    return report


def _save_fixed_test(trainer, dataset, group):
    from PIL import Image

    opt = trainer.opt
    x, y, w, h = opt.refine_uv_test_crop
    output = os.path.join(opt.refine_experiment_output, group)
    os.mkdir(output)
    result = {'view_id': opt.refine_uv_test_view, 'crop_xywh': opt.refine_uv_test_crop, 'images': {}}

    def save(prediction, target):
        prediction, target = prediction.float(), target.float()
        mse = (prediction - target).square().mean().item()
        result['psnr'] = -10 * float(np.log10(mse)) if mse else None
        for name, rgb in (('target', target), ('render', prediction), ('absolute_error', (prediction - target).abs())):
            full_path = os.path.join(output, name + '_full.png')
            Image.fromarray((rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(full_path)
            result['images'][name + '_full'] = os.path.relpath(full_path, opt.refine_experiment_output)
            crop = rgb[y:y+h, x:x+w].clamp(0, 1)
            path = os.path.join(output, name + '.png')
            Image.fromarray((crop * 255).round().byte().cpu().numpy()).save(path)
            result['images'][name] = os.path.relpath(path, opt.refine_experiment_output)

    _observe_silhouette(trainer, dataset, [opt.refine_uv_test_view], rgb_consumer=save)
    return result
