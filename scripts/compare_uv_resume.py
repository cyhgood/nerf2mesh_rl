"""Compare complete UV PPO trajectories and their bootstrap states."""
import argparse
import json
import math
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from nerf.refinement_rl import file_sha256
from nerf.refinement_scaler import checkpoint_precision
from nerf.uv_refinement import _mesh_fingerprint, validate_uv_checkpoint


class Comparison:
    def __init__(self, atol, rtol):
        self.atol, self.rtol = atol, rtol
        self.groups = {}
        self.failures = []
        self.exact_failures = []

    def fail(self, path, reason, *, exact=True):
        if exact:
            self.current['exact_failures'] += 1
            if len(self.exact_failures) < 100:
                self.exact_failures.append({'field': path, 'reason': reason})
        else:
            self.current['float_failures'] += 1
        if len(self.failures) < 100:
            self.failures.append({'field': path, 'reason': reason})
        self.current['failures'] += 1

    def compare(self, a, b, path):
        if torch.is_tensor(a): a = a.detach().cpu().numpy()
        if torch.is_tensor(b): b = b.detach().cpu().numpy()
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                self.fail(path, 'different keys: only_first={}, only_second={}'.format(sorted(set(a)-set(b)), sorted(set(b)-set(a))))
            for key in sorted(set(a) & set(b), key=str):
                self.compare(a[key], b[key], path + '.' + str(key))
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b): self.fail(path, 'sequence length mismatch')
            for i, (x, y) in enumerate(zip(a, b)):
                self.compare(x, y, path + '[{}]'.format(i))
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            x, y = np.asarray(a), np.asarray(b)
            if x.shape != y.shape or x.dtype != y.dtype:
                self.fail(path, 'array shape or dtype mismatch: {} {} vs {} {}'.format(x.shape, x.dtype, y.shape, y.dtype)); return
            self.current['values'] += int(x.size)
            if x.dtype.kind in 'fc':
                same_special = (np.isnan(x) & np.isnan(y)) | ((x == y) & ~np.isfinite(x))
                finite = np.isfinite(x) & np.isfinite(y)
                if np.any(~(same_special | finite)):
                    self.fail(path, 'nonfinite values differ', exact=False)
                if np.any(finite):
                    kind = np.complex128 if x.dtype.kind == 'c' else np.float64
                    ax = x[finite].astype(kind); by = y[finite].astype(kind)
                    delta = np.abs(ax - by)
                    self.current['max_abs'] = max(self.current['max_abs'], float(delta.max()))
                    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
                        relative = delta / np.maximum(np.abs(by), 1e-30)
                    max_relative = float(np.max(relative))
                    if not math.isfinite(max_relative): max_relative = None
                    if max_relative is not None:
                        self.current['max_rel'] = max(self.current['max_rel'], max_relative)
                    if np.any(delta > self.atol + self.rtol * np.abs(by)):
                        self.fail(path, 'floating values exceed tolerance', exact=False)
            elif not np.array_equal(x, y): self.fail(path, 'exact array values differ')
        elif isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
            self.compare(np.asarray(a), np.asarray(b), path)
        else:
            self.current['values'] += 1
            if type(a) is not type(b) or a != b:
                self.fail(path, 'exact values or types differ')

    def group(self, name, a, b):
        self.current = {'values': 0, 'max_abs': 0., 'max_rel': 0., 'failures': 0,
                        'exact_failures': 0, 'float_failures': 0}
        self.groups[name] = self.current
        self.compare(a, b, name)


def load(path):
    try: return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError: return torch.load(path, map_location='cpu')


def trajectory_record(record):
    """Remove performance metadata and cross-run hashes, not trajectory values."""
    record = {k: v for k, v in record.items() if k != 'observation_graphs'}
    diagnostic = record.get('paired_reward_diagnostics')
    if diagnostic is None:
        return record
    diagnostic = dict(diagnostic)
    control = dict(diagnostic.get('control') or {})
    for key in ('seconds', 'cuda_peak_extra_bytes'):
        control.pop(key, None)
    isolation = control.get('live_state_isolation')
    if isolation is not None:
        control['live_state_isolation'] = {key: isolation[key] for key in ('unchanged', 'changed')}
    losses = control.get('training_losses')
    if isinstance(losses, dict) and isinstance(losses.get('uv'), dict):
        losses = dict(losses)
        losses['uv'] = {k: v for k, v in losses['uv'].items() if k not in ('seconds', 'stage_seconds')}
        control['training_losses'] = losses
    diagnostic['control'] = control
    record['paired_reward_diagnostics'] = diagnostic
    return record


def compare_runs(first, second, atol=1e-6, rtol=1e-5, expected_rounds=3, *, open_round=None):
    if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) < 0 or expected_rounds < 1:
        raise ValueError('Tolerances and expected round count must be valid')
    states, hashes = [], []
    bootstrap = None
    for path in (first, second):
        state = load(path)
        required = ('config', 'completed', 'global_step', 'model', 'vertices', 'triangles', 'v_cumsum', 'f_cumsum',
                    'uv_state', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'policy', 'policy_optimizer',
                    'ppo_history', 'generator_state', 'ppo_rng_state', 'history', 'transitions')
        if not isinstance(state, dict) or any(key not in state for key in required):
            raise ValueError('Missing required UV/PPO state: ' + path)
        cfg = state['config']; init = cfg.get('checkpoint')
        if not init or not os.path.isfile(init) or file_sha256(init) != cfg.get('checkpoint_sha256'):
            raise ValueError('Trajectory bootstrap hash is invalid: ' + path)
        hashes.append(cfg['checkpoint_sha256'])
        if hashes[0] != hashes[-1]:
            raise ValueError('Runs did not start from identical bootstrap bytes: ' + ' vs '.join(hashes))
        if bootstrap is None:
            bootstrap = load(init)
        if any(k not in bootstrap for k in ('stage0_sha256', 'initial_mesh_sha256', 'model', 'stage1_topology',
                                            'uv_state', 'uv_initialization', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'bootstrap_steps', 'global_step')):
            raise ValueError('Bootstrap is missing required states: ' + init)
        validate_uv_checkpoint(bootstrap, cfg['uv_joint']['atlas_size'])
        validate_uv_checkpoint(state, cfg['uv_joint']['atlas_size'])
        if (state['uv_state']['mesh_sha256'] != _mesh_fingerprint(state['vertices'], state['triangles']) or
                bootstrap['uv_state']['mesh_sha256'] != _mesh_fingerprint(bootstrap['stage1_topology']['vertices'], bootstrap['stage1_topology']['triangles'])):
            raise ValueError('UV geometry fingerprint is invalid: ' + path)
        records = state['history'] + state['transitions']
        completed = open_round is None
        rounds = expected_rounds if completed else open_round
        history = state['ppo_history']
        if (state['completed'] != completed or
                [r['round'] for r in records] != list(range(1, rounds + 1)) or
                cfg.get('horizon') != expected_rounds or
                len(history) != int(completed) or (completed and not history[0].get('epochs')) or
                state['global_step'] != bootstrap['global_step'] + rounds * cfg['steps']):
            raise ValueError('Unexpected checkpoint phase, round count, training steps or PPO update: ' + path)
        if cfg.get('ppo', {}).get('baseline_mode', 'critic') == 'critic' and 'ppo_critic' not in state:
            raise ValueError('Checkpoint is missing its PPO critic: ' + path)
        states.append(state)
    c = Comparison(atol, rtol)
    cfgs = []
    for state in states:
        cfg = dict(state['config']); opts = dict(cfg.get('options', {}))
        for key in ('workspace', 'ckpt'): opts.pop(key, None)
        cfg['options'] = opts
        for key in ('checkpoint', 'checkpoint_sha256'): cfg.pop(key, None)
        cfgs.append(cfg)
    c.group('configuration', *cfgs)
    if open_round == 0:
        topology = bootstrap['stage1_topology']
        for index, state in enumerate(states):
            for key in ('model', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'uv_state'):
                c.group('start_{}.bootstrap.{}'.format(index, key), state[key], bootstrap[key])
            for key in ('vertices', 'triangles', 'v_cumsum', 'f_cumsum'):
                c.group('start_{}.bootstrap.{}'.format(index, key), state[key], topology[key])
            c.group('start_{}.empty_policy_optimizer'.format(index), state['policy_optimizer']['state'], {})
    discrete_fields = ('round', 'visible', 'actions', 'decision_mask', 'decision_order', 'stop_event',
                       'remaining_budget', 'parent_face_id', 'vertex_mapping', 'training_indices')
    records = [state['history'] + state['transitions'] for state in states]
    c.group('sampled_actions_and_lineage',
            *[[{key: record.get(key) for key in discrete_fields} for record in run] for run in records])
    for key in ('policy_graph', 'features', 'training_losses'):
        c.group('rounds.' + key, *[[record.get(key) for record in run] for run in records])
    if any(record.get('paired_reward_diagnostics') is not None for run in records for record in run):
        c.group('rounds.paired_rewards', *[[trajectory_record(record).get('paired_reward_diagnostics')
                                           for record in run] for run in records])
    for key in ('global_step', 'vertices', 'triangles', 'v_cumsum', 'f_cumsum', 'model', 'mesh_optimizer',
                'mesh_scheduler', 'scaler', 'policy', 'policy_optimizer', 'ppo_history',
                'generator_state', 'ppo_rng_state', 'vertex_gradient_ema', 'vertex_gradient_seen', 'vertex_mapping',
                'history', 'transitions'):
        if key not in states[0] or key not in states[1]:
            raise ValueError('Trajectory missing comparison field: ' + key)
        values = [state[key] for state in states]
        if key in ('history', 'transitions'):
            values = [[trajectory_record(record) for record in run] for run in values]
        c.group(key, *values)
    c.group('ppo_critic', states[0].get('ppo_critic'), states[1].get('ppo_critic'))
    for key in sorted(set(states[0]['uv_state']) | set(states[1]['uv_state'])):
        if key != 'mesh_sha256':
            c.group('uv_state.' + key, states[0]['uv_state'].get(key), states[1]['uv_state'].get(key))
    return {'match': not c.failures, 'exact_match': not c.exact_failures,
            'bootstrap_sha256': hashes[0], 'atol': atol, 'rtol': rtol, 'tolerance_rule': 'abs(a-b) <= atol + rtol*abs(b)',
            'exact_fields': 'integer, bool, strings, array dtype/shape, topology and RNG bytes; NaN matches NaN only',
            'paths': [os.path.abspath(first), os.path.abspath(second)], 'faces': [len(x['triangles']) for x in states],
            'scaler_diagnostics': {'bootstrap_file': os.path.abspath(states[0]['config']['checkpoint']),
                'bootstrap': checkpoint_precision(bootstrap),
                'trajectories': [checkpoint_precision(state) for state in states],
                'initial_comparison_definition': 'start_i.bootstrap.scaler compares trajectory i scaler against the shared bootstrap scaler',
                'initial_scaler_equals_bootstrap': ([state['scaler'] == bootstrap['scaler'] for state in states]
                                                     if open_round == 0 else None)},
            'global_steps': [x['global_step'] for x in states], 'ppo_updates': [len(x['ppo_history']) for x in states],
            'valid_actor_samples': [x['ppo_history'][0].get('batch', {}).get('valid_actor_samples') if x['ppo_history'] else None
                                    for x in states],
            'trajectory_rounds': rounds, 'groups': c.groups, 'failures': c.failures,
            'exact_failures': c.exact_failures,
            'note': 'Floating CUDA values may differ within tolerance; discrete topology, sampled actions and RNG state must match exactly. Control timings, memory peaks and cross-run isolation hashes are excluded; within-control isolation status remains compared.'}


def audit_runs(continuous, repeat, resumed, atol=1e-6, rtol=1e-5, expected_rounds=3):
    paths = [os.path.dirname(os.path.abspath(path)) for path in (continuous, repeat, resumed)]

    def phase(left, right, round_number, *, exact=False):
        name = 'audit_round_{:04d}.pt'.format(round_number)
        return compare_runs(os.path.join(paths[left], name), os.path.join(paths[right], name),
                            0. if exact else atol, 0. if exact else rtol, expected_rounds,
                            open_round=round_number)

    baseline = {'initial': phase(0, 1, 0, exact=True)}
    restart = {'initial': phase(0, 2, 0, exact=True), 'before_stop': phase(0, 2, 1)}
    for round_number in range(1, expected_rounds + 1):
        baseline['round_' + str(round_number)] = phase(0, 1, round_number)
        if round_number > 1:
            restart['round_' + str(round_number)] = phase(0, 2, round_number)
    restart['restored'] = compare_runs(os.path.join(paths[2], 'audit_round_0001.pt'),
                                      os.path.join(paths[2], 'audit_restored_round_0001.pt'),
                                      0., 0., expected_rounds, open_round=1)
    baseline['final'] = compare_runs(continuous, repeat, atol, rtol, expected_rounds)
    restart['final'] = compare_runs(continuous, resumed, atol, rtol, expected_rounds)
    hashes = {result['bootstrap_sha256'] for result in (*baseline.values(), *restart.values())}
    if len(hashes) != 1:
        raise ValueError('Audit phases reference different bootstrap checkpoints')
    if not baseline['initial']['match'] or not restart['initial']['match']:
        verdict = 'different_initial_state'
    elif not restart['restored']['match']:
        verdict = 'restored_state_differs_from_saved_round_1'
    elif not all(result['match'] for result in baseline.values()) or not restart['before_stop']['match']:
        verdict = 'uninterrupted_repeat_or_pre_stop_divergence'
    elif not all(result['match'] for result in restart.values()):
        verdict = 'post_restart_divergence'
    else:
        verdict = 'match'
    return {'match': verdict == 'match',
            'first_uninterrupted_mismatch': next((key for key, result in baseline.items() if not result['match']), None),
            'first_uninterrupted_discrete_mismatch': next((key for key, result in baseline.items() if not result['exact_match']), None), 'verdict': verdict, 'bootstrap_sha256': hashes.pop(),
            'uninterrupted_repeat': baseline, 'restart': restart}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuous', required=True); parser.add_argument('--resumed', required=True)
    parser.add_argument('--continuous-repeat', help='second uninterrupted trajectory for full resume audit')
    parser.add_argument('--output', required=True, help='new JSON file, never overwritten')
    parser.add_argument('--atol', type=float, default=1e-6); parser.add_argument('--rtol', type=float, default=1e-5)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    if args.continuous_repeat:
        result = audit_runs(args.continuous, args.continuous_repeat, args.resumed, args.atol, args.rtol, args.rounds)
    else:
        result = compare_runs(args.continuous, args.resumed, args.atol, args.rtol, args.rounds)
    with open(args.output, 'x') as f: json.dump(result, f, indent=2, allow_nan=False)
    print('Match:', result['match'], 'report:', os.path.abspath(args.output))
    if 'verdict' in result:
        print('Verdict:', result['verdict'])
    if not result['match']: raise SystemExit(1)


if __name__ == '__main__': main()
