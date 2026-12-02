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
from nerf.uv_refinement import _mesh_fingerprint, validate_uv_checkpoint


class Comparison:
    def __init__(self, atol, rtol):
        self.atol, self.rtol = atol, rtol
        self.groups = {}
        self.failures = []

    def fail(self, path, reason):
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
                    self.fail(path, 'nonfinite values differ')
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
                        self.fail(path, 'floating values exceed tolerance')
            elif not np.array_equal(x, y): self.fail(path, 'exact array values differ')
        elif isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
            self.compare(np.asarray(a), np.asarray(b), path)
        else:
            self.current['values'] += 1
            if type(a) is not type(b) or a != b:
                self.fail(path, 'exact values or types differ')

    def group(self, name, a, b):
        self.current = {'values': 0, 'max_abs': 0., 'max_rel': 0., 'failures': 0}
        self.groups[name] = self.current
        self.compare(a, b, name)


def load(path):
    try: return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError: return torch.load(path, map_location='cpu')


def compare_runs(first, second, atol=1e-6, rtol=1e-5, expected_rounds=3):
    if not math.isfinite(atol) or not math.isfinite(rtol) or min(atol, rtol) < 0 or expected_rounds < 1:
        raise ValueError('Tolerances and expected round count must be valid')
    states, boots = [], []
    for path in (first, second):
        state = load(path)
        required = ('config', 'completed', 'global_step', 'model', 'vertices', 'triangles', 'v_cumsum', 'f_cumsum',
                    'uv_state', 'mesh_optimizer', 'mesh_scheduler', 'scaler', 'policy', 'policy_optimizer',
                    'ppo_critic', 'ppo_history', 'generator_state', 'ppo_rng_state', 'history', 'transitions')
        if not isinstance(state, dict) or any(key not in state for key in required):
            raise ValueError('Missing required UV/PPO state: ' + path)
        cfg = state['config']; init = cfg.get('checkpoint')
        if not state['completed'] or not os.path.isfile(init) or file_sha256(init) != cfg.get('checkpoint_sha256'):
            raise ValueError('Trajectory is incomplete or its bootstrap hash is invalid: ' + path)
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
        if ([r['round'] for r in records] != list(range(1, expected_rounds+1)) or
                cfg.get('horizon') != expected_rounds or len(state['ppo_history']) != 1 or
                not state['ppo_history'][0].get('epochs') or
                state['global_step'] != bootstrap['global_step'] + expected_rounds * cfg['steps']):
            raise ValueError('Expected completed single-horizon trajectory with {} rounds: {}'.format(expected_rounds, path))
        states.append(state); boots.append(bootstrap)
    c = Comparison(atol, rtol)
    for key in ('stage0_sha256', 'initial_mesh_sha256', 'bootstrap_steps', 'global_step', 'training_indices',
                'model', 'stage1_topology', 'uv_initialization', 'mesh_optimizer', 'mesh_scheduler', 'scaler'):
        if key not in boots[0] or key not in boots[1]:
            raise ValueError('Missing bootstrap field: ' + key)
        c.group('bootstrap.' + key, boots[0][key], boots[1][key])
    c.group('bootstrap.uv_state', {k:v for k,v in boots[0]['uv_state'].items() if k != 'mesh_sha256'},
            {k:v for k,v in boots[1]['uv_state'].items() if k != 'mesh_sha256'})
    cfgs = []
    for state in states:
        cfg = dict(state['config']); opts = dict(cfg.get('options', {}))
        for key in ('workspace', 'ckpt'): opts.pop(key, None)
        cfg['options'] = opts
        for key in ('checkpoint', 'checkpoint_sha256'): cfg.pop(key, None)
        cfgs.append(cfg)
    c.group('configuration', *cfgs)
    for key in ('global_step', 'vertices', 'triangles', 'v_cumsum', 'f_cumsum', 'model', 'mesh_optimizer',
                'mesh_scheduler', 'scaler', 'policy', 'policy_optimizer', 'ppo_critic', 'ppo_history',
                'generator_state', 'ppo_rng_state', 'vertex_gradient_ema', 'vertex_gradient_seen', 'vertex_mapping',
                'history', 'transitions'):
        if key not in states[0] or key not in states[1]:
            raise ValueError('Trajectory missing comparison field: ' + key)
        c.group(key, states[0][key], states[1][key])
    c.group('uv_state', {k:v for k,v in states[0]['uv_state'].items() if k != 'mesh_sha256'},
            {k:v for k,v in states[1]['uv_state'].items() if k != 'mesh_sha256'})
    return {'match': not c.failures, 'atol': atol, 'rtol': rtol, 'tolerance_rule': 'abs(a-b) <= atol + rtol*abs(b)',
            'exact_fields': 'integer, bool, strings, array dtype/shape, topology and RNG bytes; NaN matches NaN only',
            'paths': [os.path.abspath(first), os.path.abspath(second)], 'faces': [len(x['triangles']) for x in states],
            'global_steps': [x['global_step'] for x in states], 'ppo_updates': [len(x['ppo_history']) for x in states],
            'valid_actor_samples': [x['ppo_history'][0].get('batch', {}).get('valid_actor_samples') for x in states],
            'trajectory_rounds': expected_rounds, 'groups': c.groups, 'failures': c.failures,
            'note': 'Floating CUDA values may differ within tolerance; discrete topology, sampled actions and RNG state must match exactly.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuous', required=True); parser.add_argument('--resumed', required=True)
    parser.add_argument('--output', required=True, help='new JSON file, never overwritten')
    parser.add_argument('--atol', type=float, default=1e-6); parser.add_argument('--rtol', type=float, default=1e-5)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    result = compare_runs(args.continuous, args.resumed, args.atol, args.rtol, args.rounds)
    with open(args.output, 'x') as f: json.dump(result, f, indent=2, allow_nan=False)
    print('Match:', result['match'], 'report:', os.path.abspath(args.output))
    if not result['match']: raise SystemExit(1)


if __name__ == '__main__': main()
