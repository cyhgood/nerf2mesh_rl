"""Compare two uninterrupted UV PPO audit directories without running training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from nerf.refinement_candidates import FEATURE_NAMES
from nerf.refinement_rl import file_sha256
from scripts.compare_uv_resume import Comparison, load


def compare(left, right):
    result = Comparison(0., 0.)
    for key in sorted(left.keys() | right.keys()):
        result.group(key, left.get(key), right.get(key))
    return {'match': not result.failures, 'groups': result.groups, 'examples': result.failures}


def face_ids(left, right, areas=None):
    a, b = list(map(int, left)), list(map(int, right))
    a_set, b_set = set(a), set(b)
    common_a = [i for i in a if i in b_set]
    common_b = [i for i in b if i in a_set]
    only_a, only_b = sorted(a_set - b_set), sorted(b_set - a_set)
    result = {
        'classification': ('identical' if a == b else 'membership_changed' if a_set != b_set
                           else 'order_only' if Counter(a) == Counter(b) else 'multiplicity_changed'),
        'counts': [len(a), len(b)], 'duplicate_counts': [len(a) - len(a_set), len(b) - len(b_set)],
        'common_order_changed': common_a != common_b,
        'only_left': {'count': len(only_a), 'examples': only_a[:10]},
        'only_right': {'count': len(only_b), 'examples': only_b[:10]},
        'first_position_difference': next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                                          min(len(a), len(b)) if len(a) != len(b) else None),
    }
    if areas is not None:
        def example(i):
            return {'face': i, 'areas': [float(x[i]) if np.isfinite(x[i]) else None for x in areas]}

        if a and b:
            result['last_selected_faces'] = [example(a[-1]), example(b[-1])]
        result['membership_examples'] = [example(i) for i in (only_a[:10] + only_b[:10])]
        positions = {face: i for i, face in enumerate(common_b)}
        inversions = [(i, j) for i, j in zip(common_a, common_a[1:]) if positions[i] > positions[j]]
        result['adjacent_rank_reversals'] = [
            {'faces': [example(i), example(j)],
             'area_gap_left_right': [float(x[i]) - float(x[j]) if np.isfinite(x[[i, j]]).all() else None
                                     for x in areas],
             'equal_area_left_right': [bool(x[i] == x[j]) for x in areas]}
            for i, j in inversions[:10]
        ]
    return result


def triangle_areas(state):
    # Match candidate_features' dtype and area formula. Candidate vertices are
    # the stored base vertices plus the trainable offsets from the prior round.
    vertices = (state['vertices'] + state['model']['vertices_offsets']).numpy()
    triangles = vertices[state['triangles'].numpy()]
    crosses = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return np.linalg.norm(crosses, axis=1) * .5


def candidates(before, transitions):
    same_faces = np.array_equal(before[0]['triangles'], before[1]['triangles'])
    areas = [triangle_areas(state) for state in before] if same_faces else None
    infos = [t['candidate_info'] for t in transitions]
    report = {'same_input_geometry_face_indices': same_faces,
              'visible': face_ids(*(t['visible'] for t in transitions), areas),
              'candidate_ids': face_ids(*(info['candidate_ids'] for info in infos), areas),
              'visible_agrees_with_candidate_ids': [
                  np.array_equal(t['visible'], info['candidate_ids']) for t, info in zip(transitions, infos)],
              'visible_membership_agrees_with_candidate_ids': [
                  np.array_equal(np.sort(t['visible']), np.sort(info['candidate_ids']))
                  for t, info in zip(transitions, infos)],
              'valid_face_counts': [info['valid_faces'] for info in infos]}
    if not same_faces:
        report['interpretation'] = 'Numeric ID comparison only because the input geometry face indices differ.'
    for group in ('area', 'texture', 'fallback'):
        ids = [info.get('groups', {}).get(group, {}).get('face_ids') for info in infos]
        if all(x is not None for x in ids):
            report[group] = face_ids(*ids, areas if group != 'texture' else None)
    graphs = [t.get('policy_graph') or {} for t in transitions]
    if all('node_features' in graph and 'node_to_face' in graph for graph in graphs):
        # Graph nodes cover geometrically valid faces. rgb_missing is set when
        # a node has no valid RGB observation, including outside candidates.
        eligible = [graph['node_to_face'][graph['node_features'][:, len(FEATURE_NAMES)] == 0]
                    for graph in graphs]
        report['eligible_faces_from_graph'] = face_ids(*eligible)
        if areas is not None:
            rankings = []
            for info, values, ids in zip(infos, areas, eligible):
                ranked = ids[np.lexsort((ids, -values[ids]))]
                count = info['area_count']
                boundary = ranked[max(0, count - 1):count + 1].tolist() if count else []
                rankings.append({
                    'selected_prefix_matches': np.array_equal(info['candidate_ids'][:count], ranked[:count]),
                    'graph_eligible_count_matches': len(ids) == info['valid_faces'],
                    'boundary': [{'face': int(i), 'area': float(values[i])} for i in boundary],
                })
            report['reconstructed_area_ranking'] = rankings
    return report


def observation(transition):
    graph = transition.get('policy_graph') or {}
    values = {key: graph[key] for key in ('node_to_face', 'edge_index', 'edge_features',
                                         'edge_feature_valid', 'texture_raw', 'texture_valid',
                                         'texture_pixel_count', 'detail_raw', 'detail_valid', 'detail_pixel_count', 'detail_pair_count', 'uv_capacity_raw', 'uv_capacity_valid',
                                         'uv_capacity_visible_pixels', 'uv_capacity_visible_views') if key in graph}
    if 'node_features' in graph:
        for index, name in enumerate((*FEATURE_NAMES, 'rgb_missing')):
            if name != 'round_budget_fraction':
                values[name] = graph['node_features'][:, index]
    return values


def select(data, keys):
    return {key: data[key] for key in keys if key in data}


def diagnose_round(before, after):
    transitions = [state['transitions'][-1] for state in after]
    losses = [t['training_losses'] for t in transitions]
    loss_series = [[k for k, v in loss.items() if k.endswith('_steps') and v] for loss in losses]
    loss_differences = {}
    for name in sorted(set(loss_series[0]) & set(loss_series[1])):
        left, right = (np.asarray(loss[name]) for loss in losses)
        shared = min(len(left), len(right))
        a, b = left[:shared], right[:shared]
        different = np.flatnonzero(~((a == b) | (np.isnan(a) & np.isnan(b))))
        if different.size:
            loss_differences[name] = int(different[0]) + 1
        elif len(left) != len(right):
            loss_differences[name] = min(len(left), len(right)) + 1
    stages = {
        'round_input': compare(*(select(s, ('model', 'vertices', 'triangles', 'uv_state', 'mesh_optimizer',
                                            'mesh_scheduler', 'scaler', 'policy', 'ppo_critic',
                                            'policy_optimizer', 'generator_state', 'ppo_rng_state')) for s in before)),
        'selection_observation': compare(*(observation(t) for t in transitions)),
        'candidate_order': compare(*(select(t, ('visible',)) for t in transitions)),
        'sampling': compare(*(select(t, ('actions', 'decision_order', 'decision_mask', 'remaining_budget',
                                         'stop_event', 'probabilities', 'decision_log_probabilities'))
                              for t in transitions)),
        'subdivision': compare(*[{**select(t, ('event', 'parent_face_id', 'vertex_mapping')),
                                   'triangles': s['triangles'], 'uv_faces': s['uv_state']['uv_faces']}
                                  for t, s in zip(transitions, after)]),
        'recorded_training_losses': compare(*(t['training_losses'] for t in transitions)),
        'optimized_atlas': compare(*(s['uv_state']['appearance'] for s in after)),
        'optimized_geometry_and_moments': compare(*[{**select(s, ('mesh_optimizer', 'vertex_gradient_ema',
                                                                     'mesh_scheduler', 'scaler')),
                                                       'vertices_offsets': s['model']['vertices_offsets']}
                                                      for s in after]),
        'reward_observations': compare(*(select(t, ('rgb_before', 'sil_before', 'grad_before', 'rgb_after',
                                                     'sil_after', 'grad_after', 'reward_pixels')) for t in transitions)),
    }
    return {'stages': stages,
            'first_differing_recorded_stage': next((k for k, v in stages.items() if not v['match']), None),
            'candidate_ids': candidates(before, transitions),
            'training_indices': compare(*({'indices': t['training_indices']} for t in transitions)),
            'recorded_loss_series': loss_series,
            'first_difference_in_recorded_loss_series': loss_differences}


def diagnose(left, right, rounds):
    bootstrap_hash = None
    verified_paths = set()
    before = None
    report = {}
    for number in range(rounds + 1):
        states = [load(directory / 'audit_round_{:04d}.pt'.format(number)) for directory in (left, right)]
        for state in states:
            cfg = state['config']
            digest = cfg['checkpoint_sha256']
            if bootstrap_hash is None:
                bootstrap_hash = digest
            if digest != bootstrap_hash:
                raise ValueError('Audit checkpoints must reference the same bootstrap hash')
            path = Path(cfg['checkpoint'])
            if path not in verified_paths:
                if file_sha256(path) != digest:
                    raise ValueError('Bootstrap file hash differs from the audit')
                verified_paths.add(path)
            if state['completed'] or state['history'] or [t['round'] for t in state['transitions']] != list(range(1, number + 1)):
                raise ValueError('Expected the original open audit snapshot for round {}'.format(number))
        if before is not None:
            report[str(number)] = diagnose_round(before, states)
        before = states
    return {'bootstrap_sha256': bootstrap_hash, 'atol': 0., 'rtol': 0., 'rounds': report,
            'limits': ['Face IDs in different input topologies are numeric labels only.',
                       'Selection graph stores derived features, not raw raster or sampled texels.',
                       'Existing checkpoints store optional loss series, not total/RGB training loss, '
                       'per-step gradients, or the immediate post-split atlas.',
                       'Optimizer moments and final atlas changes cannot identify a specific backward kernel.',
                       'Reward observations include pre- and post-training aggregates and may mix visibility changes.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--continuous', type=Path, required=True, help='directory with audit_round_*.pt')
    parser.add_argument('--continuous-repeat', type=Path, required=True, help='second audit directory')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True, help='new JSON file')
    args = parser.parse_args()
    if args.rounds < 1 or args.continuous.resolve() == args.continuous_repeat.resolve():
        parser.error('Provide distinct audit directories and at least one round')
    if args.output.exists():
        parser.error('Output file already exists')
    result = diagnose(args.continuous, args.continuous_repeat, args.rounds)
    with args.output.open('x') as file:
        json.dump(result, file, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
