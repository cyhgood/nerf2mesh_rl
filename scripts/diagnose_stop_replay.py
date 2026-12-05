"""Run forced-stop diagnostics on a trusted trajectory and its original UV bootstrap."""
import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meshutils import subdivide_longest_edges
from nerf.refinement_candidates import CategoricalFaceDecisions
from nerf.refinement_multibranch import load_trajectory_policy
from nerf.refinement_ppo import prepare_ppo_batch, ppo_update
from nerf.refinement_rl import file_sha256
from nerf.refinement_uv_alternation import _det, _edges, uv_safety_reason
from nerf.refinement_uv_evaluation import _state_hash
from nerf.uv_refinement import remap_split_uv, validate_split_vertex_mapping, validate_uv_area_partition


def run_scenario(actor, graph, visible, vertices, faces, uv, uv_faces, budget, seed, after_split):
    """Test actual sampling; the diagnostic-only stop head depends on remaining count."""
    actor = copy.deepcopy(actor)
    actor.eval()
    count = len(visible)
    if count < (2 if after_split else 1):
        raise ValueError('Not enough recorded candidates for the requested diagnostic')
    with torch.no_grad():
        # A linear output after tanh is bounded at every possible budget.
        last = actor.action[-1]
        score_bound = float(last.weight.abs().sum() + last.bias.abs().max())
        if not math.isfinite(score_bound) or score_bound > 1e8:
            raise ValueError('Actor output bound is invalid or too large for reliable forcing')
        margin = score_bound + 100.
        actor.stop_head.weight.zero_()
        if after_split:
            # The count feature is index 64. Force one draw then force stop;
            # retry with new seeds if that draw could not execute an edge.
            strength = 2 * margin / (math.log1p(count) - math.log(count))
            actor.stop_head.weight[0, 64] = -strength
            actor.stop_head.bias.fill_(strength * (math.log1p(count) + math.log(count)) / 2)
        else:
            actor.stop_head.bias.fill_(margin)
    mask = np.zeros(len(faces), dtype=bool)
    mask[visible] = True
    features = np.asarray(graph['node_features'])[np.asarray(graph['face_to_node'])[visible]].copy()
    for attempt in range(128 if after_split else 1):
        decisions = CategoricalFaceDecisions(actor, visible, features, budget, graph,
                                             generator=torch.Generator().manual_seed(seed + attempt), allow_stop=True)
        new_vertices, new_faces, parents, event = subdivide_longest_edges(
            vertices, faces, mask, True, visible, budget, decisions)
        if event['stopped'] and ((event['added_faces'] > 0) if after_split else event['added_faces'] == 0):
            break
    else:
        raise ValueError('Could not sample an executable first edge with budget remaining in 128 attempts')
    validate_split_vertex_mapping(vertices, new_vertices, event)
    new_uv, new_uv_faces = remap_split_uv(faces, uv, uv_faces, new_faces, parents, event)
    validate_uv_area_partition(uv, uv_faces, new_uv, new_uv_faces, parents)
    if (not np.isfinite(new_vertices).all() or np.any(new_faces < 0) or np.any(new_faces >= len(new_vertices)) or
            np.any(np.linalg.norm(np.cross(new_vertices[new_faces[:, 1]] - new_vertices[new_faces[:, 0]],
                                           new_vertices[new_faces[:, 2]] - new_vertices[new_faces[:, 0]]), axis=1) <= 1e-12)):
        raise ValueError('Resulting geometry is invalid')
    reference_det = _det(_edges(uv[uv_faces]))[parents]
    reason = uv_safety_reason(new_uv.astype(np.float64), new_uv_faces, reference_det,
                              np.zeros(len(new_uv), dtype=bool), new_uv)
    if reason:
        raise ValueError('Resulting UV layout is unsafe: ' + reason)
    transition = {'visible': visible, 'policy_graph': graph, 'event': event, 'actions': decisions.actions,
                  'decision_mask': decisions.decided, 'decision_log_probabilities': decisions.log_probabilities,
                  'decision_order': np.asarray(decisions.decision_order), 'remaining_budget': decisions.remaining,
                  'round_budget': budget, 'allow_stop': True, 'stop_event': decisions.stop_event,
                  'action_mode': 'categorical', 'sampling_mode': 'stochastic'}
    return actor, transition, {'seed': seed + attempt, 'attempts': attempt + 1,
                               'added_faces': int(event['added_faces']), 'faces_after': len(new_faces),
                               'remaining_budget': budget - int(event['added_faces']),
                               'stop': decisions.stop_event, 'geometry_valid': True, 'uv_valid': True}


def replay(actor, transition, num_faces):
    # No observed reward exists in this isolated topology-only experiment.
    batch, stats = prepare_ppo_batch(actor, None, [transition], [np.full(num_faces, np.nan)])
    stop = batch[0]['steps'][-1]
    if stop['face'] is not None or any(stop[k] is not None for k in ('target', 'advantage', 'raw_advantage')):
        raise RuntimeError('Stop was not replayed or acquired fabricated credit')
    before = _state_hash(actor.state_dict())
    optimizer = torch.optim.Adam(actor.parameters())
    epochs = ppo_update(actor, None, optimizer, batch)
    if epochs or before != _state_hash(actor.state_dict()) or not stats['actor_update_skipped']:
        raise RuntimeError('Empty actor batch was not safely skipped')
    return {'old_log_probability': stop['old_logp'], 'stop_value': stop['old_value'],
            'target': stop['target'], 'advantage': stop['advantage'],
            'valid_actor_samples': stats['valid_actor_samples'], 'actor_update_skipped': stats['actor_update_skipped']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectory', required=True, help='trusted stateful-stop trajectory.pt with first-round graph')
    parser.add_argument('--bootstrap', required=True, help='the exact original UV bootstrap')
    parser.add_argument('--output', required=True, help='new diagnostics directory')
    parser.add_argument('--budget', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.budget < 2 or not 0 <= args.seed < 2**32 - 128:
        parser.error('budget must be at least 2 and seed must be in [0, 2**32-128)')
    source_hash, trajectory_hash = file_sha256(args.bootstrap), file_sha256(args.trajectory)
    trajectory = torch.load(args.trajectory, map_location='cpu', weights_only=False)
    bootstrap = torch.load(args.bootstrap, map_location='cpu', weights_only=False)
    config = trajectory['config']
    if config.get('checkpoint_sha256') != source_hash or config.get('stop_policy_version') != 'candidate_summary_v1':
        raise ValueError('Trajectory bootstrap or stop policy version mismatch')
    actor = load_trajectory_policy(args.trajectory, source_hash, config['mesh_sha256'])
    original_actor_hash = _state_hash(actor.state_dict())
    transition = trajectory['transitions'][0]
    graph, visible = transition['policy_graph'], np.asarray(transition['visible'], dtype=np.int64)
    topology = bootstrap['stage1_topology']
    vertices = (topology['vertices'] + bootstrap['model']['vertices_offsets']).cpu().numpy()
    faces = topology['triangles'].cpu().numpy()
    uv = bootstrap['uv_state']['uv_vertices'].cpu().numpy()
    uv_faces = bootstrap['uv_state']['uv_faces'].cpu().numpy()
    if transition['faces_before'] != len(faces):
        raise ValueError('First recorded graph does not match bootstrap face count')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    report = {'purpose': 'forced-stop diagnostic only; not training data', 'bootstrap_sha256': source_hash,
              'trajectory_sha256': trajectory_hash, 'original_actor_sha256': original_actor_hash, 'scenarios': {}}
    for name, after_split in (('first_stop', False), ('after_split_stop', True)):
        modified, sampled, result = run_scenario(actor, graph, visible, vertices, faces, uv, uv_faces,
                                                  args.budget, args.seed, after_split)
        result['replay'] = replay(modified, sampled, len(faces))
        artifact = output / (name + '_diagnostic.pt')
        torch.save({'diagnostic_only': True, 'actor': modified.state_dict(), 'transition': sampled}, artifact)
        saved = torch.load(artifact, map_location='cpu', weights_only=False)
        restored = copy.deepcopy(actor)
        restored.load_state_dict(saved['actor'], strict=True)
        result['restored_replay'] = replay(restored, saved['transition'], len(faces))
        if result['restored_replay'] != result['replay']:
            raise RuntimeError('Restored stop replay differs')
        report['scenarios'][name] = result
    if file_sha256(args.bootstrap) != source_hash or file_sha256(args.trajectory) != trajectory_hash or _state_hash(actor.state_dict()) != original_actor_hash:
        raise RuntimeError('Input or original actor changed during diagnostic')
    with (output / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
