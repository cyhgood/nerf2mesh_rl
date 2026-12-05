"""Read-only comparison of saved PPO boundary and optional per-epoch audits."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_uv_resume import Comparison, compare_runs, load


def grouped(pairs, atol, rtol):
    c = Comparison(atol, rtol)
    for name, left, right in pairs:
        c.group(name, left, right)
    return {'within_tolerance': not c.failures, 'discrete_match': not c.exact_failures,
            'groups': c.groups, 'examples': c.failures}


def require(state, keys, path):
    missing = [key for key in keys if key not in state]
    if missing:
        raise ValueError('{} lacks saved fields: {}'.format(path, missing))


def diagnose(first, second, rounds=3, atol=1e-6, rtol=1e-5, restored_round=None):
    dirs = [Path(first), Path(second)]
    pre_paths = [d / ('audit_round_{:04d}.pt'.format(rounds)) for d in dirs]
    final_paths = [d / 'trajectory.pt' for d in dirs]
    # Reuse the existing source/hash, phase and topology validation; no writes.
    pre_check = compare_runs(*(str(p) for p in pre_paths), atol, rtol, rounds, open_round=rounds)
    final_check = compare_runs(*(str(p) for p in final_paths), atol, rtol, rounds)
    pre, final = [[load(str(p)) for p in paths] for paths in (pre_paths, final_paths)]
    for side in range(2):
        if pre[side]['config']['checkpoint_sha256'] != final[side]['config']['checkpoint_sha256']:
            raise ValueError('Pre-update and final snapshots have different bootstrap hashes')
        before, after = pre[side]['transitions'], final[side]['transitions']
        if len(before) != rounds or len(after) != rounds:
            raise ValueError('Expected a single complete PPO trajectory with all rounds in transitions')
        pairs = []
        for i, (a, b) in enumerate(zip(before, after)):
            for k in ('policy_graph', 'visible', 'decision_order', 'decision_log_probabilities', 'reward', 'parent_face_id'):
                require(a, [k], pre_paths[side]); require(b, [k], final_paths[side])
                pairs.append(('round{}.{}'.format(i + 1, k), a[k], b[k]))
        linkage = grouped(pairs, 0., 0.)
        if not linkage['within_tolerance']:
            raise ValueError('Pre-update and final snapshots do not contain the same saved trajectory: {}'.format(linkage['examples'][:3]))
    pairs = [('pre.' + k, pre[0].get(k), pre[1].get(k)) for k in
             ('policy', 'ppo_critic', 'policy_optimizer', 'ppo_rng_state', 'generator_state')]
    for i, (a, b) in enumerate(zip(pre[0]['transitions'], pre[1]['transitions'])):
        for k in ('policy_graph', 'visible', 'actions', 'decision_order', 'decision_log_probabilities',
                  'remaining_budget', 'reward', 'parent_face_id'):
            require(a, [k], pre_paths[0]); require(b, [k], pre_paths[1])
            pairs.append(('round{}.{}'.format(i + 1, k), a[k], b[k]))
        for k in ('edge_features', 'node_features', 'node_to_face', 'face_to_node'):
            require(a['policy_graph'], [k], pre_paths[0]); require(b['policy_graph'], [k], pre_paths[1])
            pairs.append(('round{}.policy_graph.{}'.format(i + 1, k), a['policy_graph'][k], b['policy_graph'][k]))
    for i, (a, b) in enumerate(zip(final[0]['transitions'], final[1]['transitions'])):
        for k in ('lineage_return', 'ppo_decisions'):
            require(a, [k], final_paths[0]); require(b, [k], final_paths[1])
            if k == 'ppo_decisions':
                for field in ('face', 'status', 'old_logp', 'target', 'old_value', 'baseline', 'raw_advantage', 'advantage'):
                    for decisions, path in ((a[k], final_paths[0]), (b[k], final_paths[1])):
                        for decision in decisions:
                            require(decision, [field], path)
                    pairs.append(('round{}.decision.{}'.format(i + 1, field),
                                  [d[field] for d in a[k]], [d[field] for d in b[k]]))
            else:
                pairs.append(('round{}.saved_{}'.format(i + 1, k), a[k], b[k]))
    for key in ('policy', 'ppo_critic', 'policy_optimizer', 'ppo_history'):
        require(final[0], [key], final_paths[0]); require(final[1], [key], final_paths[1])
        if key in ('policy', 'ppo_critic') and isinstance(final[0][key], dict) and isinstance(final[1][key], dict):
            for name in sorted(set(final[0][key]) | set(final[1][key])):
                pairs.append(('post.{}.{}'.format(key, name), final[0][key].get(name), final[1][key].get(name)))
        else:
            pairs.append(('post.' + key, final[0][key], final[1][key]))
    epochs = []
    files = [sorted(d.glob('audit_ppo_update_0001_epoch_*.pt')) for d in dirs]
    by_name = [{p.name: p for p in paths} for paths in files]
    for name in sorted(set(by_name[0]) | set(by_name[1])):
        if name not in by_name[0] or name not in by_name[1]:
            epochs.append({'name': name, 'available': [name in x for x in by_name]})
            continue
        a, b = [load(str(x[name])) for x in by_name]
        for state, path in ((a, by_name[0][name]), (b, by_name[1][name])):
            require(state, ['update', 'epoch', 'policy', 'ppo_critic', 'policy_optimizer', 'metrics'], path)
        epoch_pairs = [(k, a[k], b[k]) for k in ('update', 'epoch', 'policy_optimizer', 'metrics')]
        for key in ('policy', 'ppo_critic'):
            if isinstance(a[key], dict) and isinstance(b[key], dict):
                for param in sorted(set(a[key]) | set(b[key])):
                    epoch_pairs.append(('{}.{}'.format(key, param), a[key].get(param), b[key].get(param)))
            else:
                epoch_pairs.append((key, a[key], b[key]))
        epochs.append({'name': name, 'available': [True, True], 'comparison': grouped(epoch_pairs, atol, rtol)})
    report = {'paths': [str(p.resolve()) for p in dirs], 'bootstrap_sha256': pre_check['bootstrap_sha256'],
              'tolerances': {'atol': atol, 'rtol': rtol},
              'pre_update_summary': {'within_tolerance': pre_check['match'], 'discrete_match': pre_check['exact_match']},
              'final_summary': {'within_tolerance': final_check['match'], 'discrete_match': final_check['exact_match']},
              'boundary_comparison': grouped(pairs, atol, rtol), 'epoch_audits': epochs,
              'limitations': ['exact_match in the original comparator concerns discrete values only.',
                  'Saved PPO decisions contain old log probabilities, targets and advantages computed before the update; lineage returns are saved in the final trajectory.',
                  'Without per-epoch audits, intermediate parameters, optimizer moments and gradients cannot be recovered from epoch aggregate metrics.',
                  'Observed numerical differences do not by themselves identify a GPU operator or prove a resume defect.']}
    if restored_round is not None:
        saved = dirs[1] / ('audit_round_{:04d}.pt'.format(restored_round))
        restored = dirs[1] / ('audit_restored_round_{:04d}.pt'.format(restored_round))
        report['saved_vs_restored'] = compare_runs(str(saved), str(restored), atol, rtol, rounds, open_round=restored_round)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path, help='continuous audit directory')
    parser.add_argument('second', type=Path, help='repeat or resumed audit directory')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--atol', type=float, default=1e-6)
    parser.add_argument('--rtol', type=float, default=1e-5)
    parser.add_argument('--restored-round', type=int, help='also compare second run saved vs restored state')
    args = parser.parse_args()
    if args.first.resolve() == args.second.resolve():
        parser.error('Provide two different audit directories')
    print(json.dumps(diagnose(args.first, args.second, args.rounds, args.atol, args.rtol, args.restored_round), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
