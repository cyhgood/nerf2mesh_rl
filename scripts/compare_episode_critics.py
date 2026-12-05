"""Read-only source-held-out return/critic comparison for trusted episodes.pt."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nerf.refinement_critic_comparison import checked_returns, compare_fold, graph_rows
from nerf.refinement_rl import file_sha256
from nerf.refinement_uv_episodes import EPISODE_VERSION


def distribution(values):
    values = np.asarray(values, dtype=np.float64)
    valid = values[np.isfinite(values)]
    return {'total': len(values), 'valid': len(valid), 'valid_fraction': len(valid) / len(values) if len(values) else None,
            'mean': float(valid.mean()) if len(valid) else None, 'std': float(valid.std()) if len(valid) else None,
            'min': float(valid.min()) if len(valid) else None, 'median': float(np.median(valid)) if len(valid) else None,
            'max': float(valid.max()) if len(valid) else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', required=True)
    parser.add_argument('--output', required=True, help='new JSON report file')
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--targets', nargs='+', choices=('area', 'count_strict'), default=['area', 'count_strict'])
    parser.add_argument('--checkpoints', nargs='+', type=int, help='optimization steps to record; must include 0 and --steps')
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('steps and lr must be positive')
    checkpoints = args.checkpoints if args.checkpoints is not None else sorted({0, args.steps, *[x for x in (1, 5, 10, 25, 50) if x < args.steps]})
    if len(set(args.targets)) != len(args.targets) or len(set(checkpoints)) != len(checkpoints) or min(checkpoints) != 0 or max(checkpoints) != args.steps:
        parser.error('targets and checkpoints must be unique; checkpoints must include 0 and --steps and stay in range')
    checkpoints.sort()
    path = Path(args.episodes).resolve()
    output = Path(args.output).resolve()
    if output.exists() or output == path:
        parser.error('output must be a new file distinct from the checkpoint')
    original_hash = file_sha256(str(path))
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config = checkpoint.get('config', {})
    registry = (config.get('source_registry') or {}).get('sources', [])
    episodes = checkpoint.get('completed_episodes', [])
    if (checkpoint.get('version') != EPISODE_VERSION or checkpoint.get('active') is not None or
            checkpoint.get('pending') or len(registry) != 2 or not episodes or
            len(checkpoint.get('updates', [])) != config.get('updates') or
            len(episodes) != config.get('episodes_per_update', 0) * config.get('updates', 0)):
        raise ValueError('Requires a completed two-source episode campaign without pending episodes')
    sources = {s['id']: s for s in registry}
    if len(sources) != 2 or len({s['bootstrap_sha256'] for s in registry}) != 2:
        raise ValueError('Source IDs and bootstrap hashes must be distinct')
    gamma = config['options']['refine_multiround_gamma']
    episode_ids = [item['episode_id'] for item in episodes]
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError('Episode IDs are not unique')
    rows = {name: {source: [] for source in sources} for name in args.targets}
    mapping = {name: {source: {'targets': [], 'missing_children': 0, 'parents_with_missing_children': 0}
                      for source in sources} for name in rows}
    split = {source: [] for source in sources}
    for episode in episodes:
        source = episode.get('source') or {}
        sid = source.get('id')
        if sid not in sources or source != sources[sid] or episode.get('bootstrap_sha256') != source['bootstrap_sha256']:
            raise ValueError('Episode source or bootstrap hash differs from saved registry')
        split[sid].append(episode['episode_id'])
        returns, missing = checked_returns(episode['transitions'], gamma)
        for name in rows:
            rows[name][sid].extend(graph_rows(episode, returns[name]))
            for values in returns[name]:
                mapping[name][sid]['targets'].extend(values.tolist())
            for item in missing[name]:
                if item is not None:
                    count = item['missing_child_counts'] if name == 'area' else item
                    mapping[name][sid]['missing_children'] += int(np.sum(count))
                    mapping[name][sid]['parents_with_missing_children'] += int(np.count_nonzero(count))
    if any(not ids for ids in split.values()):
        raise ValueError('Both sources must have complete episodes')
    source_ids = list(sources)
    report = {'episodes_sha256': original_hash, 'gamma': gamma, 'steps': args.steps, 'lr': args.lr, 'seed': args.seed, 'checkpoints': checkpoints,
              'source_episode_ids': split, 'scope': 'two source-held-out folds; insufficient evidence of generalization',
              'metric_warning': 'Compare critics within the same target and fold; target scales differ.',
              'baseline': 'mean valid training-face target', 'models': 'fresh CPU face and graph-summary critics; no actor update',
              'face_scope': 'valid targets represented by saved graph nodes; excluded valid targets are counted',
              'mapping': {}, 'folds': []}
    for name in rows:
        report['mapping'][name] = {}
        for sid in sources:
            info = mapping[name][sid]
            report['mapping'][name][sid] = {'target_distribution': distribution(info.pop('targets')), **info}
    for train_id, val_id in (source_ids, source_ids[::-1]):
        fold = {'train_source': train_id, 'validation_source': val_id,
                'train_episodes': split[train_id], 'validation_episodes': split[val_id], 'targets': {}}
        for name in rows:
            fold['targets'][name] = compare_fold(rows[name][train_id], rows[name][val_id],
                                                 steps=args.steps, lr=args.lr, seed=args.seed, checkpoints=checkpoints)
            fold['targets'][name]['valid_targets_outside_graph'] = sum(row['valid_targets_outside_graph'] for row in rows[name][val_id])
        report['folds'].append(fold)
    if file_sha256(str(path)) != original_hash:
        raise RuntimeError('Input episode checkpoint changed during comparison')
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print('Saved read-only comparison to', output)


if __name__ == '__main__':
    main()
