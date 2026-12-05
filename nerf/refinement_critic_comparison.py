"""Offline, episode-separated comparison of face-return targets and critics."""
import numpy as np
import torch
from torch import nn

from nerf.refinement_multiround import lineage_returns
from nerf.refinement_ppo import FFTFaceValueGNN


def checked_returns(transitions, gamma):
    if not transitions or not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError('A nonempty episode and gamma in [0,1] are required')
    for i, t in enumerate(transitions):
        n, after = int(t['faces_before']), int(t['faces_after'])
        reward = np.asarray(t['reward'], dtype=np.float64)
        raw = np.asarray(t['parent_face_id'])
        areas = np.asarray(t['child_areas'], dtype=np.float64)
        if (n < 1 or after < 1 or reward.shape != (n,) or raw.shape != (after,) or
                not np.issubdtype(raw.dtype, np.integer) or np.any(raw < 0) or np.any(raw >= n) or
                areas.shape != (after,) or after - n != int(t['event']['added_faces'])):
            raise ValueError('Invalid face counts or parent indices')
        counts = np.bincount(raw, minlength=n)
        if np.any((counts < 1) | (counts > 2)):
            raise ValueError('Each parent must have one or two children')
        if i + 1 < len(transitions) and after != int(transitions[i + 1]['faces_before']):
            raise ValueError('Adjacent episode rounds have inconsistent face counts')
    area, area_missing = lineage_returns(transitions, gamma, return_missing=True)
    strict = [None] * len(transitions)
    missing = [None] * len(transitions)
    for i in range(len(transitions) - 1, -1, -1):
        t = transitions[i]
        reward = np.asarray(t['reward'], dtype=np.float64)
        strict[i] = reward.copy()
        if i + 1 < len(transitions):
            parents = np.asarray(t['parent_face_id'], dtype=np.int64)
            children = strict[i + 1]
            valid_child = np.isfinite(children)
            absent = np.bincount(parents[~valid_child], minlength=len(reward))
            total = np.bincount(parents[valid_child], weights=children[valid_child], minlength=len(reward))
            ok = np.isfinite(reward) & (absent == 0)
            strict[i][:] = np.nan
            strict[i][ok] = reward[ok] + gamma * (len(reward) / len(parents)) * total[ok]
            missing[i] = absent
    return {'area': area, 'count_strict': strict}, {'area': area_missing, 'count_strict': missing}


class GlobalFFTFaceValueGNN(FFTFaceValueGNN):
    """Per-face graph embedding plus current graph summary and local budget."""
    def __init__(self):
        super().__init__(detail=True, detail_window='paired_capacity')
        self.value_head = nn.Sequential(nn.Linear(97, 32), nn.Tanh(), nn.Linear(32, 1))

    def values(self, graph, budgets=None):
        hidden = self.encode(graph)
        if not len(hidden):
            return hidden.new_empty(0)
        budget = np.asarray(graph['node_features'])[:, 6] if budgets is None else budgets
        budget = torch.as_tensor(budget, dtype=hidden.dtype).reshape(-1, 1)
        if len(budget) != len(hidden):
            raise ValueError('Budget count does not match graph')
        summary = torch.cat((hidden.mean(0), hidden.max(0).values)).expand(len(hidden), -1)
        return self.value_head(torch.cat((hidden, summary, budget), dim=1)).squeeze(-1)


def metrics(target, predicted):
    y, p = np.asarray(target, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError('Invalid evaluation predictions')
    if not len(y):
        return {'count': 0, 'mse': None, 'mae': None, 'explained_variance': None, 'correlation': None}
    residual = y - p
    variance = np.var(y)
    corr = np.corrcoef(y, p)[0, 1] if len(y) > 1 and variance > 0 and np.var(p) > 0 else None
    return {'count': len(y), 'mse': float(np.mean(residual ** 2)), 'mae': float(np.mean(np.abs(residual))),
            'explained_variance': float(1 - np.var(residual) / variance) if variance > 0 else None,
            'correlation': float(corr) if corr is not None and np.isfinite(corr) else None}


def graph_rows(episode, targets):
    rows = []
    for t, target in zip(episode['transitions'], targets):
        graph = t['policy_graph']
        ids = np.asarray(graph['node_to_face'], dtype=np.int64)
        inverse = np.asarray(graph['face_to_node'])
        if (ids.ndim != 1 or inverse.shape != (len(target),) or len(np.unique(ids)) != len(ids) or np.any(ids < 0) or
                np.any(ids >= len(target)) or not np.array_equal(inverse[ids], np.arange(len(ids)))):
            raise ValueError('Invalid saved face/graph mapping')
        executed = {int(e['requester_face']) for e in t['event']['edge_events']}
        budgets = np.asarray(graph['node_features'])[:, 6].astype(np.float32).copy()
        visible = np.asarray(t['visible'], dtype=np.int64)
        remaining = np.asarray(t['remaining_budget'])
        if visible.shape != remaining.shape or np.any(visible < 0) or np.any(visible >= len(inverse)):
            raise ValueError('Invalid saved candidate budgets')
        for face, value in zip(visible, remaining):
            if value >= 0:
                if inverse[face] < 0 or value > t['round_budget']:
                    raise ValueError('Candidate budget or graph mapping invalid')
                budgets[inverse[face]] = value / t['round_budget']
        rows.append({'graph': graph, 'values': target[ids], 'valid': np.isfinite(target[ids]),
                     'executed': np.isin(ids, list(executed)), 'episode_id': episode['episode_id'],
                     'budgets': budgets, 'valid_targets_outside_graph': int(np.isfinite(target).sum() - np.isfinite(target[ids]).sum())})
    return rows


def compare_fold(train, validation, *, steps, lr, seed):
    train_values = np.concatenate([row['values'][row['valid']] for row in train])
    if not len(train_values):
        raise ValueError('Training fold has no valid face targets')
    mean = float(train_values.mean())
    scale = float(train_values.std())
    if scale < 1e-8:
        scale = 1.
    results = {}
    for name, cls in (('face', lambda: FFTFaceValueGNN(detail=True, detail_window='paired_capacity')),
                      ('global', GlobalFFTFaceValueGNN)):
        torch.manual_seed(seed)
        model = cls()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        count = sum(int(row['valid'].sum()) for row in train)
        for _ in range(steps):
            optimizer.zero_grad()
            for row in train:
                valid = row['valid']
                if valid.any():
                    predictions = model.values(row['graph'], row['budgets'])[torch.as_tensor(valid)]
                    target = torch.as_tensor((row['values'][valid] - mean) / scale, dtype=predictions.dtype)
                    ((predictions - target).square().sum() / count).backward()
            optimizer.step()
        results[name] = model
    target, predictions, active = [], {'face': [], 'global': [], 'baseline': []}, []
    with torch.no_grad():
        for row in validation:
            valid = row['valid']
            target.extend(row['values'][valid].tolist())
            active.extend(row['executed'][valid].tolist())
            predictions['baseline'].extend([mean] * int(valid.sum()))
            for name, model in results.items():
                values = model.values(row['graph'], row['budgets']).cpu().numpy()[valid] * scale + mean
                predictions[name].extend(values.tolist())
    target, active = np.asarray(target), np.asarray(active, dtype=bool)
    return {name: {'all_valid_faces': metrics(target, p),
                   'executed_faces': metrics(target[active], np.asarray(p)[active])}
            for name, p in predictions.items()}
