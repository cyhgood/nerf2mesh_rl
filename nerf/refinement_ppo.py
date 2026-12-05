"""PPO for sequential, without-replacement face requests.

Shared-edge credit is an approximation: an executed requester receives its own
lineage return plus valid passive neighbors' returns. Rejected requests and stop
have no invented actor advantage, but are always replayed in later denominators.
"""
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from nerf.refinement_gnn import TextureFacePolicy


class FaceValueGNN(TextureFacePolicy):
    def __init__(self):
        super().__init__()
        # The inherited action head is not part of the value model.
        del self.action
        self.value_head = nn.Sequential(nn.Linear(33, 32), nn.Tanh(), nn.Linear(32, 1))

    def values(self, graph, budgets=None):
        hidden = self.encode(graph)
        if budgets is None:
            budgets = np.asarray(graph['node_features'])[:, 6]
        budgets = torch.as_tensor(budgets, dtype=hidden.dtype, device=hidden.device).reshape(-1, 1)
        if len(budgets) != len(hidden):
            raise ValueError('PPO critic budget vector does not match graph nodes')
        return self.value_head(torch.cat((hidden, budgets), dim=1)).squeeze(-1)


def ppo_surrogate(logp, old_logp, advantage, clip):
    ratio = torch.exp(logp - old_logp)
    return -torch.minimum(ratio * advantage, ratio.clamp(1. - clip, 1. + clip) * advantage), ratio


def _steps(transition):
    if transition.get('action_mode') != 'categorical' or transition.get('sampling_mode') != 'stochastic':
        raise ValueError('PPO requires recorded stochastic categorical samples, never deterministic rank actions')
    # Replay the original distribution order, including legacy FFT trajectories
    # whose action arrays were indexed by selection rank instead of face ID.
    ids = np.asarray(transition['visible'], dtype=np.int64)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError('PPO candidate IDs must be a unique vector')
    n = len(ids); positions = {int(face): i for i, face in enumerate(ids)}
    graph = transition['policy_graph']
    mapping, inverse = np.asarray(graph['face_to_node']), np.asarray(graph['node_to_face'])
    if np.any(ids < 0) or np.any(ids >= len(mapping)):
        raise ValueError('PPO candidate face outside graph')
    nodes = mapping[ids]
    if np.any(nodes < 0) or np.any(nodes >= len(inverse)) or not np.array_equal(inverse[nodes], ids):
        raise ValueError('PPO graph/face mapping mismatch')
    order = list(map(int, transition['decision_order']))
    if len(order) != len(set(order)) or any(face not in positions for face in order):
        raise ValueError('PPO invalid or repeated decision order')
    chosen_indices = [positions[face] for face in order]
    decision_mask = np.asarray(transition['decision_mask'], dtype=bool)
    actions = np.asarray(transition['actions'], dtype=bool)
    old_logps = np.asarray(transition['decision_log_probabilities'], dtype=np.float64)
    budgets = np.asarray(transition['remaining_budget'], dtype=np.int64)
    if any(x.shape != (n,) for x in (decision_mask, actions, old_logps, budgets)):
        raise ValueError('PPO sampled action arrays do not match candidates')
    expected_mask = np.zeros(n, dtype=bool); expected_mask[chosen_indices] = True
    if not np.array_equal(expected_mask, decision_mask) or not np.array_equal(actions, expected_mask):
        raise ValueError('PPO candidate decisions do not match recorded sampled requests')
    budget = int(transition['round_budget'])
    if budget <= 0:
        raise ValueError('PPO round budget must be positive')
    event = transition['event']; statuses = event['request_status']
    if list(map(int, event.get('considered_faces', order))) != order or list(map(int, event.get('requested_faces', order))) != order:
        raise ValueError('PPO event request order does not match sampled decisions')
    edge_map = {int(e['requester_face']): e for e in event['edge_events']}
    if len(edge_map) != len(event['edge_events']):
        raise ValueError('PPO duplicate executed requester')
    removal = np.full(n, len(order) + 1, dtype=np.int64)
    steps = []
    remaining = int(transition.get('effective_face_budget', budget))
    if remaining < 0 or remaining > budget:
        raise ValueError('PPO effective face budget is invalid')
    initial_remaining = remaining
    for t, (face, index) in enumerate(zip(order, chosen_indices)):
        if remaining <= 0 or budgets[index] != remaining or not np.isfinite(old_logps[index]):
            raise ValueError('PPO recorded remaining budget or log probability is invalid')
        status = statuses.get(face, statuses.get(str(face)))
        if status not in ('executed', 'conflict', 'already_split', 'budget'):
            raise ValueError('PPO missing or invalid request execution status')
        if (status == 'executed') != (face in edge_map):
            raise ValueError('PPO execution status does not match shared-edge events')
        cost = int(edge_map[face]['added_faces']) if face in edge_map else 0
        if cost < 0 or cost > remaining:
            raise ValueError('PPO edge cost does not match budget')
        steps.append({'face': face, 'index': index, 'time': t, 'budget': remaining / budget,
                      'old_logp': float(old_logps[index]), 'status': status})
        removal[index] = t
        remaining -= cost
    if sum(int(edge['added_faces']) for edge in event['edge_events']) != initial_remaining - remaining:
        raise ValueError('PPO edge events include an unrecorded request')
    if int(event['added_faces']) != initial_remaining - remaining:
        raise ValueError('PPO total added faces do not match replayed budget')
    stop = transition.get('stop_event')
    if bool(event.get('stopped', False)) != (stop is not None):
        raise ValueError('PPO stop event does not match topology execution record')
    if stop is not None:
        if (not transition.get('allow_stop') or remaining <= 0 or int(stop['remaining']) != remaining or
                int(stop['remaining_candidates']) != n - len(order) or not np.isfinite(stop['log_probability'])):
            raise ValueError('PPO invalid stop state')
        if stop.get('state_version') is not None:
            if (stop['state_version'] != 'categorical_stop_state_v1' or
                    stop.get('round_budget') != budget or
                    stop.get('candidate_faces') != ids[removal >= len(order)].tolist()):
                raise ValueError('PPO saved stop candidate set or budget mismatch')
        steps.append({'face': None, 'index': None, 'time': len(order), 'budget': remaining / budget,
                      'old_logp': float(stop['log_probability']), 'status': 'stopped'})
    elif remaining > 0 and len(order) < n:
        raise ValueError('PPO trajectory ended before budget or candidates were exhausted')
    return ids, nodes, removal, steps, edge_map


def _condition(policy, hidden, removal, step, allow_stop):
    active = np.flatnonzero(removal >= step['time'])
    index = step['index']
    if index is None:
        if not allow_stop:
            raise ValueError('PPO stop action is unavailable')
        choice = len(active)
    else:
        choices = np.flatnonzero(active == index)
        if len(choices) != 1:
            raise ValueError('PPO action absent from replayed candidate set')
        choice = int(choices[0])
    fraction = step['budget']
    scores = policy.score(hidden[torch.as_tensor(active, dtype=torch.long)],
                          torch.full((len(active),), fraction, dtype=hidden.dtype, device=hidden.device))
    if allow_stop:
        stop = (policy.stop_score(fraction, hidden[torch.as_tensor(active, dtype=torch.long)])
                if getattr(policy, 'stateful_stop', False) else policy.stop_score(fraction))
        scores = torch.cat((scores, stop.reshape(1)))
    log_probs = torch.log_softmax(scores, dim=0)
    return log_probs[choice], -(log_probs.exp() * log_probs).sum()


def prepare_ppo_batch(actor, critic, transitions, returns, log_tolerance=2e-5):
    if len(transitions) != len(returns):
        raise ValueError('PPO returns do not match trajectory length')
    batch, raw_advantages = [], []
    valid_decisions = []
    with torch.no_grad():
        for transition, result in zip(transitions, returns):
            ids, nodes, removal, steps, edges = _steps(transition)
            values = np.asarray(result, dtype=np.float64)
            graph = transition['policy_graph']; graph_ids = np.asarray(graph['node_to_face'], dtype=np.int64)
            if (values.ndim != 1 or graph_ids.ndim != 1 or np.any(graph_ids < 0) or
                    np.any(graph_ids >= len(values)) or np.any(graph_ids >= len(graph['face_to_node'])) or
                    len(np.unique(graph_ids)) != len(graph_ids) or
                    not np.array_equal(np.asarray(graph['face_to_node'])[graph_ids], np.arange(len(graph_ids)))):
                raise ValueError('PPO value targets do not match graph faces')
            hidden = actor.encode(graph)[torch.as_tensor(nodes, dtype=torch.long)]
            node_budgets = np.asarray(graph['node_features'])[:, 6].astype(np.float32).copy()
            for step in steps:
                if step['index'] is not None:
                    node_budgets[nodes[step['index']]] = step['budget']
            value_pred = critic.values(graph, node_budgets).detach().cpu().numpy() if critic is not None else None
            if value_pred is not None and not np.isfinite(value_pred).all():
                raise ValueError('PPO critic produced nonfinite values')
            passive = set(map(int, transition['event']['passive_faces']))
            face_to_node = np.asarray(graph['face_to_node'])
            valid_targets = np.isfinite(values[graph_ids])
            for step in steps:
                logp, _ = _condition(actor, hidden, removal, step, transition.get('allow_stop', False))
                if not torch.isfinite(logp) or abs(float(logp) - step['old_logp']) > log_tolerance:
                    raise ValueError('PPO old log probability does not match replayed sampling state')
                step['target'] = None; step['old_value'] = None; step['baseline'] = None; step['raw_advantage'] = None; step['advantage'] = None
                face = step['face']
                if face is None and getattr(actor, 'stateful_stop', False):
                    active = np.flatnonzero(removal >= step['time'])
                    stop_value = actor.stop_value(step['budget'], hidden[torch.as_tensor(active, dtype=torch.long)])
                    if not torch.isfinite(stop_value):
                        raise ValueError('PPO stop value is nonfinite')
                    saved_stop = transition['stop_event']
                    if (saved_stop.get('policy_version') != 'candidate_summary_v1' or
                            not np.isfinite(saved_stop.get('value', np.nan)) or
                            abs(float(stop_value) - saved_stop['value']) > log_tolerance):
                        raise ValueError('PPO saved stop value does not match replayed state')
                    step['old_value'] = float(stop_value)
                if step['status'] != 'executed' or face is None or not np.isfinite(values[face]):
                    continue
                credit = float(values[face]); baseline = float(value_pred[face_to_node[face]]) if critic is not None else None
                for neighbor in edges[face]['affected_faces']:
                    neighbor = int(neighbor)
                    if neighbor in passive and np.isfinite(values[neighbor]):
                        if neighbor >= len(face_to_node) or face_to_node[neighbor] < 0:
                            raise ValueError('PPO passive face missing from saved graph')
                        credit += float(values[neighbor])
                        if critic is not None:
                            baseline += float(value_pred[face_to_node[neighbor]])
                step['target'] = credit
                valid_decisions.append(step)
                if critic is not None:
                    step['old_value'] = baseline
                    step['baseline'] = baseline
                    step['raw_advantage'] = credit - baseline
                    step['advantage'] = credit - baseline
                    raw_advantages.append(step['advantage'])
            batch.append({'transition': transition, 'nodes': nodes, 'removal': removal, 'steps': steps, 'node_budgets': node_budgets,
                          'critic_nodes': np.flatnonzero(valid_targets) if critic is not None else np.empty(0, dtype=np.int64),
                          'critic_targets': values[graph_ids][valid_targets].copy() if critic is not None else np.empty(0)})
    if critic is None and len(valid_decisions) >= 2:
        targets = np.asarray([step['target'] for step in valid_decisions], dtype=np.float64)
        total = float(targets.sum())
        for step in valid_decisions:
            step['baseline'] = (total - step['target']) / (len(targets) - 1)
            step['raw_advantage'] = step['target'] - step['baseline']
            step['advantage'] = step['raw_advantage']
            raw_advantages.append(step['advantage'])
    raw = np.asarray(raw_advantages, dtype=np.float64)
    mean = float(raw.mean()) if len(raw) else 0.
    std = float(raw.std()) if len(raw) > 1 else 1.
    if std < 1e-8: std = 1.
    for item in batch:
        for step in item['steps']:
            if step['advantage'] is not None:
                step['advantage'] = (step['advantage'] - mean) / std
    def distribution(values):
        values = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
        if not len(values):
            return {'count': 0, 'mean': None, 'min': None, 'median': None, 'max': None}
        return {'count': len(values), 'mean': float(values.mean()), 'min': float(values.min()),
                'median': float(np.median(values)), 'max': float(values.max())}
    return batch, {'valid_actor_samples': len(raw), 'valid_return_samples': len(valid_decisions),
                   'advantage_mean_before': mean if len(raw) else None,
                   'advantage_std_before': std if len(raw) else None,
                   'valid_critic_samples': sum(len(x['critic_nodes']) for x in batch),
                   'baseline_mode': 'critic' if critic is not None else 'leave_one_out',
                   'update_skipped_reason': ('fewer_than_two_valid_decisions' if critic is None and len(valid_decisions) < 2
                                             else 'no_valid_actor_samples' if not len(raw) else None),
                   'actor_update_skipped': not bool(len(raw)),
                   'return_distribution': distribution([s['target'] for s in valid_decisions]),
                   'baseline_distribution': distribution([s['baseline'] for s in valid_decisions]),
                   'raw_advantage_distribution': distribution([s['raw_advantage'] for s in valid_decisions]),
                   'normalized_advantage_distribution': distribution([s['advantage'] for s in valid_decisions])}


def paired_credit_breakdown(transition, lineage, step):
    """Describe the existing requester/passive credit; does not alter PPO."""
    lineage = np.asarray(lineage, dtype=np.float64)
    reward = np.asarray(transition['reward'], dtype=np.float64)
    info = transition['paired_reward_diagnostics']
    region = (info['original_detail_regions'] if transition.get('reward_source') == 'original'
              else info['fixed_old_pixel_region'])
    def number(value):
        return float(value) if np.isfinite(value) else None
    def face_record(face):
        return {'face': int(face), 'immediate_reward': number(reward[face]),
                'lineage_return': number(lineage[face]),
                'rgb_pixel_count': int(transition['reward_pixels'][face] if transition.get('reward_source') == 'original'
                                       else region['rgb']['count'][face]),
                'detail_valid_pixels': int(region['detail']['count'][face]),
                'detail_missing': bool(region['detail']['missing'][face]),
                'coverage_source': ('original_region_rgb_count_and_before_after_detail' if transition.get('reward_source') == 'original'
                                    else 'paired_fixed_old_pixel_region')}
    face = step['face']
    executed = step['status'] == 'executed' and face is not None
    requester = face_record(face) if face is not None else None
    eligible = executed and np.isfinite(lineage[face])
    passive = set(map(int, transition['event']['passive_faces']))
    neighbor_records = []
    if executed:
        edges = [edge for edge in transition['event']['edge_events'] if int(edge['requester_face']) == face]
        if len(edges) != 1:
            raise ValueError('Executed PPO requester must have exactly one edge event')
        for neighbor in map(int, edges[0]['affected_faces']):
            if neighbor in passive:
                record = face_record(neighbor)
                record['included_in_target'] = bool(eligible and np.isfinite(lineage[neighbor]))
                neighbor_records.append(record)
    return {'requester': requester, 'passive_neighbors': neighbor_records,
            'requester_included_in_target': bool(eligible),
            'target': step['target'], 'baseline': step['baseline'],
            'raw_advantage': step['raw_advantage'], 'normalized_advantage': step['advantage'],
            'definition': 'target sums requester lineage return and finite affected passive-neighbor lineage returns; approximate shared-edge credit'}


def ppo_update(actor, critic, optimizer, batch, clip=.2, epochs=3, value_coef=.5, entropy_coef=.01, epoch_observer=None):
    if not 0 < clip < 1 or epochs < 1 or min(value_coef, entropy_coef) < 0:
        raise ValueError('Invalid PPO hyperparameters')
    num_actor = sum(s['advantage'] is not None for item in batch for s in item['steps'])
    num_value = sum(len(item['critic_nodes']) for item in batch)
    logs = []
    if not num_actor and not num_value: return logs
    for epoch in range(epochs):
        optimizer.zero_grad(); policy_total = entropy_total = value_total = 0.
        ratios, kls, clipped = [], [], []
        for item in batch:
            graph = item['transition']['policy_graph']
            if len(item['critic_nodes']):
                if critic is None:
                    raise ValueError('PPO critic targets require a critic')
                critic_values = critic.values(graph, item['node_budgets'])
                loss_value = (critic_values[torch.as_tensor(item['critic_nodes'], dtype=torch.long)] -
                              torch.as_tensor(item['critic_targets'], dtype=critic_values.dtype)).square().sum() / num_value
                (value_coef * loss_value).backward()
                value_total += float(loss_value.detach())
            valid_steps = [step for step in item['steps'] if step['advantage'] is not None]
            if not valid_steps: continue
            hidden = actor.encode(graph)[torch.as_tensor(item['nodes'], dtype=torch.long)]
            terms = []
            for step in valid_steps:
                # Mask is reconstructed at backward time: no N-by-decisions matrix.
                def condition(embedding, step=step, removal=item['removal'], allow_stop=item['transition'].get('allow_stop', False)):
                    return _condition(actor, embedding, removal, step, allow_stop)
                logp, entropy = checkpoint(condition, hidden, use_reentrant=False)
                old = torch.tensor(step['old_logp'], dtype=logp.dtype)
                loss, ratio = ppo_surrogate(logp, old, torch.tensor(step['advantage'], dtype=logp.dtype), clip)
                terms.append((loss - entropy_coef * entropy) / num_actor)
                policy_total += float(loss.detach()) / num_actor
                entropy_total += float(entropy.detach()) / num_actor
                r = float(ratio.detach()); delta = float(logp.detach() - old)
                ratios.append(r); kls.append((r - 1.) - delta); clipped.append(abs(r - 1.) > clip)
            torch.stack(terms).sum().backward()
        params = [p for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in params])).item() if params else 0.
        if not np.isfinite(norm): raise ValueError('PPO gradients are nonfinite')
        optimizer.step()
        logs.append({'actor_loss': policy_total if num_actor else None, 'value_loss': value_total if num_value else None,
                     'entropy': entropy_total if num_actor else None, 'ratio_mean': float(np.mean(ratios)) if ratios else None,
                     'ratio_min': float(np.min(ratios)) if ratios else None, 'ratio_max': float(np.max(ratios)) if ratios else None,
                     'clip_fraction': float(np.mean(clipped)) if clipped else None,
                     'approx_kl': float(np.mean(kls)) if kls else None, 'valid_actor_samples': num_actor,
                     'valid_critic_samples': num_value, 'gradient_norm': float(norm)})
        if epoch_observer is not None:
            epoch_observer(epoch + 1, logs[-1])
    return logs

class FFTFaceValueGNN(FaceValueGNN):
    def __init__(self, detail=False, detail_window='same_face'):
        super().__init__()
        self.fft_detail = detail
        self.detail_window = detail_window
        if detail:
            from nerf.refinement_gnn import fft_detail_width
            self.node_encoder = nn.Linear(fft_detail_width(detail_window) - 1, 32)

    def encode(self, graph):
        from nerf.refinement_gnn import SparseFacePolicy, validate_fft_graph

        validate_fft_graph(graph, self.fft_detail, self.detail_window)
        return SparseFacePolicy.encode(self, graph)
