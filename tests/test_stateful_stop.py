import copy
import types

import numpy as np
import pytest
import torch

from meshutils import subdivide_longest_edges
from nerf.refinement_candidates import CategoricalFaceDecisions
from nerf.refinement_gnn import RankedTextureFacePolicy
from nerf.refinement_multiround import _stop_termination_reason
from nerf.refinement_ppo import prepare_ppo_batch
from test_hybrid_categorical import HybridCategoricalTest


def actor_and_graph():
    vertices, faces, features, graph = HybridCategoricalTest().geometry()
    actor = RankedTextureFacePolicy(stateful_stop=True)
    def encode(self, graph):
        return torch.nn.functional.pad(torch.as_tensor(graph['node_features'][:, :2]), (0, 30))
    actor.encode = types.MethodType(encode, actor)
    return actor, vertices, faces, features, graph


def test_state_summary_distinguishes_empty_and_zero():
    actor, *_ = actor_and_graph()
    empty = actor.stop_state(.5, torch.empty((0, 32)))
    zero = actor.stop_state(.5, torch.zeros((1, 32)))
    assert empty.shape == (67,) and empty[-2] == 1 and zero[-2] == 0
    assert torch.isfinite(actor.stop_score(.5, torch.empty((0, 32))))
    assert torch.isfinite(actor.stop_value(.5, torch.empty((0, 32))))
    assert RankedTextureFacePolicy().stop_head.weight.shape == (1, 1)
    with pytest.raises(RuntimeError):
        RankedTextureFacePolicy().load_state_dict(actor.state_dict())


def test_first_stop_sampling_and_replay_without_fabricated_return():
    actor, vertices, faces, features, graph = actor_and_graph()
    with torch.no_grad():
        actor.stop_head.weight.zero_(); actor.stop_head.bias.fill_(100)
    decisions = CategoricalFaceDecisions(actor, np.arange(4), features, 3, graph,
                                         generator=torch.Generator().manual_seed(0), allow_stop=True)
    _, _, _, event = subdivide_longest_edges(vertices, faces, np.ones(4, bool), True, np.arange(4), 3, decisions)
    transition = {'visible': np.arange(4), 'policy_graph': graph, 'event': event, 'actions': decisions.actions,
                  'decision_mask': decisions.decided, 'decision_log_probabilities': decisions.log_probabilities,
                  'decision_order': np.asarray(decisions.decision_order), 'remaining_budget': decisions.remaining,
                  'round_budget': 3, 'allow_stop': True, 'stop_event': decisions.stop_event,
                  'action_mode': 'categorical', 'sampling_mode': 'stochastic'}
    batch, stats = prepare_ppo_batch(actor, None, [transition], [np.ones(4)])
    step = batch[0]['steps'][0]
    assert step['face'] is None and step['advantage'] is None and step['target'] is None
    assert step['old_value'] == pytest.approx(decisions.stop_event['value'])
    assert stats['valid_actor_samples'] == 0
    bad = copy.deepcopy(transition)
    bad['stop_event']['value'] += 1
    with pytest.raises(ValueError, match='stop value'):
        prepare_ppo_batch(actor, None, [bad], [np.ones(4)])
    assert _stop_termination_reason(event, 3) == 'policy_stop'


def test_exhaustion_reasons():
    actor, vertices, faces, features, graph = actor_and_graph()
    empty = CategoricalFaceDecisions(actor, np.array([], dtype=int), features[:0], 3, graph, allow_stop=True)
    _, _, _, event = subdivide_longest_edges(vertices, faces, np.zeros(4, bool), True, np.array([], dtype=int), 3, empty)
    assert not event['stopped'] and empty.stop_event is None
    assert _stop_termination_reason(event, 3) == 'candidates_exhausted'
    budgeted = CategoricalFaceDecisions(actor, np.arange(4), features, 0, graph, allow_stop=True)
    _, _, _, event = subdivide_longest_edges(vertices, faces, np.ones(4, bool), True, np.arange(4), 0, budgeted)
    assert not event['stopped'] and budgeted.stop_event is None
    assert _stop_termination_reason(event, 0) == 'budget_exhausted'


def test_changed_candidate_set_is_recomputed_and_replayed():
    actor, vertices, faces, features, graph = actor_and_graph()
    def stop_score(self, budget, hidden):
        return hidden.new_tensor(-100. if len(hidden) == 4 else 100.)
    actor.stop_score = types.MethodType(stop_score, actor)
    decisions = CategoricalFaceDecisions(actor, np.arange(4), features, 3, graph, deterministic=True, allow_stop=True)
    _, _, _, event = subdivide_longest_edges(vertices, faces, np.ones(4, bool), True, np.arange(4), 3, decisions)
    assert len(decisions.decision_order) == 1 and event['stopped']
    assert decisions.stop_event['candidate_faces'] == [i for i in range(4) if i != decisions.decision_order[0]]
    transition = {'visible': np.arange(4), 'policy_graph': graph, 'event': event, 'actions': decisions.actions,
                  'decision_mask': decisions.decided, 'decision_log_probabilities': decisions.log_probabilities,
                  'decision_order': np.asarray(decisions.decision_order), 'remaining_budget': decisions.remaining,
                  'round_budget': 3, 'allow_stop': True, 'stop_event': decisions.stop_event,
                  'action_mode': 'categorical', 'sampling_mode': 'stochastic'}
    batch, _ = prepare_ppo_batch(actor, None, [transition], [np.ones(4)])
    assert batch[0]['steps'][-1]['advantage'] is None
