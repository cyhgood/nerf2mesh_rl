import copy
import unittest

import numpy as np
import torch

from meshutils import subdivide_longest_edges
from nerf.refinement_candidates import CategoricalFaceDecisions
from nerf.refinement_ppo import FaceValueGNN, prepare_ppo_batch, ppo_update, ppo_surrogate
from nerf.refinement_gnn import policy_graph_state
from nerf.refinement_texture import TEXTURE_FEATURE_VERSION
from test_refinement_graph import graph as make_graph
from nerf.refinement_multiround import lineage_returns
from test_hybrid_categorical import FakePolicy, HybridCategoricalTest


class Critic(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.weight = torch.nn.Parameter(torch.tensor(.1))
    def values(self, graph, budgets=None): return torch.as_tensor(graph['node_features'][:, 0]) * self.weight


class PPOTest(unittest.TestCase):
    def test_graph_critic_reads_remaining_budget(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        graph, _, _, _ = make_graph(vertices, np.array([[0, 1, 2]]))
        graph['node_features'] = np.column_stack((graph['node_features'], np.zeros((1, 3), dtype=np.float32)))
        graph['metadata']['texture_feature_version'] = TEXTURE_FEATURE_VERSION
        state = policy_graph_state(graph)
        critic = FaceValueGNN()
        for parameter in critic.parameters(): torch.nn.init.constant_(parameter, .05)
        self.assertFalse(torch.allclose(critic.values(state, [0.]), critic.values(state, [1.])))

    def transition(self, seed=7):
        v, f, x, graph = HybridCategoricalTest().geometry()
        actor = FakePolicy()
        dec = CategoricalFaceDecisions(actor, np.arange(4), x, 3, graph, generator=torch.Generator().manual_seed(seed))
        _, _, parents, event = subdivide_longest_edges(v, f, np.ones(4, bool), True, np.arange(4), 3, dec)
        transition = {'visible': np.arange(4), 'policy_graph': graph, 'event': event, 'actions': dec.actions,
                      'decision_mask': dec.decided, 'decision_log_probabilities': dec.log_probabilities,
                      'decision_order': np.asarray(dec.decision_order), 'remaining_budget': dec.remaining,
                      'round_budget': 3, 'allow_stop': False, 'stop_event': None,
                      'action_mode': 'categorical', 'sampling_mode': 'stochastic', 'parent_face_id': parents}
        return actor, transition

    def test_ratio_one_clip_and_updates(self):
        loss, ratio = ppo_surrogate(torch.tensor([0., np.log(1.5)], dtype=torch.float32),
                                    torch.zeros(2), torch.tensor([1., 1.]), .2)
        torch.testing.assert_close(ratio, torch.tensor([1., 1.5]))
        torch.testing.assert_close(loss, torch.tensor([-1., -1.2]))
        negative, _ = ppo_surrogate(torch.tensor([np.log(1.5)], dtype=torch.float32),
                                    torch.zeros(1), torch.tensor([-1.]), .2)
        torch.testing.assert_close(negative, torch.tensor([1.5]))
        actor, transition = self.transition()
        critic = Critic()
        batch, stats = prepare_ppo_batch(actor, critic, [transition], [np.array([1., 2., 3., 4.])])
        self.assertGreater(stats['valid_actor_samples'], 0)
        before = actor.weight.detach().clone(); before_critic = critic.weight.detach().clone()
        optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=.01)
        metrics = ppo_update(actor, critic, optimizer, batch, epochs=3)
        self.assertAlmostEqual(metrics[0]['ratio_mean'], 1., places=5)
        self.assertEqual(len(metrics), 3)
        self.assertFalse(torch.equal(before, actor.weight))
        self.assertFalse(torch.equal(before_critic, critic.weight))

    def test_masks_conflict_and_invalid_returns(self):
        actor, transition = self.transition()
        self.assertIn('conflict', transition['event']['request_status'].values())
        critic = Critic()
        batch, stats = prepare_ppo_batch(actor, critic, [transition], [np.full(4, np.nan)])
        self.assertEqual(stats['valid_actor_samples'], 0)
        self.assertEqual(stats['valid_critic_samples'], 0)
        self.assertEqual(ppo_update(actor, critic, torch.optim.Adam(list(actor.parameters()) + list(critic.parameters())), batch), [])
        wrong = copy.deepcopy(transition); idx = wrong['decision_order'][-1]
        wrong['remaining_budget'][idx] += 1
        with self.assertRaisesRegex(ValueError, 'budget'):
            prepare_ppo_batch(actor, critic, [wrong], [np.ones(4)])
        wrong = copy.deepcopy(transition); wrong['sampling_mode'] = 'deterministic'
        with self.assertRaisesRegex(ValueError, 'stochastic'):
            prepare_ppo_batch(actor, critic, [wrong], [np.ones(4)])
        wrong = copy.deepcopy(transition); wrong['decision_log_probabilities'][wrong['decision_order'][0]] += 1
        with self.assertRaisesRegex(ValueError, 'log probability'):
            prepare_ppo_batch(actor, critic, [wrong], [np.ones(4)])

    def test_lineage_missing_children(self):
        transitions = [{'reward': np.array([1., 2.]), 'parent_face_id': np.array([0, 0, 1]), 'child_areas': np.array([1., 3., 1.])},
                       {'reward': np.array([3., np.nan, 4.]), 'parent_face_id': np.arange(3), 'child_areas': np.ones(3)}]
        returns = lineage_returns(transitions, .9)
        np.testing.assert_allclose(returns[0], [3.7, 5.6])

    def test_budget_rejection_replayed_before_valid_request(self):
        v, faces, x, graph = HybridCategoricalTest().geometry()
        actor = FakePolicy()
        selected = None
        for seed in range(100):
            dec = CategoricalFaceDecisions(actor, np.arange(4), x, 1, graph, generator=torch.Generator().manual_seed(seed))
            _, _, _, event = subdivide_longest_edges(v, faces, np.ones(4, bool), True, np.arange(4), 1, dec)
            if 'budget' in event['request_status'].values() and event['added_faces'] == 1:
                selected = (dec, event); break
        self.assertIsNotNone(selected)
        dec, event = selected
        transition = {'visible': np.arange(4), 'policy_graph': graph, 'event': event, 'actions': dec.actions,
                      'decision_mask': dec.decided, 'decision_log_probabilities': dec.log_probabilities,
                      'decision_order': np.asarray(dec.decision_order), 'remaining_budget': dec.remaining,
                      'round_budget': 1, 'allow_stop': False, 'stop_event': None,
                      'action_mode': 'categorical', 'sampling_mode': 'stochastic'}
        batch, stats = prepare_ppo_batch(actor, Critic(), [transition], [np.ones(4)])
        self.assertGreater(stats['valid_actor_samples'], 0)
        rejected = [s for s in batch[0]['steps'] if s['status'] == 'budget']
        self.assertTrue(rejected)
        self.assertTrue(all(s['advantage'] is None for s in rejected))

    def test_sampled_stop_is_replayed_without_invented_advantage(self):
        vertices, faces, features, graph = HybridCategoricalTest().geometry()
        actor = FakePolicy(stop=100.)
        decisions = CategoricalFaceDecisions(actor, np.arange(4), features, 3, graph,
                                             generator=torch.Generator().manual_seed(0), allow_stop=True)
        _, _, _, event = subdivide_longest_edges(vertices, faces, np.ones(4, bool), True, np.arange(4), 3, decisions)
        self.assertTrue(event['stopped'])
        transition = {'visible': np.arange(4), 'policy_graph': graph, 'event': event, 'actions': decisions.actions,
                      'decision_mask': decisions.decided, 'decision_log_probabilities': decisions.log_probabilities,
                      'decision_order': np.asarray(decisions.decision_order), 'remaining_budget': decisions.remaining,
                      'round_budget': 3, 'allow_stop': True, 'stop_event': decisions.stop_event,
                      'action_mode': 'categorical', 'sampling_mode': 'stochastic'}
        batch, stats = prepare_ppo_batch(actor, Critic(), [transition], [np.ones(4)])
        self.assertEqual(stats['valid_actor_samples'], 0)
        self.assertEqual(stats['valid_critic_samples'], 4)
        self.assertIsNone(batch[0]['steps'][-1]['advantage'])


if __name__ == '__main__':
    unittest.main()
