import copy
import io
import unittest

import numpy as np
import torch

from meshutils import subdivide_longest_edges
from nerf.refinement_candidates import CategoricalFaceDecisions, candidates_in_face_id_order
from nerf.refinement_ppo import FaceValueGNN, prepare_ppo_batch, ppo_update, ppo_surrogate, paired_credit_breakdown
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
    def test_paired_credit_distinguishes_missing_passive_returns(self):
        region = {'rgb': {'count': np.array([4, 5, 6])},
                  'detail': {'count': np.array([2, 0, 3]), 'missing': np.array([False, True, False])}}
        transition = {'reward_source': 'paired', 'reward': np.array([.1, .2, np.nan]),
                      'event': {'passive_faces': [1, 2],
                                'edge_events': [{'requester_face': 0, 'affected_faces': [0, 1, 2]}]},
                      'paired_reward_diagnostics': {'fixed_old_pixel_region': region}}
        step = {'face': 0, 'status': 'executed', 'target': 4., 'baseline': .5,
                'raw_advantage': 3.5, 'advantage': 1.}
        result = paired_credit_breakdown(transition, np.array([1.5, 2.5, np.nan]), step)
        self.assertEqual(result['requester']['immediate_reward'], .1)
        self.assertEqual(result['requester']['lineage_return'], 1.5)
        included, missing = result['passive_neighbors']
        self.assertEqual(included['immediate_reward'], .2)
        self.assertTrue(included['detail_missing']); self.assertEqual(included['detail_valid_pixels'], 0)
        self.assertTrue(included['included_in_target'])
        self.assertIsNone(missing['lineage_return']); self.assertFalse(missing['included_in_target'])
        self.assertEqual(result['target'], 4.)
        self.assertEqual(result['normalized_advantage'], 1.)

    def test_epoch_observation_does_not_change_update_or_rng(self):
        def run(observe):
            torch.manual_seed(17)
            actor, transition = self.transition()
            critic = Critic()
            batch, _ = prepare_ppo_batch(actor, critic, [transition], [np.array([1., 2., 3., 4.])])
            optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=.01)
            snapshots = []
            def record(epoch, metrics):
                buffer = io.BytesIO()
                torch.save({'policy': actor.state_dict(), 'critic': critic.state_dict(),
                            'optimizer': optimizer.state_dict(), 'metrics': metrics}, buffer)
                snapshots.append((epoch, buffer.getvalue()))
            metrics = ppo_update(actor, critic, optimizer, batch, epochs=3,
                                 epoch_observer=record if observe else None)
            return actor.state_dict(), critic.state_dict(), optimizer.state_dict(), metrics, torch.get_rng_state(), snapshots
        a, b = run(False), run(True)
        for x, y in zip(a[:3], b[:3]):
            from scripts.compare_uv_resume import Comparison
            c = Comparison(0., 0.); c.group('state', x, y)
            self.assertFalse(c.failures)
        self.assertEqual(a[3], b[3]); torch.testing.assert_close(a[4], b[4], rtol=0, atol=0)
        self.assertEqual([x[0] for x in b[5]], [1, 2, 3])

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

    def test_face_id_order_stabilizes_sampling_and_replay(self):
        vertices, faces, features, graph = HybridCategoricalTest().geometry()
        features[:, 0] = np.arange(len(faces)) + .25
        actor = FakePolicy()
        sampled = []
        for order, canonical in (([3, 0, 1], True), ([1, 3, 0], True), ([3, 0, 1], False)):
            ids, rows = np.array(order), features[order]
            if canonical:
                ids, rows = candidates_in_face_id_order(ids, rows)
                np.testing.assert_array_equal(ids, [0, 1, 3])
            else:
                np.testing.assert_array_equal(ids, order)
            np.testing.assert_array_equal(rows, features[ids])
            decisions = CategoricalFaceDecisions(actor, ids, rows, 3, graph,
                                                 generator=torch.Generator().manual_seed(7))
            mask = np.isin(np.arange(len(faces)), ids)
            _, _, _, event = subdivide_longest_edges(vertices, faces, mask, True, ids, 3, decisions)
            transition = {
                'visible': ids, 'policy_graph': graph, 'event': event, 'actions': decisions.actions,
                'decision_mask': decisions.decided, 'decision_log_probabilities': decisions.log_probabilities,
                'decision_order': decisions.decision_order, 'remaining_budget': decisions.remaining,
                'round_budget': 3, 'allow_stop': False, 'stop_event': None,
                'action_mode': 'categorical', 'sampling_mode': 'stochastic',
            }
            batch, _ = prepare_ppo_batch(actor, Critic(), [transition], [np.arange(1., 5.)])
            for step in batch[0]['steps']:
                self.assertEqual(ids[step['index']], step['face'])
                self.assertEqual(step['old_logp'], decisions.log_probabilities[step['index']])
                self.assertAlmostEqual(np.exp(step['old_logp']), decisions.probabilities[step['index']], places=7)
            sampled.append(decisions)

        for key in ('candidates', 'features', 'decision_order', 'actions', 'probabilities',
                    'remaining', 'log_probabilities'):
            np.testing.assert_array_equal(getattr(sampled[0], key), getattr(sampled[1], key))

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

    def test_leave_one_out_credit_and_actor_only_update(self):
        actor, first = self.transition(seed=7)
        _, second = self.transition(seed=9)
        returns = [np.array([1., 2., 3., 4.]), np.array([4., 5., 6., 7.])]
        batch, stats = prepare_ppo_batch(actor, None, [first, second], returns)
        valid = [s for item in batch for s in item['steps'] if s['target'] is not None]
        self.assertGreaterEqual(len(valid), 2)
        for step in valid:
            others = [x['target'] for x in valid if x is not step]
            self.assertAlmostEqual(step['baseline'], np.mean(others))
            self.assertAlmostEqual(step['raw_advantage'], step['target'] - np.mean(others))
        self.assertAlmostEqual(np.mean([s['advantage'] for s in valid]), 0.)
        self.assertEqual(stats['valid_critic_samples'], 0)
        self.assertTrue(all(s['advantage'] is None for item in batch for s in item['steps'] if s['status'] != 'executed'))
        for item in batch:
            for step in item['steps']:
                if step['target'] is None:
                    continue
                edge = next(e for e in item['transition']['event']['edge_events'] if e['requester_face'] == step['face'])
                vals = returns[0 if item is batch[0] else 1]
                expected = vals[step['face']] + sum(vals[n] for n in edge['affected_faces']
                    if n in item['transition']['event']['passive_faces'] and np.isfinite(vals[n]))
                self.assertAlmostEqual(step['target'], expected)
        before = actor.weight.detach().clone()
        metrics = ppo_update(actor, None, torch.optim.Adam(actor.parameters(), lr=.01), batch, epochs=2)
        self.assertAlmostEqual(metrics[0]['ratio_mean'], 1., places=5)
        self.assertTrue(all(m['value_loss'] is None for m in metrics))
        self.assertFalse(torch.equal(before, actor.weight))

    def test_leave_one_out_insufficient_samples_skips_update(self):
        actor, transition = self.transition()
        no_batch, no_stats = prepare_ppo_batch(actor, None, [transition], [np.full(4, np.nan)])
        self.assertEqual(no_stats['update_skipped_reason'], 'fewer_than_two_valid_decisions')
        self.assertEqual(ppo_update(actor, None, torch.optim.Adam(actor.parameters()), no_batch), [])
        face = next(e['requester_face'] for e in transition['event']['edge_events'])
        values = np.full(4, np.nan); values[face] = 3.
        batch, stats = prepare_ppo_batch(actor, None, [transition], [values])
        self.assertEqual(stats['valid_return_samples'], 1)
        self.assertEqual(stats['valid_actor_samples'], 0)
        step = next(s for s in batch[0]['steps'] if s['target'] is not None)
        self.assertIsNone(step['baseline'])
        self.assertIsNone(step['advantage'])
        self.assertEqual(ppo_update(actor, None, torch.optim.Adam(actor.parameters()), batch), [])

    def test_sampled_stop_is_replayed_without_invented_advantage(self):
        vertices, faces, features, graph = HybridCategoricalTest().geometry()
        actor = FakePolicy(stop=100.)
        decisions = CategoricalFaceDecisions(actor, np.arange(4), features, 3, graph,
                                             generator=torch.Generator().manual_seed(0), allow_stop=True)
        _, _, _, event = subdivide_longest_edges(vertices, faces, np.ones(4, bool), True, np.arange(4), 3, decisions)
        self.assertTrue(event['stopped'])
        self.assertEqual(decisions.stop_event['candidate_faces'], [0, 1, 2, 3])
        self.assertEqual(decisions.stop_event['round_budget'], 3)
        transition = {'visible': np.arange(4), 'policy_graph': graph, 'event': event, 'actions': decisions.actions,
                      'decision_mask': decisions.decided, 'decision_log_probabilities': decisions.log_probabilities,
                      'decision_order': np.asarray(decisions.decision_order), 'remaining_budget': decisions.remaining,
                      'round_budget': 3, 'allow_stop': True, 'stop_event': decisions.stop_event,
                      'action_mode': 'categorical', 'sampling_mode': 'stochastic'}
        batch, stats = prepare_ppo_batch(actor, Critic(), [transition], [np.ones(4)])
        self.assertEqual(stats['valid_actor_samples'], 0)
        self.assertEqual(stats['valid_critic_samples'], 4)
        self.assertIsNone(batch[0]['steps'][-1]['advantage'])
        bad = dict(transition, stop_event=dict(decisions.stop_event, candidate_faces=[1, 0, 2, 3]))
        with self.assertRaisesRegex(ValueError, 'candidate set or budget'):
            prepare_ppo_batch(actor, Critic(), [bad], [np.ones(4)])
        legacy_stop = {k: v for k, v in decisions.stop_event.items()
                       if k not in ('state_version', 'candidate_faces', 'round_budget')}
        legacy = dict(transition, stop_event=legacy_stop)
        legacy_batch, _ = prepare_ppo_batch(actor, Critic(), [legacy], [np.ones(4)])
        self.assertIsNone(legacy_batch[0]['steps'][-1]['advantage'])


if __name__ == '__main__':
    unittest.main()
