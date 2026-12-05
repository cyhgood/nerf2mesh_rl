import copy

import numpy as np
import torch

from nerf.refinement_uv_evaluation import _state_hash
from nerf.refinement_ppo import prepare_ppo_batch, ppo_update
from scripts.diagnose_stop_replay import replay, run_scenario
from test_refinement_ppo import Critic
from test_stateful_stop import actor_and_graph


def test_both_forced_stops_replay_and_leave_source_actor_unchanged(tmp_path):
    actor, vertices, faces, _, graph = actor_and_graph()
    uv = np.array([[.1, .2], [.4, .2], [.25, .3], [.25, .1], [.5, .1], [.7, .1],
                   [.5, .3], [.75, .1], [.95, .1], [.75, .3]], dtype=np.float64)
    visible = np.arange(4)
    actor_hash = _state_hash(actor.state_dict())
    for after_split in (False, True):
        forced, transition, result = run_scenario(actor, graph, visible, vertices, faces, uv, faces, 3, 7, after_split)
        assert result['stop']['remaining'] == result['remaining_budget'] > 0
        assert (result['added_faces'] > 0) == after_split
        assert result['geometry_valid'] and result['uv_valid']
        expected = replay(forced, transition, len(faces))
        path = tmp_path / str(after_split)
        torch.save({'actor': forced.state_dict(), 'transition': transition}, path)
        saved = torch.load(path, weights_only=False)
        restored = copy.deepcopy(actor)
        restored.load_state_dict(saved['actor'])
        assert replay(restored, saved['transition'], len(faces)) == expected
        assert expected['actor_update_skipped'] and expected['advantage'] is None
    assert _state_hash(actor.state_dict()) == actor_hash


def test_no_actor_samples_can_update_critic_without_changing_actor():
    actor, vertices, faces, _, graph = actor_and_graph()
    uv = np.array([[.1, .2], [.4, .2], [.25, .3], [.25, .1], [.5, .1], [.7, .1],
                   [.5, .3], [.75, .1], [.95, .1], [.75, .3]])
    actor, transition, _ = run_scenario(actor, graph, np.arange(4), vertices, faces, uv, faces, 3, 7, False)
    critic = Critic()
    batch, stats = prepare_ppo_batch(actor, critic, [transition], [np.ones(4)])
    optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=.01)
    before = _state_hash(actor.state_dict())
    logs = ppo_update(actor, critic, optimizer, batch, epochs=1)
    assert stats['actor_update_skipped'] and logs[0]['valid_actor_samples'] == 0
    assert logs[0]['valid_critic_samples'] == 4 and _state_hash(actor.state_dict()) == before
