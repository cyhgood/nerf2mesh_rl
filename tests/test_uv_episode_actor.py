from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from nerf.refinement_fft import CAPACITY_WINDOW, FFT_CAPACITY_FEATURE_VERSION
from nerf.refinement_gnn import RankedFFTFacePolicy
from nerf.refinement_rl import file_sha256
from nerf.refinement_uv_episode_actor import load_episode_actor
from nerf.refinement_uv_episodes import EPISODE_VERSION


def test_final_episode_actor_rejects_uncommitted_and_wrong_sources(tmp_path):
    bootstrap = tmp_path / 'bootstrap.pt'
    bootstrap.write_bytes(b'bootstrap')
    source = {'bootstrap': str(bootstrap), 'bootstrap_sha256': file_sha256(str(bootstrap))}
    registry = {'sources': [source], 'manifest_sha256': 'manifest'}
    settings = {'stage1_uv_joint': True, 'refine_fft_detail': True,
                'refine_fft_detail_window': CAPACITY_WINDOW, 'refine_texture_observation': 'fft',
                'refine_fft_cutoff': .08}
    graph = {'texture_feature_version': FFT_CAPACITY_FEATURE_VERSION}
    campaign = {'version': EPISODE_VERSION, 'config': {'source_registry': registry, 'options': settings,
                'updates': 1, 'episodes_per_update': 2}, 'updates': [{}], 'active': None, 'pending': [],
                'completed_episodes': [{'source': source, 'bootstrap_sha256': source['bootstrap_sha256'],
                                        'transitions': [{'policy_graph': graph}]} for _ in range(2)],
                'policy_state': {'policy': RankedFFTFacePolicy(detail=True, detail_window=CAPACITY_WINDOW).state_dict()}}
    path = tmp_path / 'episodes.pt'
    torch.save(campaign, path)
    with mock.patch('nerf.refinement_uv_episode_actor.load_sources', return_value=registry), \
            mock.patch('nerf.refinement_uv_episode_actor.validate_fft_graph'):
        actor, evidence = load_episode_actor(SimpleNamespace(), str(path), 'manifest', str(bootstrap))
        assert not actor.training and all(not p.requires_grad for p in actor.parameters())
        assert evidence['source'] == source and evidence['episode_sha256'] == file_sha256(str(path))
        campaign['pending'] = [{}]
        torch.save(campaign, path)
        with pytest.raises(ValueError, match='unfinished'):
            load_episode_actor(SimpleNamespace(), str(path), 'manifest', str(bootstrap))
        campaign['pending'] = []
        campaign['completed_episodes'][0]['transitions'][0]['policy_graph']['texture_feature_version'] = 'wrong'
        torch.save(campaign, path)
        with pytest.raises(ValueError, match='feature version'):
            load_episode_actor(SimpleNamespace(), str(path), 'manifest', str(bootstrap))
        campaign['completed_episodes'][0]['transitions'][0]['policy_graph']['texture_feature_version'] = FFT_CAPACITY_FEATURE_VERSION
        campaign['policy_state']['policy']['node_encoder.weight'] = torch.zeros(1, 1)
        torch.save(campaign, path)
        with pytest.raises(ValueError, match='architecture'):
            load_episode_actor(SimpleNamespace(), str(path), 'manifest', str(bootstrap))
        campaign['policy_state']['policy'] = RankedFFTFacePolicy(detail=True, detail_window=CAPACITY_WINDOW).state_dict()
        torch.save(campaign, path)
        bootstrap.write_bytes(b'tampered')
        with pytest.raises(ValueError, match='bootstrap'):
            load_episode_actor(SimpleNamespace(), str(path), 'manifest', str(bootstrap))
