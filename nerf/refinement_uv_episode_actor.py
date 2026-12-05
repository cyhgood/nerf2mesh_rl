"""Verify the final actor and training sources of a completed UV campaign."""
import math
from pathlib import Path

import torch

from nerf.refinement_fft import CAPACITY_WINDOW, FFT_CAPACITY_FEATURE_VERSION
from nerf.refinement_gnn import RankedFFTFacePolicy, validate_fft_graph
from nerf.refinement_rl import file_sha256
from nerf.refinement_uv_episodes import EPISODE_VERSION
from nerf.refinement_uv_evaluation import _state_hash
from nerf.refinement_uv_sources import load_sources


def load_episode_actor(trainer, episode_path, manifest_path, bootstrap_path):
    """Load a frozen actor only after verifying a complete, committed campaign.

    The caller must supply trusted checkpoints: torch serialization can execute
    code. Source verification also checks dataset, mesh and checkpoint contents.
    """
    campaign_hash = file_sha256(episode_path)
    campaign = torch.load(episode_path, map_location='cpu')
    config = campaign.get('config', {})
    settings = config.get('options', {})
    registry = load_sources(trainer, manifest_path)
    if campaign.get('version') != EPISODE_VERSION or config.get('source_registry') != registry:
        raise ValueError('Episode version or verified source registry mismatch')
    updates = campaign.get('updates', [])
    if (campaign.get('active') is not None or campaign.get('pending') or
            not updates or len(updates) != config.get('updates')):
        raise ValueError('Episode campaign has unfinished or uncommitted updates')
    matches = [source for source in registry['sources']
               if Path(source['bootstrap']).resolve() == Path(bootstrap_path).resolve()]
    if len(matches) != 1 or file_sha256(bootstrap_path) != matches[0]['bootstrap_sha256']:
        raise ValueError('Selected bootstrap is not a verified campaign source')
    if (not settings.get('stage1_uv_joint') or not settings.get('refine_fft_detail') or
            settings.get('refine_fft_detail_window') != CAPACITY_WINDOW or
            settings.get('refine_texture_observation') != 'fft' or
            settings.get('refine_candidate_mode', 'area') != 'area' or
            settings.get('refine_candidate_fraction', .5) != .5):
        raise ValueError('Episode policy configuration is not paired-capacity FFT')
    cutoff = settings.get('refine_fft_cutoff')
    if not isinstance(cutoff, (int, float)) or not math.isfinite(cutoff) or not 0 < cutoff < math.sqrt(.5):
        raise ValueError('Invalid FFT cutoff in episode configuration')
    episodes = campaign.get('completed_episodes', [])
    if config.get('episodes_per_update', 0) < 2 or len(episodes) != config['episodes_per_update'] * len(updates):
        raise ValueError('Episode campaign does not contain all committed episodes')
    for episode in episodes:
        if not episode.get('transitions') or not any(episode.get('source') == s and
                episode.get('bootstrap_sha256') == s['bootstrap_sha256'] for s in registry['sources']):
            raise ValueError('Episode is missing verified source or transitions')
        for transition in episode['transitions']:
            graph = transition.get('policy_graph') or {}
            if graph.get('texture_feature_version') != FFT_CAPACITY_FEATURE_VERSION:
                raise ValueError('Episode graph feature version mismatch')
            validate_fft_graph(graph, True, CAPACITY_WINDOW)
    actor = RankedFFTFacePolicy(detail=True, detail_window=CAPACITY_WINDOW,
                                stateful_stop=settings.get('refine_rank_stop_state', False))
    state = (campaign.get('policy_state') or {}).get('policy')
    if not isinstance(state, dict):
        raise ValueError('Completed episode campaign has no final actor')
    try:
        actor.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError('Final actor architecture mismatch') from error
    if any(not torch.isfinite(value).all() for value in actor.state_dict().values()):
        raise ValueError('Final actor contains nonfinite weights')
    actor.fft_cutoff = float(cutoff)
    actor.allow_stop = bool(settings.get('refine_rank_stop', False))
    actor.candidate_settings = {'fraction': .5, 'min_area': settings.get('refine_min_face_area', 1e-12),
                                'ema_beta': settings.get('refine_gradient_ema_beta', .9),
                                'self_loops': settings.get('refine_graph_self_loops', False)}
    actor.eval()
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    if file_sha256(episode_path) != campaign_hash:
        raise ValueError('Episode checkpoint changed during verification')
    return actor, {'episode_sha256': campaign_hash, 'actor_sha256': _state_hash(actor.state_dict()),
                   'source': matches[0], 'manifest_sha256': registry['manifest_sha256']}
