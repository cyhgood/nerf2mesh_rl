import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from nerf.refinement_critic_comparison import checked_returns, graph_rows, metrics
from nerf.refinement_fft import FFT_CAPACITY_FEATURE_VERSION
from nerf.refinement_gnn import fft_detail_width
from nerf.refinement_rl import file_sha256
from nerf.refinement_uv_episodes import EPISODE_VERSION


def graph(n):
    return {'node_features': np.zeros((n, fft_detail_width('paired_capacity')), dtype=np.float32),
            'node_to_face': np.arange(n), 'face_to_node': np.arange(n),
            'edge_index': np.empty((2, 0), dtype=np.int64),
            'edge_features': np.empty((0, 2), dtype=np.float32),
            'edge_feature_valid': np.empty((0, 2), dtype=bool), 'edge_length_scale': 1.,
            'texture_feature_version': FFT_CAPACITY_FEATURE_VERSION}


def episode(source, identifier):
    return {'episode_id': identifier, 'source': source, 'bootstrap_sha256': source['bootstrap_sha256'],
            'transitions': [
                {'faces_before': 2, 'faces_after': 3, 'reward': np.array([1., 2.]),
                 'parent_face_id': np.array([0, 0, 1]), 'child_areas': np.array([.2, .8, 1.]),
                 'policy_graph': graph(2), 'event': {'added_faces': 1, 'edge_events': [{'requester_face': 0}], 'passive_faces': [1]},
                 'visible': np.array([0]), 'remaining_budget': np.array([2]), 'round_budget': 2},
                {'faces_before': 3, 'faces_after': 3, 'reward': np.array([3., 5., 7.]),
                 'parent_face_id': np.arange(3), 'child_areas': np.ones(3),
                 'policy_graph': graph(3), 'event': {'added_faces': 0, 'edge_events': []},
                 'visible': np.array([], dtype=int), 'remaining_budget': np.array([], dtype=int), 'round_budget': 2}]}


def test_strict_count_mapping_propagates_missing_without_zero_fill():
    data = episode({'bootstrap_sha256': 'a'}, 1)['transitions']
    targets, missing = checked_returns(data, .5)
    np.testing.assert_allclose(targets['area'][0], [3.3, 5.5])
    np.testing.assert_allclose(targets['count_strict'][0], [1 + .5 * 2 / 3 * 8, 2 + .5 * 2 / 3 * 7])
    data[1]['reward'][1] = np.nan
    targets, missing = checked_returns(data, .5)
    assert np.isnan(targets['count_strict'][0][0])
    assert missing['count_strict'][0].tolist() == [1, 0]
    assert np.isfinite(targets['area'][0][0])
    data[0]['parent_face_id'][0] = 2
    with pytest.raises(ValueError, match='parent indices'):
        checked_returns(data, .5)


def test_face_roles_reject_overlap_and_undefined_metrics():
    source = {'bootstrap_sha256': 'a'}
    item = episode(source, 1)
    targets, _ = checked_returns(item['transitions'], .5)
    item['transitions'][0]['event']['passive_faces'] = [0]
    with pytest.raises(ValueError, match='overlapping'):
        graph_rows(item, targets['area'])
    assert metrics([], [])['mse'] is None
    assert metrics([1., 1.], [2., 3.])['explained_variance'] is None
    assert metrics([1., 1.], [2., 3.])['correlation'] is None


def test_read_only_two_source_folds_and_metrics(tmp_path):
    sources = [{'id': 'a', 'bootstrap_sha256': 'a'}, {'id': 'b', 'bootstrap_sha256': 'b'}]
    campaign = {'version': EPISODE_VERSION, 'active': None, 'pending': [],
                'config': {'options': {'refine_multiround_gamma': .5}, 'source_registry': {'sources': sources},
                           'updates': 1, 'episodes_per_update': 2}, 'updates': [{}],
                'completed_episodes': [episode(sources[0], 1), episode(sources[1], 2)]}
    checkpoint, report = tmp_path / 'episodes.pt', tmp_path / 'result.json'
    torch.save(campaign, checkpoint)
    digest = file_sha256(str(checkpoint))
    subprocess.run([sys.executable, 'scripts/compare_episode_critics.py', '--episodes', str(checkpoint),
                    '--output', str(report), '--steps', '1'], check=True, capture_output=True, text=True)
    result = json.loads(report.read_text())
    assert file_sha256(str(checkpoint)) == digest
    assert len(result['folds']) == 2
    for fold in result['folds']:
        assert set(fold['train_episodes']).isdisjoint(fold['validation_episodes'])
        for target in ('area', 'count_strict'):
            models = fold['targets'][target]
            for metric in ('all_valid_faces', 'executed_faces'):
                assert models['face'][metric]['count'] == models['global'][metric]['count'] == models['baseline'][metric]['count']
            assert models['face']['all_valid_faces']['count'] == 5
            assert models['face']['executed_faces']['count'] == 1
            assert models['face']['passive_faces']['count'] == 1
            assert models['face']['other_faces']['count'] == 3
            for name in ('face', 'global', 'baseline'):
                assert [row['step'] for row in models['curve'][name]] == [0, 1]
                for row in models['curve'][name]:
                    for split in ('train', 'validation'):
                        assert row[split]['all_valid_faces']['count'] == 5
                        assert row[split]['executed_faces']['target_distribution']['count'] == 1
                        assert row[split]['executed_faces']['correlation'] is None
    summary = subprocess.run([sys.executable, 'scripts/summarize_episode_critics.py', str(report)],
                             check=True, capture_output=True, text=True)
    assert 'passive_faces: n=1' in summary.stdout
