import copy
import json
import os
import tempfile
import unittest

import numpy as np
import torch

from scripts.face_lineage import build, load_input, query


def fixture():
    first = {'round': 1, 'faces_before': 3, 'faces_after': 5, 'parent_face_id': [0, 0, 1, 1, 2],
             'event': {'edge_events': [{'edge': [0, 2], 'requester_face': 0, 'affected_faces': [0, 1],
                                        'midpoint_vertex': 4, 'added_faces': 2}],
                       'passive_faces': [1], 'added_faces': 2, 'request_status': {0: 'executed', 1: 'conflict'}},
             'reward': [1., float('nan'), 2.], 'lineage_return': [3., None, 4.],
             'reward_pixels': [4, 0, 2], 'silhouette_pixels': [4, 0, 2], 'grad_counts': [3, 0, 1],
             'reward_components': {'rgb': {'raw': [1., float('nan'), .1], 'weighted': [1., float('nan'), .1],
                                            'valid': [True, False, True], 'reason': [0, 1, 0]}},
             'ppo_decisions': [{'face': 0, 'status': 'executed', 'target': 4.5}]}
    second = {'round': 2, 'faces_before': 5, 'faces_after': 6, 'parent_face_id': [0, 0, 1, 2, 3, 4],
              'event': {'edge_events': [{'edge': [0, 4], 'requester_face': 0, 'affected_faces': [0],
                                         'midpoint_vertex': 5, 'added_faces': 1}],
                        'passive_faces': [], 'added_faces': 1, 'request_status': {0: 'executed'}},
              'reward': [8., 7., 6., 5., 4.]}
    third = {'round': 3, 'faces_before': 6, 'faces_after': 6, 'parent_face_id': list(range(6)),
             'event': {'edge_events': [], 'passive_faces': [], 'added_faces': 0, 'request_status': {}}}
    return [first, second, third]


class FaceLineageTests(unittest.TestCase):
    def test_multiround_shared_edge_and_rewards(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, 'forest')
            build(fixture(), {'format': 'test'}, output)
            root = query(output, uid=1)
            self.assertEqual([x['uid'] for x in root['children']], [4, 5])
            self.assertEqual([x['uid'] for x in root['current_descendants']], [8, 9, 5])
            self.assertEqual(root['events'][0]['role'], 'requester')
            self.assertEqual(root['observations_by_round'][0]['ppo_decision_combined_target']['target'], 4.5)
            passive = query(output, uid=2)
            self.assertEqual(passive['events'][0]['role'], 'passive')
            self.assertEqual([x['parent_uid'] for x in passive['children']], [2, 2])
            self.assertIsNone(passive['observations_by_round'][0]['values']['local_reward'])
            unchanged = query(output, round_number=3, face_index=5)
            self.assertEqual(unchanged['node']['uid'], 3)
            self.assertEqual([x['round'] for x in unchanged['observations_by_round']], [1, 2, 3])
            self.assertEqual([x['values']['local_reward'] for x in unchanged['observations_by_round']], [2., 4., None])
            self.assertEqual(len(query(output, uid=8)['ancestor_chain']), 2)
            with open(os.path.join(output, 'summary.json')) as f: summary = json.load(f)
            self.assertEqual(summary['rounds'][0]['active_split_faces'], 1)
            self.assertEqual(summary['rounds'][0]['passive_split_faces'], 1)
            self.assertEqual(summary['rounds'][-1]['max_depth'], 2)
            with self.assertRaises(FileExistsError): build(fixture(), {}, output)

    def test_errors_and_cleanup(self):
        cases = []
        bad = fixture(); bad[0]['parent_face_id'].pop(); cases.append(bad)
        bad = fixture(); bad[0]['parent_face_id'][0] = 3; cases.append(bad)
        bad = fixture(); bad[1]['faces_before'] = 6; cases.append(bad)
        bad = fixture(); bad[1]['round'] = 1; cases.append(bad)
        bad = fixture(); bad[1]['round'] = 4; cases.append(bad)
        bad = fixture(); bad[0]['event']['passive_faces'] = []; cases.append(bad)
        bad = fixture(); bad[0]['parent_face_id'] = [0, 0, 0, 1, 2]; cases.append(bad)
        with tempfile.TemporaryDirectory() as tmp:
            for i, bad in enumerate(cases):
                out = os.path.join(tmp, str(i))
                with self.subTest(i=i), self.assertRaises(ValueError): build(bad, {}, out)
                self.assertFalse(os.path.exists(out))

    def test_trajectory_and_json_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            rounds = fixture()
            path = os.path.join(tmp, 'trajectory.pt')
            torch.save({'history': rounds[:2], 'transitions': rounds[2:], 'completed': False}, path)
            loaded, meta = load_input(path)
            self.assertEqual(meta['format'], 'trajectory_pt')
            a = os.path.join(tmp, 'a'); build(loaded, meta, a)
            folder = os.path.join(tmp, 'records'); os.mkdir(folder)
            for r in rounds:
                item = copy.deepcopy(r)
                item['local_reward'] = item.pop('reward', None)
                item.pop('reward_components', None)
                if item['round'] == 1:
                    item['split_face_rewards'] = [{'face_id': 0, 'components': {'rgb': {'valid': True, 'raw': 1., 'weighted': 1., 'reason_code': 0}}}]
                with open(os.path.join(folder, 'round_{}.json'.format(r['round'])), 'w') as f:
                    json.dump(item, f)
            loaded, meta = load_input(folder)
            b = os.path.join(tmp, 'b'); build(loaded, meta, b)
            self.assertEqual(query(a, uid=1)['current_descendants'], query(b, uid=1)['current_descendants'])
            self.assertEqual(query(b, uid=1)['observations_by_round'][0]['reward_components']['rgb']['weighted'], 1.)
            self.assertIsNone(query(b, uid=3)['observations_by_round'][0]['reward_components']['rgb']['weighted'])
            with open(os.path.join(folder, 'round_1_pending.json'), 'w') as f: json.dump(rounds[0], f)
            loaded, meta = load_input(folder)
            with self.assertRaisesRegex(ValueError, 'unique and contiguous'): build(loaded, meta, os.path.join(tmp, 'c'))


if __name__ == '__main__': unittest.main()
