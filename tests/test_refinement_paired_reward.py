import unittest

import numpy as np

from nerf.refinement_multiround import edge_costs
from nerf.refinement_paired_reward import compare_fixed_regions, face_roles, paired_reward


def observation(faces, rgb, detail, valid):
    return dict(face=np.asarray(faces, dtype=np.int64), rgb=np.asarray(rgb, dtype=float),
                detail=np.asarray(detail, dtype=float), detail_valid=np.asarray(valid, dtype=bool))


class PairedRewardTest(unittest.TestCase):
    def test_passive_and_budget_rejected_can_overlap(self):
        event = {'edge_events': [{'requester_face': 0, 'added_faces': 2}],
                 'passive_faces': [1], 'request_status': {0: 'executed', 1: 'budget', 2: 'budget_not_considered'}}
        roles = face_roles(event, 4)
        np.testing.assert_array_equal(roles['active'], [1, 0, 0, 0])
        np.testing.assert_array_equal(roles['passive'], [0, 1, 0, 0])
        np.testing.assert_array_equal(roles['unsplit'], [0, 0, 1, 1])
        np.testing.assert_array_equal(roles['budget_rejected'], [0, 1, 0, 0])
        np.testing.assert_array_equal(roles['budget_not_considered'], [0, 0, 1, 0])

    def test_fixed_old_regions_and_child_ownership(self):
        before = observation([0, 0, 1, 1, -1, 1], [1]*6, [1]*6, [1]*6)
        control = observation([0, 0, 1, 0, -1, 1], [.6]*6, [.4]*6, [1, 0, 1, 1, 0, 1])
        refined = observation([0, 1, 2, 2, -1, 0], [.2]*6, [.1]*6, [1]*6)
        result = compare_fixed_regions([before], [control], [refined], [0, 0, 1], 2)
        np.testing.assert_array_equal(result['rgb']['count'], [2, 1])
        np.testing.assert_array_equal(result['detail']['count'], [1, 1])
        np.testing.assert_allclose(result['rgb']['improvement'], [.4, .4])
        np.testing.assert_allclose(result['detail']['improvement'], [.3, .3])
        self.assertEqual(result['exclusions']['control_owner_mismatch'], 1)
        self.assertEqual(result['exclusions']['refined_parent_mismatch'], 1)
        self.assertEqual(result['exclusions']['detail_missing_or_nonfinite'], 1)

    def test_missing_is_not_zero_and_cost_charged_once(self):
        before = observation([0, 1], [0., 0.], [0., 0.], [1, 0])
        control = observation([0, 1], [0., 0.], [0., 0.], [1, 0])
        refined = observation([0, 1], [0., 0.], [0., 0.], [1, 0])
        result = compare_fixed_regions([before], [control], [refined], [0, 1], 2)
        event = {'edge_events': [{'requester_face': 0, 'added_faces': 2}], 'added_faces': 2}
        costs = edge_costs(event, 2)
        reward, components = paired_reward(result, costs, 0., 1., .1)
        np.testing.assert_array_equal(costs, [2, 0])
        self.assertAlmostEqual(reward[0], -.2)
        self.assertTrue(np.isnan(reward[1]))
        self.assertFalse(components['detail']['valid'][1])

    def test_nonfinite_and_invalid_mapping(self):
        row = observation([0], [np.nan], [0.], [1])
        result = compare_fixed_regions([row], [row], [row], [0], 1)
        self.assertTrue(result['rgb']['missing'][0])
        self.assertFalse(result['detail']['missing'][0])
        with self.assertRaisesRegex(ValueError, 'mapping'):
            compare_fixed_regions([row], [row], [row], [1], 1)
        with self.assertRaisesRegex(ValueError, 'same views'):
            compare_fixed_regions([row], [], [row], [0], 1)


if __name__ == '__main__':
    unittest.main()
