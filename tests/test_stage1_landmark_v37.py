"""Verification of the hierarchy intervention and unknown-anchor boundary."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v37_audit import apply_levels, component_slots, decode
from workflows.multi_anatomy.stage1_landmark_v37_train import centers, instance_quality


class HierarchyTests(unittest.TestCase):
    def test_anonymous_owner_ids_and_missing_slot(self):
        observed = {i: {"s_common": x} for i, x in enumerate((40, 42, 20, -20))}
        a = component_slots(observed, {0: 1, 1: 1, 2: 2, 3: 3}, 20)
        b = component_slots(observed, {0: 7, 1: 7, 2: -18, 3: 8}, 20)
        self.assertEqual(a, {0: 0, 1: 0, 2: 1, 3: 3})
        self.assertEqual(a, b)

    def test_anchor_abstention_and_exact_measured_fallback(self):
        nodes = {1: {"s_common": 20, "reliability": 1}}
        prior = {"prior": {"gap": 14, "spacing": 19, "gap_sd": 4}}
        cfg = {"anchor_margin": .5, "absolute_anchor_limit": 3}
        claims, options = decode([{1: 0}], nodes, prior, {"valid": False}, cfg)
        self.assertEqual(claims, {})
        self.assertEqual(options, [[]])
        np.testing.assert_array_equal(apply_levels(np.array([0, 2, 1]), {1: [0]}, claims), [0, 2, 1])
        claims, _ = decode([{1: 0}], nodes, prior, {"valid": True, "s": 6}, cfg)
        self.assertEqual(claims, {1: 5})

    def test_family_balanced_center_and_unknown_points(self):
        xyz = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [10, 0, 0], [90, 90, 90]])
        y = np.array([3, 3, 3, 3, 0])
        part = np.array([0, 0, 0, 1, -1])
        np.testing.assert_array_equal(centers(xyz, y, part, True)[3], [5, 0, 0])
        np.testing.assert_array_equal(centers(xyz, y, part, False)[3], [0, 0, 0])

    def test_permutation_invariant_matching_retains_unassigned_points(self):
        pred, gt = np.array([27, 27, 4, -1, -1]), np.array([1, 1, 2, 2, 0])
        m = instance_quality(pred, gt, np.ones(5, bool))
        self.assertEqual((m["iou50"], m["iou75"], m["unassigned"], m["qualified"]), (2, 1, 1, 4))


if __name__ == "__main__":
    unittest.main()
