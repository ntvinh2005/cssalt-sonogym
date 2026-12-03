"""Focused checks for offline failure analysis metrics and association."""

import unittest

import numpy as np
from scipy.spatial import cKDTree

from workflows.multi_anatomy.failure_analysis import classify, peaks, sweep, taxonomy


class FailureDiagnosticsTest(unittest.TestCase):
    def test_saved_top_one_and_distinct_secondary_regions(self):
        heat = np.zeros((200, 150), dtype=np.float16)
        heat[50, 60:62] = .7
        heat[80, 70] = .5
        heat[80, 72] = .4
        saved = np.array([50., 60.5])
        found = peaks(heat, saved, .70012, 1.118)
        self.assertEqual(len(found), 2)
        np.testing.assert_array_equal(found[0][0], saved)
        self.assertEqual(found[0][1:], (.70012, 1.118))
        self.assertGreaterEqual(.5 * np.linalg.norm(found[0][0] - found[1][0]), 2)

    def test_interface_ambiguity(self):
        interface = {27: cKDTree([[10, 9]]), 28: cKDTree([[10, 11]])}
        self.assertEqual(classify([10, 10], interface, {})[0], "anatomically_uncertain")
        self.assertEqual(classify([10, 11], interface, {})[0], "L4")
        self.assertEqual(classify([20, 20], interface, {})[0], "non_bone_or_unmatched")

    def test_fpr_budget_and_rejection_taxonomy(self):
        record = {"core_mm": 1.0, "confidence": .4, "extent_mm": 2.,
                  "echo_mm": .5, "first_interface": "L5"}
        self.assertEqual(taxonomy([record], 2, .5)[0], "confidence_only")
        self.assertEqual(taxonomy([{**record, "confidence": .6, "extent_mm": 7.}], 2, .5)[0],
                         "extent_only")
        metrics = sweep({"score": np.array([.9, .7, .4]), "extent_mm": np.array([7., 2., 2.])},
                        np.array([2, 2, 0]), np.array([1., 1., 20.]))
        point = metrics["matched_fpr"]["0%"]
        self.assertEqual(point["fp"], 0)
        self.assertEqual(point["tp"], 1)
        self.assertEqual(point["fraction_positive_within_2mm"], .5)


if __name__ == "__main__":
    unittest.main()
