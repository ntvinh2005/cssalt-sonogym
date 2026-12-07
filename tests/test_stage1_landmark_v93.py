import copy
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v93 import gate, guard_candidate


class ConservativeForegroundTests(unittest.TestCase):
    def test_veto_only_removes_previously_eligible_target_points(self):
        probabilities = np.array([
            [.02, .93, .03, .02],
            [.1, .7, .1, .1],
            [.4, .3, .2, .1],
            [.1, .1, .2, .6],
        ], dtype=np.float32)
        labels = probabilities.argmax(axis=1)
        score = np.array([.85, .84, .99, .97])
        unknown = gate(probabilities, labels, score, .85, .60)
        other = gate(probabilities, labels, score, .85, .60, report_other=True)
        np.testing.assert_array_equal(unknown["removed"], [True, False, False, False])
        np.testing.assert_array_equal(unknown["semantic"], [-1, 1, 0, 3])
        np.testing.assert_array_equal(unknown["display_semantic"], [-1, 1, -1, 3])
        self.assertEqual(other["semantic"][0], 4)
        for result in (unknown, other):
            np.testing.assert_array_equal(result["decoder_probability"][1:], probabilities[1:])
        np.testing.assert_array_equal(unknown["decoder_probability"], other["decoder_probability"])

    def test_guard_rejects_improvement_with_worse_sp_fragments(self):
        base = {part: {"matched_50": 5, "matched_75": 4, "fragmented": 0, "merged": 0,
                       "largest_cluster_reference_coverage": .95, "duplicate_pure_predictions": 0}
                for part in ("TP", "SAP", "SP")}
        repaired = copy.deepcopy(base)
        repaired["SP"].update(matched_50=6, fragmented=1)
        summary = {
            "cohorts": {"calibration": {"G0": base, "G1": repaired}},
            "retention": {"calibration": {"G1": {"overall": {"qualified_other_reduction": .45},
                "per_class": {p: {"routing_recall_loss": .01} for p in base}}}},
        }
        cfg = {"selection_cohorts": ["calibration"], "minimum_other_relative_reduction": .20,
               "hard_max_target_routing_loss": .05, "preferred_max_target_routing_loss": .03,
               "maximum_sap_coverage_loss": .03}
        self.assertEqual(guard_candidate(summary, "G1", cfg)["failures"], ["calibration:SP_fragmented"])
        repaired["SP"]["fragmented"] = 0
        self.assertTrue(guard_candidate(summary, "G1", cfg)["pass"])
