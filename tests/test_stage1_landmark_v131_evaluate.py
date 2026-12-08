"""Regression checks for V13.1 numbering domains and evaluation isolation."""

from copy import deepcopy
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v9_evaluate import score_prediction
from workflows.multi_anatomy.stage1_landmark_v131_evaluate import (
    aggregate,
    anchor_metrics,
    audit_v13,
    ceiling,
    measure,
    paired_interval,
)


def scene():
    membership = np.repeat([7, 12, -1], (20, 20, 4))
    semantic = np.repeat([0, 1, 3, 2, 0, 3], (20, 20, 1, 1, 1, 1))
    truth = np.repeat([0, -1, 1, -1, -2, -1], (16, 4, 16, 5, 1, 2))
    owner = np.repeat([5, 4, 4, 3, 0, 4, 2, 0], (16, 4, 16, 4, 1, 1, 1, 1))
    part = np.repeat([0, 4, 1, -1, 3, 2, 0, -1], (16, 4, 16, 4, 1, 1, 1, 1))
    actor = {"membership": membership, "semantic": semantic, "xyz_mm": np.arange(132).reshape(44, 3),
             "vertex_index": np.arange(44), "probability": np.eye(4)[semantic]}
    refs = [{"identity": "L5_TP_L", "part": 0, "eligible": True, "side": 0, "vertices": np.arange(16)},
            {"identity": "L4_SAP_R", "part": 1, "eligible": True, "side": 1, "vertices": np.arange(20, 36)}]
    ref = {"truth": truth, "owner": owner, "part": part, "side": np.repeat([0, 1, -1], (20, 20, 4)),
           "lumbar": owner > 0, "sacrum": part == 3, "references": refs}
    labels = [{"id": 7, "part": 0, "level": 5, "relative": 1, "side": "L", "duplicate": False, "outlier": False},
              {"id": 12, "part": 1, "level": None, "relative": 2, "side": "R", "duplicate": False, "outlier": False}]
    positions = [{"slot": 0, "members": [7]}, {"slot": 1, "members": [12]}]
    result = {"anchor": {"s": 16., "valid": True, "interval": [10., 18.], "vertices": [40, 43]},
              "clusters": labels, "first_level": 5, "positions": positions,
              "chains": {"TP": {"positions": positions[:1]}, "SAP": {"positions": positions[1:]}},
              "primary": 0, "cross_chain_pairs": [], "hypotheses": [{"first_level": 5, "cost": 0.}],
              "reason": "supported sacral offset"}
    baseline = score_prediction(membership, semantic, truth, refs)
    return actor, result, ref, baseline


class NumberingEvaluation(unittest.TestCase):
    def test_metric_domains_and_one_level_per_cluster_ceiling(self):
        actor, result, ref, baseline = scene()
        report = measure(actor, result, ref, baseline)
        self.assertEqual(report["owner"], {k: v for k, v in report["domains"]["owner"].items()
                                          if k != "part_level_correct"})
        self.assertEqual(report["domains"]["owner"]["qualified"], 42)
        self.assertEqual(report["domains"]["target_semantic"]["qualified"], 34)
        self.assertEqual(report["domains"]["complete_identity"]["qualified"], 32)
        self.assertEqual(report["domains"]["complete_identity"]["part_instance_level_correct"], 16)
        self.assertEqual(report["ceiling"]["owner"]["covered"], 40)
        self.assertEqual(report["ceiling"]["owner"]["max_correct"], 32)
        self.assertEqual(report["ceiling"]["target_semantic"]["max_correct"], 32)
        self.assertEqual(report["ceiling"]["structures"], {"eligible": 2, "numbered_50": 2, "numbered_75": 2})
        for conditional in report["conditional"].values():
            self.assertEqual((conditional["recovered"], conditional["assigned"], conditional["correct"]), (2, 1, 1))
        self.assertEqual(report["numbered_50"], 1)
        self.assertEqual(report["sequence"]["families"]["TP"]["final_labeling"]["correct"], 1)

    def test_anchor_bias_sign_and_interval_are_independent_of_validity(self):
        truth = {"s": 10., "valid": True}
        anchor = {"s": 16., "valid": True, "interval": [14., 18.]}
        first = anchor_metrics(anchor, truth)
        self.assertEqual(first["signed_error_mm"], 6.)
        self.assertFalse(first["within_5_mm"])
        self.assertTrue(first["within_10_mm"])
        self.assertFalse(first["interval_contains_reference"])
        self.assertIsNone(anchor_metrics({**anchor, "valid": False}, truth)["signed_error_mm"])
        self.assertIsNone(anchor_metrics(anchor, {"s": 16., "valid": False})["within_5_mm"])

    def test_evaluator_leaves_actor_arrays_and_predictions_untouched(self):
        actor, result, ref, baseline = scene()
        original_actor, original_result = deepcopy(actor), deepcopy(result)
        audit = audit_v13(actor["xyz_mm"], actor, result, ref, baseline, {"s": 12., "valid": True})
        self.assertEqual(audit["anchor"]["selected_qualified_sacrum"], 1)
        self.assertEqual(audit["starting_level"]["first_position_reference_levels"], [5])
        self.assertNotEqual(audit["starting_level"]["qualified_l5_to_actor_edge_mm"],
                            audit["starting_level"]["qualified_l5_to_reference_edge_mm"])
        for key in actor:
            np.testing.assert_array_equal(actor[key], original_actor[key])
        self.assertEqual(result, original_result)
        np.testing.assert_array_equal(actor["membership"], original_actor["membership"])

    def test_aggregate_preserves_anatomy_and_structure_denominators(self):
        actor, result, ref, baseline = scene()
        row = measure(actor, result, ref, baseline)
        cohort = aggregate([row, row])
        self.assertEqual(cohort["domains"]["owner"]["qualified"], 84)
        self.assertEqual(cohort["structures"]["qualified"], 4)
        self.assertEqual(cohort["structures"]["numbered_50_recall_anatomy_macro"], .5)
        self.assertEqual(cohort["ceiling"]["owner"]["level_accuracy_ceiling"], 64 / 84)
        comparison = paired_interval({"a": row, "b": row}, {"a": row, "b": row},
                                     "numbered_50", "eligible_instances", draws=100)
        self.assertEqual(comparison["anatomy_macro_95_interval"], [0., 0.])
        self.assertEqual(comparison["micro_95_interval"], [0., 0.])
        inconsistent = {**row, "eligible_instances": 3}
        with self.assertRaisesRegex(ValueError, "denominators disagree"):
            aggregate([row, inconsistent])

    def test_ceiling_is_invariant_to_permuting_instance_identifiers(self):
        actor, _, ref, baseline = scene()
        expected = ceiling(actor, ref, baseline)
        actor["membership"] = np.where(actor["membership"] >= 0, 99 - actor["membership"], -1)
        baseline = score_prediction(actor["membership"], actor["semantic"], ref["truth"], ref["references"])
        self.assertEqual(expected, ceiling(actor, ref, baseline))


if __name__ == "__main__":
    unittest.main()
