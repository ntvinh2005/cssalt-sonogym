"""Test measured point transitions, duplicate audits and engineering denominators."""

from copy import deepcopy
import unittest

import numpy as np

from test_stage1_landmark_v131_evaluate import scene
from workflows.multi_anatomy.stage1_landmark_v132_evaluate import (
    REASON_ID,
    _latent_positions,
    _target_shift,
    aggregate,
    compare,
    consensus_delta,
    engineering,
    measure,
    paired_targets,
    unassigned_reason_map,
)


class ConsensusEvaluation(unittest.TestCase):
    def test_unassigned_reasons_are_mutually_exclusive(self):
        actor, result, ref, baseline = scene()
        result["clusters"][1]["reason_code"] = "ambiguous_boundary"
        counts = measure(actor, result, ref, baseline)
        self.assertEqual(counts["domains"]["target_semantic"]["qualified"], 34)
        self.assertEqual(counts["domains"]["target_semantic"]["unknown"], 18)
        self.assertEqual(counts["unassigned_target"]["ambiguous_boundary"], 16)
        self.assertEqual(counts["unassigned_target"]["no_frozen_cluster_membership"], 2)
        self.assertEqual(sum(counts["unassigned_target"].values()), 18)
        self.assertEqual(sum(row["qualified"] for row in counts["target_levels"].values()), 34)
        expected = np.repeat([0, REASON_ID["ambiguous_boundary"], REASON_ID["no_frozen_cluster_membership"]],
                             (20, 20, 4))
        np.testing.assert_array_equal(unassigned_reason_map(actor, result), expected)

    def test_propagation_records_rescue_wrong_and_damage(self):
        actor, before, ref, baseline = scene()
        after = deepcopy(before)
        after["clusters"][0]["level"] = 4
        after["clusters"][1]["level"] = 4
        baseline["references"][1]["fragments"] = [1, 2]
        saved_actor = deepcopy(actor)
        changes = compare(actor, before, after, ref, baseline)
        self.assertEqual(changes["rescued"], 16)
        self.assertEqual(changes["rescued_on_fragmented_references"], 16)
        self.assertEqual(changes["previously_correct_damaged"], 16)
        self.assertEqual(changes["counts"]["correct"]["incorrect"], 16)
        self.assertEqual(changes["counts"]["unassigned"]["unassigned"], 2)
        self.assertEqual(changes["net_reduction_unassigned"], 16)
        for key in actor:
            np.testing.assert_array_equal(actor[key], saved_actor[key])

    def test_relative_gap_requires_agreement_on_both_sides(self):
        result = {"latent_positions": [{"slot": 2, "level": 3, "members": []}]}
        observed = [{"slot": 1, "owner": 4}, {"slot": 3, "owner": 2}]
        self.assertEqual(_latent_positions(result, observed, {2, 3, 4})[0]["outcome"], "supported_gap")
        self.assertEqual(_latent_positions(result, observed, {2, 4})[0]["outcome"], "no_eligible_reference")
        self.assertEqual(_latent_positions(result, observed[:1], {2, 3, 4})[0]["outcome"], "unscorable")
        observed[0]["owner"] = 5
        self.assertEqual(_latent_positions(result, observed, {2, 3, 4})[0]["outcome"], "inconsistent_relative_gap")

    def test_duplicate_relative_suppression_needs_anatomical_evidence(self):
        actor, result, ref, baseline = scene()
        result["duplicates"] = [{"id": 12, "kept": 7}]
        result["tracks"] = {"TP-A": {"positions": result["positions"][:1]}}
        first = measure(actor, result, ref, baseline)
        self.assertEqual(first["consensus"]["duplicate_outcomes"], {"incorrect": 1})
        self.assertEqual(first["consensus"]["track_reference_support"], {"TP-A": [5]})
        after = deepcopy(result)
        after["clusters"][1]["level"] = 4
        row = measure(actor, after, ref, baseline)
        delta = consensus_delta(row, first, [first])
        self.assertEqual(delta["new_correct_levels"], [4])
        self.assertEqual(delta["beyond_single_track_union"], [4])
        self.assertEqual(delta["preserved_correct_levels"], [5])

    def test_global_shift_requires_multiple_reference_levels(self):
        expected = np.array([5, 4, 3])
        target = np.ones(3, dtype=bool)
        self.assertEqual(_target_shift(np.array([4, 3, 2]), expected, target)["shift"], -1)
        self.assertEqual(_target_shift(np.array([5, 3, 2]), expected, target)["shift"], -1)
        self.assertFalse(_target_shift(np.array([4, 0, 0]), expected, target)["informative"])
        actor, result, ref, baseline = scene()
        row = measure(actor, result, ref, baseline)
        guards = engineering([row])
        self.assertFalse(guards["pass"])
        self.assertEqual(guards["rates"]["all_target_accuracy"]["denominator"], 34)
        self.assertIsNone(guards["rates"]["global_shift_rate"]["rate"])

    def test_aggregate_and_bootstrap_reuse_frozen_denominators(self):
        actor, result, ref, baseline = scene()
        row = measure(actor, result, ref, baseline)
        totals = aggregate({"A": row, "B": row})
        self.assertEqual(totals["target_levels"]["4"]["qualified"], 34)
        paired = paired_targets({"A": row, "B": row}, {"A": row, "B": row}, draws=50)
        self.assertEqual(paired["strict"]["anatomy_macro_95_interval"], [0., 0.])
        self.assertEqual(paired["target_overall"]["micro_difference"], 0.)


if __name__ == "__main__":
    unittest.main()
