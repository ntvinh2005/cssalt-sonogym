"""Exact-index and reference-isolation regressions for V13.4-A evaluation."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from test_stage1_landmark_v131_evaluate import scene
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import (
    conditioned, export_mask, paired_targets, perfect_mask, preservation, score, summary,
    whole_case_oracle,
)


class ExactOracleEvaluation(unittest.TestCase):
    def setUp(self):
        self.actor = {"vertex_index": np.array([42, 8, 200, 5, 10, 78, 6]),
                      "membership": np.array([7, 7, 7, 7, 12, -1, 12])}
        self.ref = {"owner": np.array([1, 2, 1, 2, 4, 5, 2]),
                    "lumbar": np.ones(7, dtype=bool), "part": np.array([0, 0, 0, 0, 1, 2, 4]),
                    "truth": np.array([0, 1, 0, 1, 2, 3, -1])}
        self.oracle = perfect_mask(self.actor, self.ref)

    def test_majority_tie_and_exact_same_point_intersection(self):
        # Cluster 7 splits evenly between levels. The Oracle labels it L1, while
        # the actor's L2 picks equally many different vertices from the cluster.
        np.testing.assert_array_equal(self.oracle.levels, [1, 1, 1, 1, 4, 0, 4])
        np.testing.assert_array_equal(self.oracle.indices[self.oracle.mask], [42, 200, 10])
        actor_levels = [2, 2, 2, 2, 4, 0, 4]
        counts = conditioned(actor_levels, self.ref, self.oracle)
        self.assertEqual(counts["qualified"], 6)
        self.assertEqual(counts["oracle_correct"], 3)
        self.assertEqual(counts["correct_in_oracle"], 1)
        self.assertEqual(counts["outside_oracle_correct"], 2)
        self.assertEqual(counts["oracle_conditioned_accuracy"], 1 / 3)
        self.assertEqual(counts["ceiling"], 1 / 2)
        self.assertEqual(counts["recoverable_but_incorrectly_numbered"], 2)
        self.assertTrue(counts["representation_limited_below_80"])

    def test_export_seals_original_indices_without_mutating_actor(self):
        keys = set(self.actor)
        for array in (self.oracle.indices, self.oracle.membership, self.oracle.target, self.oracle.levels, self.oracle.mask):
            self.assertFalse(array.flags.writeable)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "evaluator" / "oracle.npz"
            receipt = export_mask(path, self.oracle)
            self.assertEqual(receipt["sha256"], sha256(path.read_bytes()).hexdigest())
            self.assertEqual(receipt["qualified"], 6)
            self.assertEqual(receipt["oracle_correct"], 3)
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["vertex_index"], self.actor["vertex_index"])
                np.testing.assert_array_equal(saved["oracle_correct_vertex_index"], [42, 200, 10])
        self.assertEqual(set(self.actor), keys)
        np.testing.assert_array_equal(self.actor["membership"], [7, 7, 7, 7, 12, -1, 12])

    def test_whole_case_oracle_never_combines_distinct_candidate_maps(self):
        candidates = [
            {"id": "first", "source": "one", "labels": {"7": 2}},
            {"id": "second", "source": "two", "labels": {12: 4}},
            {"id": "repeat", "source": "three", "labels": {7: 2, 12: None}},
            {"id": "tie", "source": "four", "labels": {7: 1}},
        ]
        oracle = whole_case_oracle(self.actor, candidates, self.ref, self.oracle)
        self.assertEqual(oracle["best"]["id"], "first")
        self.assertEqual(oracle["best"]["target_correct"], 2)
        self.assertEqual(oracle["unique_candidates"], 3)
        self.assertEqual(oracle["candidates"][2]["equivalent_candidate_index"], 0)
        np.testing.assert_array_equal(oracle["absolute"], [2, 2, 2, 2, 0, 0, 0])

    def test_bad_vertex_order_is_rejected(self):
        reversed_actor = {**self.actor, "vertex_index": self.actor["vertex_index"][::-1]}
        with self.assertRaisesRegex(ValueError, "indices differ"):
            whole_case_oracle(reversed_actor, [], self.ref, self.oracle)
        other_membership = {**self.actor, "membership": self.actor["membership"][::-1]}
        with self.assertRaisesRegex(ValueError, "membership differs"):
            whole_case_oracle(other_membership, [], self.ref, self.oracle)
        repeat = {**self.actor, "vertex_index": np.ones(7, dtype=int)}
        with self.assertRaisesRegex(ValueError, "unique integers"):
            perfect_mask(repeat, self.ref)

    def test_archived_target_and_structure_domains_stay_consistent(self):
        actor, result, ref, baseline = scene()
        oracle = perfect_mask(actor, ref)
        row = score(actor, result, ref, baseline, None, oracle)
        self.assertEqual(row["domains"]["target_semantic"]["qualified"], 34)
        self.assertEqual(row["oracle_conditioned"]["oracle_correct"], 32)
        self.assertEqual(row["oracle_conditioned"]["correct_in_oracle"], 16)
        self.assertEqual(row["oracle_conditioned"]["recoverable_strict_structures"], 2)
        self.assertEqual(row["oracle_conditioned"]["recovered_strict_correctly_numbered"], 1)
        no_labels = {**result, "clusters": [{**item, "level": None} for item in result["clusters"]]}
        empty = score(actor, no_labels, ref, baseline, None, oracle)
        cohort = summary({"a": row, "b": empty})
        self.assertEqual(cohort["reliability"]["complete_abstention"], 1)
        self.assertEqual(cohort["oracle_conditioned"]["qualified"], 68)
        self.assertEqual(cohort["oracle_conditioned"]["correct_in_oracle"], 16)
        paired = paired_targets({"a": row}, {"a": empty}, draws=30)
        self.assertEqual(paired["oracle_conditioned"]["micro_95_interval"], [.5, .5])
        delta = preservation(actor, result, no_labels, ref, baseline, before_score=row, after_score=empty)
        self.assertTrue(delta["complete_abstention"])
        self.assertEqual(delta["previously_correct_damaged"], 16)
        self.assertEqual(delta["numbered_50_delta"], -1)
