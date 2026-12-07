"""Check V9 matching, anonymous IDs, and reference-assisted diagnostics."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v9_evaluate import (
    challenge_pairs,
    groups_from_membership,
    reference_prototypes,
    run,
    score_challenges,
    score_prediction,
)
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt


class PartInstanceEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.r_[np.zeros(6, int), np.ones(6, int), -1, -2]
        self.semantic = np.ones(len(self.truth), np.int8)
        self.refs = [
            {"identity": "A", "part": 1, "side": 0, "eligible": True, "vertices": np.arange(6)},
            {"identity": "B", "part": 1, "side": 1, "eligible": True, "vertices": np.arange(6, 12)},
        ]

    def test_reference_matching_ignores_numerical_ids_and_unknown_context(self):
        membership = np.r_[np.full(6, 88), np.full(6, 41), 88, -1]
        score = score_prediction(membership, self.semantic, self.truth, self.refs)
        self.assertEqual(score["groups"]["SAP"]["matched_50"], 2)
        self.assertEqual(score["groups"]["SAP"]["unassigned_measured"], 1)
        self.assertEqual(score["references"][0]["matched_cluster"], 1)
        self.assertEqual(score["clusters"][1]["instance_id"], 88)
        self.assertEqual(score["clusters"][1]["unlabelled"], 1)
        self.assertEqual(score["clusters"][1]["purity"], 1.)

    def test_cluster_cannot_mix_semantic_classes(self):
        with self.assertRaises(ValueError):
            groups_from_membership(np.array([0, 0]), np.array([0, 1]))

    def test_fragments_cannot_increase_recall_or_hide_a_duplicate_prediction(self):
        truth = np.zeros(12, dtype=int)
        semantic = np.ones(12, dtype=np.int8)
        member = np.repeat([0, 1], 6)
        refs = [{**self.refs[0], "vertices": np.arange(12)}]
        sap = score_prediction(member, semantic, truth, refs)["groups"]["SAP"]
        self.assertEqual(sap["matched_50"], 1)
        self.assertEqual(sap["matched_75"], 0)
        self.assertEqual(sap["duplicate_pure_predictions"], 1)

    def test_final_evaluation_requires_prior_seal_before_opening_references(self):
        with TemporaryDirectory() as tmp:
            release = Path(tmp)
            receipt(release / "dataset.json", {"sessions": {}})
            with self.assertRaisesRegex(ValueError, "sealed selection"):
                run(release, release, "final", ("M1",))

    def test_prototype_assignment_is_a_separate_reference_dependent_diagnostic(self):
        embedding = np.repeat([[1.], [3.]], 7, axis=0)
        # Put each qualified structure on its own embedding center.
        embedding[6] = 3
        before = embedding.copy()
        membership, query = reference_prototypes(embedding, self.semantic, self.refs)
        np.testing.assert_array_equal(membership[:12], self.truth[:12])
        np.testing.assert_array_equal(before, embedding)
        self.assertEqual(query["SAP"], {"correct": 6, "query_points": 6})

    def test_disconnected_and_neighboring_observations_are_counted_by_identity(self):
        xyz = np.zeros((14, 3), float)
        xyz[:3, 0] = [0, 1, 2]
        xyz[3:6, 0] = [8, 9, 10]
        xyz[6:12, 0] = [11, 12, 13, 14, 15, 16]
        pairs = challenge_pairs(xyz, self.refs)
        membership = np.r_[np.zeros(6, int), np.ones(6, int), -1, -1]
        clean = score_challenges(membership, pairs)["SAP"]
        self.assertEqual(clean["disconnected"]["correct"], 1)
        self.assertEqual(clean["adjacent"]["correct"], 1)
        membership[3:6] = -1
        abstained = score_challenges(membership, pairs)["SAP"]
        self.assertEqual(abstained["disconnected"]["scored"], 0)
        self.assertEqual(abstained["adjacent"]["scored"], 0)


if __name__ == "__main__":
    unittest.main()
