"""Check separation of constrained fragmentation, discovery and assignment errors."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v9_evaluate import score_prediction
from workflows.multi_anatomy.stage1_landmark_v91_audit import (
    bilateral_coverage, bilateral_endpoints, center_diagnostics, center_targets,
    fragmentation_details, held_reference_queries, isolated_linkage,
)


def reference(part, indices, name):
    return {"part": part, "vertices": np.array(indices), "identity": name, "eligible": True, "side": -1}


class CenterAuditTests(unittest.TestCase):
    def test_spread_bounds_coverage_independently_of_unknown_vertices(self):
        xyz = np.zeros((8, 3))
        xyz[3:6, 0] = 4.0
        xyz[-2:, 0] = 40.
        embedding = xyz[:, :1]
        semantic = np.ones(8, dtype=int)
        probability = np.eye(4)[semantic]
        membership = np.array([1, 1, 1, 7, 7, 7, 7, -1])
        truth = np.array([0] * 6 + [-1, -1])
        refs = [reference(1, range(6), "A")]
        score = score_prediction(membership, semantic, truth, refs)
        result = fragmentation_details(xyz, embedding, membership, semantic, probability, refs, score, 1.5)[0]
        self.assertTrue(result["fragment_union_exceeds_cut"])
        self.assertFalse(result["cap_precludes_50_even_if_semantics_sufficient"])
        self.assertTrue(result["cap_precludes_75_even_if_semantics_sufficient"])
        self.assertEqual(result["fragment_union_embedding_diameter"], 4.)
        self.assertEqual(result["actor_fragment_union_embedding_diameter"], 40.)

    def test_centers_match_one_to_one_and_distinguish_missing_from_assignment(self):
        xyz = np.repeat([[0., 0., 0.], [20., 0., 0.], [40., 0., 0.]], 6, axis=0)
        refs = [reference(1, range(i * 6, i * 6 + 6), str(i)) for i in range(3)]
        semantic = np.ones(18, dtype=int)
        semantic[17] = 2
        membership = np.array([7, 7, 7, -1, 7, 8, 7, 7, 7, 7, 7, 7] + [-1] * 6)
        centers = np.array([[0, 0, 0], [.1, 0, 0], [50, 15, 0], [40, 0, 0]], float)
        membership[4] = 9
        result = center_diagnostics(xyz, semantic, membership, centers, np.ones(4, int),
                                    np.array([7, 8, 9, -1]), refs)["SAP"]
        self.assertEqual(result["reference_matched_centers"], 1)
        self.assertEqual(result["missing_centers"], 2)
        self.assertEqual(result["duplicate_centers"], 1)
        self.assertEqual(result["undetermined_centers"], 1)
        self.assertEqual(result["rejected_centers"], 1)
        self.assertEqual(result["conditional_correct"], 1)
        self.assertEqual(result["conditional_unassigned"], 1)
        self.assertEqual(result["conditional_wrong_cluster"], 1)
        self.assertEqual(result["semantic_rejected"], 1)
        self.assertEqual(result["missing_center"], 5)

    def test_stability_rejects_single_lane_even_if_center_is_flat(self):
        xyz = np.repeat([[0., 0., 0.], [20., 0., 0.]], 14, axis=0)
        refs = [reference(1, range(14), "A"), reference(1, range(14, 28), "B")]
        lanes = np.ones(28, int)
        lanes[7:14] = 2
        a, b = center_targets(xyz, refs, lanes)
        self.assertTrue(a["eligible_for_offsets"])
        self.assertEqual(a["max_perturbation_p90_mm"], 0.)
        self.assertFalse(b["eligible_for_offsets"])
        self.assertIsNone(b["lane_drop_p90_mm"])

    def test_held_queries_do_not_affect_reference_centers(self):
        points = np.array([0, 40, 0, 40, 0, 40, 10, 10, 10, 10, 10, 10], float)
        refs = [reference(1, range(6), "A"), reference(1, range(6, 12), "B")]
        semantic = np.ones(12, dtype=int)
        result = held_reference_queries(points[:, None], semantic, np.eye(4)[semantic], refs)
        self.assertEqual(result["SAP"]["oracle_correct"], 3)
        self.assertEqual(result["SAP"]["points"], 6)
        self.assertEqual(result["SAP"]["oracle_wrong_with_correct_semantic"], 3)

    def test_isolated_linkage_respects_measured_minimum_and_semantic_mask(self):
        embedding = np.array([0., 0., 0., 0., 0., 10., 10., 10.])[:, None]
        semantics = np.ones(8, dtype=int)
        semantics[-1] = 2
        r = reference(1, range(8), "A")
        isolated = isolated_linkage(embedding, semantics, np.eye(4)[semantics], [r], 1.5)[0]
        np.testing.assert_array_equal(isolated["component_sizes"], [5, 2])
        self.assertEqual(isolated["semantic_supported"], 7)
        self.assertEqual(isolated["coverage"], 0.)

    def test_bilateral_only_pairs_opposite_sides_at_the_same_level(self):
        xyz = np.zeros((18, 3))
        xyz[:6, 0] = np.linspace(0, 3, 6)
        xyz[6:12, 0] = np.linspace(6, 9, 6)
        refs = [
            {**reference(1, range(6), "L3_SAP_L"), "side": 0},
            {**reference(1, range(6, 12), "L3_SAP_R"), "side": 1},
            {**reference(1, range(12, 18), "L4_SAP_R"), "side": 1},
        ]
        pairs = bilateral_endpoints(xyz, refs)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["vertices"], [5, 6])
        self.assertEqual(pairs[0]["distance_mm"], 3.)
        membership = np.r_[np.zeros(6, int), np.ones(6, int), np.full(6, -1, int)]
        self.assertEqual(bilateral_coverage(membership, pairs)["SAP"]["separated"], 1)
        membership[6] = -1
        self.assertEqual(bilateral_coverage(membership, pairs)["SAP"]["undetermined"], 1)


if __name__ == "__main__":
    unittest.main()
