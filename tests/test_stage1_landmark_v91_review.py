import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v91_review import center_rows, duplicate_clusters, representative_votes


class CenterReviewTest(unittest.TestCase):
    def test_center_numbers_follow_graphed_cluster_memberships(self):
        arrays = {
            "centers_xyz_mm": np.array([[2., 1., 1.], [4., 2., 1.]]),
            "center_part": np.array([1, 0]),
            "center_accepted": np.array([True, False]),
            "center_instance_id": np.array([41, -1]),
        }
        rows = center_rows(arrays, [{"instance_id": 41, "id": 0, "part": 1}], np.ones(3))
        self.assertEqual([r["cluster"] for r in rows], [0, -1])
        self.assertEqual(rows[0]["view_mm"], [1, 0, 0])
        arrays["center_instance_id"][1] = 22
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            center_rows(arrays, [{"instance_id": 41, "id": 0, "part": 1}], np.ones(3))

    def test_votes_use_original_row_indices_and_hide_sacral_vectors(self):
        votes = np.arange(12, dtype=float).reshape(4, 3)
        rows = representative_votes(votes, np.array([3, 1, 2, 0]), np.zeros(3))
        self.assertEqual([r[0] for r in rows], [3, 1, 2])
        self.assertEqual(rows[0][1:], votes[3].tolist())

    def test_duplicate_overlay_prefers_matched_pure_cluster(self):
        scores = {
            "references": [{"identity": "r", "matched_cluster": 2, "eligible": True}],
            "clusters": [
                {"cluster": i, "part": 1, "dominant": "r", "unresolved": i == 3,
                 "coverage": cov, "purity": 1., "qualified": n}
                for i, cov, n in [(2, .6, 6), (1, .7, 7), (3, .2, 2)]
            ],
        }
        self.assertEqual(duplicate_clusters(scores), [1])


if __name__ == "__main__":
    unittest.main()
