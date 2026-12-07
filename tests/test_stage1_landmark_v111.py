"""Regressions for fresh-cohort isolation and anatomical merge accounting."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v111_run import merge_types, score_cases, verify_fresh_routing
from workflows.multi_anatomy.stage1_landmark_v111_source import choose


class V111Regression(unittest.TestCase):
    def test_source_strata_and_order_are_fixed(self):
        rows = [{"case_id": f"s{i:04d}", "posterior_skin_depth_proxy_mm": i,
                 "ct_sha256": f"raw-{i}", "l5_fingerprint": f"l5-{i}",
                 "normalized_ct_fingerprint": f"normalized-{i}", "reasons": []} for i in range(20)]
        known = [row["case_id"] for row in rows[::5]]
        prior = {"fitting": known, "calibration": [], "held": [],
                 "replacement_candidates": {"held": [row["case_id"] for row in rows if row["case_id"] not in known]}}
        policy = {"fresh_count": 12, "fresh_per_source_stratum": 3, "sampling_key": "test"}
        chosen, strata = choose({"cases": rows}, prior, set(known), policy)
        self.assertEqual(len(set(chosen)), 12)
        self.assertFalse(set(chosen) & set(known))
        self.assertEqual([len(x["replacements"]) for x in strata], [1, 1, 1, 1])
        self.assertEqual((chosen, strata), choose({"cases": list(reversed(rows))}, prior, set(known), policy))
        with self.assertRaises(ValueError):
            choose({"cases": rows}, prior, set(known) | {chosen[0]}, policy)

    def test_no_reference_read_for_baseline_fallback(self):
        with self.assertRaises(PermissionError):
            score_cases(None, None, {}, "fresh", None, selection={"fresh_scoring_authorized": False})

    def test_fresh_r2_near_tie_cannot_change_archived_routing(self):
        archived = np.array([[0.4, 0.40001, 0.1, 0.09999]])
        replay = archived[:, [1, 0, 2, 3]]
        scene = {"case": "test", "probability": archived, "semantic": np.array([1])}
        with redirect_stdout(StringIO()):
            verify_fresh_routing(scene, replay, 0.6)
        with self.assertRaises(ValueError):
            verify_fresh_routing(scene, replay, 0.4)

    def test_cross_semantic_merge_differs_from_same_part_merge(self):
        refs = [{"identity": "S1", "part": 2}, {"identity": "S2", "part": 2}, {"identity": "A1", "part": 1}]
        rows = [{"merged": True, "part": 2, "qualified": 8, "purity": 5 / 8, "cluster": i,
                "instance_id": i, "identities": {"S1": 5, other: 3}} for i, other in enumerate(("A1", "S2"))]
        answer = merge_types({"clusters": rows}, refs, {"minimum_substantial_vertices": 3,
                                                         "substantial_reference_share": .15})
        self.assertEqual([(x["cross_semantic"], x["same_predicted_part_merge"]) for x in answer],
                         [(True, False), (False, True)])


if __name__ == "__main__":
    unittest.main()
