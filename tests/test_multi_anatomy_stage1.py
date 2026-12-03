"""Focused replay, offline supervision and handoff checks for Phase 1."""

from types import SimpleNamespace
import unittest

import numpy as np

from two_stage_navigation.stage1_features import PatchSpec
from workflows.multi_anatomy.stage1_handoff import make_handoff, query_robot_base
from workflows.multi_anatomy.stage1_labels import candidate_label
from workflows.multi_anatomy.stage1_study import fit_data, verify_split


class LabelTests(unittest.TestCase):
    def test_visible_and_occluded_labels_are_distinguished(self):
        raw = np.zeros((200, 150), dtype=np.uint8)
        raw[115:128, 55:95] = 28
        depth = np.full((150,), 115, dtype=int)
        hits = np.full((150,), 28, dtype=int)
        patch = PatchSpec(width_pixels=48, depth_pixels=80, interface_offset_pixels=34, feature_size_pixels=16)
        opts = {"minimum_patch_anatomy_fraction": .01, "first_bone_neighboring_columns": 2,
                "first_bone_echo_distance_px": 3, "minimum_consistent_columns": 3}
        candidate = SimpleNamespace(column=75, interface_row=115)
        self.assertEqual(candidate_label(raw, depth, hits, candidate, patch, opts, ["L4"]), (1, 3))
        depth -= 25
        self.assertEqual(candidate_label(raw, depth, hits, candidate, patch, opts, ["L4"]), (-1, -1))


class PartitionTests(unittest.TestCase):
    def test_repeated_image_does_not_change_equal_patient_class_weighting(self):
        def sweep(case, session, hashes):
            return {"case": case, "session": session, "partition": "development",
                    "rows": [{"frame_sha256": h} for h in hashes],
                    "candidates": [SimpleNamespace(frame_sequence=i, feature=np.ones(2)) for i in range(len(hashes))]}
        runs = [sweep("a", "first", ["aa", "ab", "ac"]), sweep("a", "again", ["aa"]), sweep("b", "second", ["ba", "bb"])]
        truth = {"first": {"labels": [0, 0, 1]}, "again": {"labels": [0]}, "second": {"labels": [0, 1]}}
        _, target, weights, inventory, _ = fit_data(runs, truth, "labels")
        self.assertEqual(len(target), 5)
        self.assertEqual(inventory, {"a": {"0": 2, "1": 1}, "b": {"0": 1, "1": 1}})
        self.assertAlmostEqual(float(weights[:3].sum()), float(weights[3:].sum()))
        self.assertAlmostEqual(float(weights[:2].sum()), weights[2])
        runs.append({**sweep("z", "held-out", ["aa"]), "partition": "validation"})
        with self.assertRaises(ValueError):
            verify_split(runs)


class HandoffTests(unittest.TestCase):
    def test_query_reports_inferred_relation_and_abstains_outside_support(self):
        rows = [{"relative_position_home_mm": [0., float(z)], "actor_base_to_ee_position_m": [z / 1000., 0, 0]}
                for z in (0, -10, -30, -60)]
        landmarks = [{"anatomy": name, "actor_coordinate_mm": z, "actor_uncertainty_interval_mm": [z-1, z+1],
                      "selected_event_score": .5, "supporting_frames": ["x"],
                      "threshold_qualified_supporting_frames": ["x"]} for name, z in (("S1", -55), ("L5", -35), ("L4", -15))]
        result = {
            "full": {"map_actor_status": "ABSTAIN", "predictions": []},
            "lower": {"map_actor_status": "SUCCESS", "map_actor_reason": None, "predictions": landmarks},
        }
        handoff = make_handoff("sample", "longitudinal", "P1-Frozen", result, rows, "assisted")
        self.assertEqual(handoff["map_completeness"], "LOWER_WITH_S1_ANCHOR")
        self.assertEqual(query_robot_base(handoff, [-35., 0., 0.])["plausible_level_side_of_boundary"], ["L5"])
        self.assertEqual(query_robot_base(handoff, [-25., 0., 0.])["plausible_level_side_of_boundary"], ["L5", "L4"])
        self.assertEqual(query_robot_base(handoff, [-55., 0., 0.])["status"], "ABSTAIN")


if __name__ == "__main__":
    unittest.main()
