import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v132_audit import (TRACKS, coverage_summary,
                                                               planned_mask, reason, track_codes, valid_mask)


class ObservabilityAudit(unittest.TestCase):
    def test_nominal_footprint_respects_probe_orientation_and_lateral_support(self):
        voxels = np.array([[5, 0, 15]])
        self.assertEqual(planned_mask(voxels, [[5, 1, np.pi/2], [1, 15, np.pi/2],
                                              [1, 15, 0]]).tolist(), [True, False, True])

    def test_pose_projection_distinguishes_in_plane_and_out_of_plane_sources(self):
        origins = np.array([[0., 0., 0.], [0., 5., 0.]])
        basis = np.repeat(np.eye(3)[None, :, :], len(origins), axis=0)
        hit = valid_mask(np.array([[5, 0, 15]]), np.zeros(3), np.eye(3), origins, basis)
        self.assertEqual(hit.tolist(), [True, False])

    def test_reference_side_remains_unknown_in_midline_deadband(self):
        native = np.array([5, 6, 4, 6])
        owner = np.array([27, 28, 28, 27])
        xyz = np.array([[-4, 0, 0], [4, 0, 0], [0, 0, 0], [0, 0, 0]])
        self.assertEqual(track_codes(native, owner, xyz, np.eye(4), {27: 0, 28: 0}).tolist(),
                         [20, 18, 19, -1])

    def test_zero_qualified_echo_and_unknown_source_stages_are_distinct(self):
        values = {
            "native_voxels": 1000, "planned_admissible_footprint_frames": 20,
            "valid_beam_intersection_frames": 15, "first_visible_rays": 34,
            "qualified_echo_rays": 0, "model_a_measured_vertices": 0, "qualified_reference_vertices": 0,
        }
        self.assertEqual(reason(values, {"eligible": False}), "no_qualified_source_part_echo")
        values["model_a_measured_vertices"] = 17
        self.assertEqual(reason(values, {"eligible": False}), "no_qualified_reference_support")
        values["qualified_reference_vertices"] = 2
        self.assertEqual(reason(values, {"eligible": False}), "sparse_qualified_reference")
        self.assertEqual(reason(values, {"eligible": True, "matched": False, "correct_semantic_vertices": 0}),
                         "missing_semantic_recognition")

    def test_histogram_counts_unknown_stages_separately_from_verified_availability(self):
        cases = {"id": {"levels": {str(i): {"tracks": {
            t: {"stages": {"qualified_reference_vertices": int(t == "TP-A")},
                "clusters": {"J0": {"matched": True if t == "TP-A" else None,
                                     "fragment_count": 0, "duplicate_pure_clusters": 0}},
                "primary_reason": "available" if t == "TP-A" else "unknown"}
            for t in TRACKS}} for i in range(1, 6)}}}
        summary = coverage_summary(cases)
        self.assertEqual(summary["expected_track_slots"], 25)
        self.assertEqual(summary["histograms"]["strict_J0"]["available_track_histogram"]["1"], 5)
        self.assertEqual(summary["histograms"]["strict_J0"]["unknown_tracks"], 20)
        self.assertEqual(summary["family_failure_overlap"]["SAP-SP"]["neither_family_has_qualified_vertices"], 5)


if __name__ == "__main__":
    unittest.main()
