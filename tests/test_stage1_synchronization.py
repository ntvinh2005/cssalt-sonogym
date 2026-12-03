"""Test Phase 1 frame identity, calibrated projection, and scan registration."""

import unittest

import numpy as np

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.multi_anatomy.stage1_synchronization import SnapshotSequence, longitudinal_registration


def frame(sequence, position_m=(.25, 0, .5), rotation=None):
    image = np.zeros((200, 150), dtype=np.float32)
    image[4, 4] = sequence
    row = dict(session_id="scan", producer_sequence=sequence, simulation_step=sequence * 8,
               simulation_time_s=sequence / 15, acquisition_sequence=sequence,
               actor_base_to_ee_position_m=position_m,
               actor_base_to_ee_rotation_columns=np.diag([1., -1., -1.]) if rotation is None else rotation,
               frame_sha256=ultrasound_sha256(image), image_valid=True, contact_ok=True, workspace_ok=True,
               action_accepted=True, action_completed=True, action_clamped=False)
    return row, image


class SnapshotTests(unittest.TestCase):
    def test_stationary_probe_and_coordinate_units(self):
        guard = SnapshotSequence("scan")
        a = guard.accept(*frame(1))
        b = guard.accept(*frame(2))
        self.assertEqual(a.position_mm, (250., 0., 500.))
        self.assertEqual(a.contact_mm, (250., 0., 370.))
        self.assertEqual(a.image_origin_mm, (250., 0., 367.))
        self.assertEqual(a.contact_mm, b.contact_mm)
        np.testing.assert_allclose(a.interface_points_mm([77], [6]), [[251, 0, 364]])

    def test_translation_rotation_and_combination(self):
        guard = SnapshotSequence("scan")
        a = guard.accept(*frame(1))
        angle = np.pi / 6
        c, s = np.cos(angle), np.sin(angle)
        # Rotate around the robot y axis while preserving the downward-facing mount.
        rotation = np.array([[c, 0., -s], [0., -1., 0.], [-s, 0., -c]])
        b = guard.accept(*frame(3, rotation=rotation))
        np.testing.assert_allclose(b.contact_mm, [250 - 130*s, 0, 500 - 130*c])
        d = guard.accept(*frame(9, (.26, -.02, .51), rotation))
        np.testing.assert_allclose(np.asarray(d.contact_mm) - b.contact_mm, [10, -20, 10])
        np.testing.assert_allclose(np.asarray(d.image_origin_mm)-a.image_origin_mm,
                                   [10-133*s, -20, 10+133*(1-c)])

    def test_direction_reversal_uses_actual_displacement(self):
        guard = SnapshotSequence("scan")
        points = [(0., 0., .5), (-.02, 0., .5), (-.04, 0., .55), (-.02, 0., .51), (0., 0., .5)]
        data = [guard.accept(*frame(i+1, point)) for i, point in enumerate(points)]
        fit = longitudinal_registration(data, ["HOME_BASELINE", "OUTBOUND_CAUDAL", "OUTBOUND_CAUDAL",
                                               "RETURN_CRANIAL", "RETURN_CRANIAL"])
        self.assertTrue(fit["query_geometry_valid"])
        self.assertEqual(fit["longitudinal_sampling_span_mm"], 40)
        self.assertEqual(fit["increasing_cranial_axis"], [1., 0., 0.])

    def test_rejected_or_skipped_observations_do_not_advance_snapshot(self):
        guard = SnapshotSequence("scan")
        guard.accept(*frame(1))
        row, image = frame(2)
        row["action_accepted"] = False
        with self.assertRaisesRegex(ValueError, "invalid acquisition"):
            guard.accept(row, image)
        self.assertEqual(guard.last.identity[1], 1)
        self.assertEqual(guard.accept(*frame(4)).identity[1], 4)

    def test_stale_producer_simulation_and_acquisition_indices(self):
        for key in ("producer_sequence", "simulation_step", "acquisition_sequence", "simulation_time_s"):
            with self.subTest(key=key):
                guard = SnapshotSequence("scan")
                a, image = frame(1)
                guard.accept(a, image)
                b, image = frame(2)
                b[key] = a[key]
                with self.assertRaisesRegex(ValueError, "stale"):
                    guard.accept(b, image)

    def test_duplicate_image_and_image_hash_mismatch(self):
        guard = SnapshotSequence("scan")
        row, image = frame(1)
        guard.accept(row, image)
        new, other = frame(2)
        with self.assertRaisesRegex(ValueError, "image does not match"):
            guard.accept(new, image)
        new["frame_sha256"] = row["frame_sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate image"):
            guard.accept(new, image)
        guard.accept(*frame(3))

    def test_invalid_coordinate_frame_and_units(self):
        guard = SnapshotSequence("scan")
        with self.assertRaisesRegex(ValueError, "invalid robot-base pose"):
            guard.accept(*frame(1, rotation=2*np.eye(3)))
        with self.assertRaisesRegex(ValueError, "downward-facing"):
            guard.accept(*frame(2, rotation=np.eye(3)))
        with self.assertRaisesRegex(ValueError, "invalid robot-base pose"):
            guard.accept(*frame(3, position_m=[0, 0, np.nan]))


if __name__ == "__main__":
    unittest.main()
