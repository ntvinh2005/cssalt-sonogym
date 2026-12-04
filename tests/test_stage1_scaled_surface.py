import unittest

import numpy as np

from workflows.multi_anatomy.stage1_multilane_motion import contact_detour, segment_supported


class ContactDetourTests(unittest.TestCase):
    def test_bounded_contact_route_around_static_rejection(self):
        start, stop = np.array([2.1, 1, 1.5]), np.array([2, 5, 1.5])
        mask = ["1111111", "1111111", "1110111", "1111111", "1111111"]
        anchor = np.array([0, 0])
        self.assertFalse(segment_supported(start, stop, anchor, mask))
        self.assertIsNone(contact_detour(start, stop, anchor, mask, 0))
        route = contact_detour(start, stop, anchor, mask, 4)
        np.testing.assert_allclose(route[-1], stop)
        for a, b in zip([start, *route], route):
            self.assertTrue(segment_supported(a, b, anchor, mask))
            self.assertLessEqual(np.linalg.norm(a[:2] - b[:2]), 4)

    def test_unsupported_start_and_closed_barrier(self):
        origin = np.array([0, 0])
        stop = np.array([2, 5, 1.5])
        mask = ["1110111"]*5
        self.assertIsNone(contact_detour(np.array([2, 3, 1.5]), stop, origin, mask, 4))
        self.assertIsNone(contact_detour(np.array([2, 1, 1.5]), stop, origin, mask, 8))


class SessionSplitTests(unittest.TestCase):
    def test_repeat_and_duplicate_are_buffered_across_same_anatomy_sessions(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from workflows.multi_anatomy.stage1_learned_labels import grouped_roles

        with TemporaryDirectory() as root:
            base = Path(root)
            for session in ["original", "repeat"]:
                public = base / "acquisitions" / f"{session}_raster" / "public"
                public.mkdir(parents=True)
                rows = [{}]
                for lane in range(6):
                    for y in range(11):
                        identifier = lane*11+y
                        rows.append({"lane_id": lane, "raster_waypoint_id": identifier,
                                     "calibrated_image_origin_robot_base_mm": [6*lane,y,0],
                                     "frame_sha256": f"{session}-{identifier}" if identifier else "duplicate"})
                (public / "frames.jsonl").write_text("\n".join(map(json.dumps, rows)))
            split = grouped_roles(base, {"original":"s1082", "repeat":"s1082"}, 6)
        self.assertEqual(split["original"][0][0], "buffer")
        self.assertEqual(split["repeat"][0][0], "buffer")
        self.assertEqual(split["repeat"][1]["cross_session_repeat_frames_buffered"], 65)
        self.assertTrue(np.all(split["repeat"][0] == "buffer"))
        self.assertEqual(split["original"][0][22], "fit")
