import unittest

import numpy as np

from two_stage_navigation.ultrasound_plane_geometry import native_local_coordinates
from workflows.mbb_target_guided.capture import staged_translation_targets


class AcquisitionRecoveryTests(unittest.TestCase):
    def test_translation_stages_preserve_yaw_and_limit_each_move(self):
        current = np.array([174.0, 55.0, 1.57])
        target = np.array([200.0, 47.0, 1.30])
        stages = staged_translation_targets(current, target, 8.0)
        self.assertGreater(len(stages), 1)
        np.testing.assert_allclose(stages[-1], [target[0], target[1], current[2]])
        steps = np.diff(np.vstack([current, *stages]), axis=0)
        self.assertLessEqual(np.linalg.norm(steps[:, :2], axis=1).max() * 1.5, 8.0)
        np.testing.assert_array_equal(steps[:, 2], np.zeros(len(stages)))

    def test_invalid_translation_distance_fails_closed(self):
        with self.assertRaises(ValueError):
            staged_translation_targets(np.zeros(3), np.ones(3), 0)

    def test_native_depth_increases_rows_at_the_same_pitch(self):
        normal = native_local_coordinates(width=150, depth=200, resolution_m=.0005)
        deep = native_local_coordinates(width=150, depth=280, resolution_m=.0005)
        np.testing.assert_array_equal(normal, deep[:200])
        self.assertAlmostEqual(deep[-1, 75, 2] - normal[-1, 75, 2], .04)


if __name__ == "__main__":
    unittest.main()
