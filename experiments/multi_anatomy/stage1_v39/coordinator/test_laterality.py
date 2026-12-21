"""Check lane separation and physical support on invented geometry."""

import unittest
import numpy as np
from .laterality import infer, midline


class LateralityTest(unittest.TestCase):
    def features(self, disagree=False):
        centers = np.array([[0, 0, 0], [20, 2, 0], [40, 4, 0], [10, -14, 0], [9, 16, 1]])
        part = np.array([2, 2, 2, 0, 0])
        mapping = np.repeat(np.arange(5), 24)
        xyz = centers[mapping].copy()
        lane = np.tile(np.repeat([0, 1], 12), 5)
        frame = np.tile(np.arange(24), 5)
        if disagree:
            xyz[lane == 1, 1] += 10
            xyz[(lane == 1) & (mapping >= 3), 1] -= 10
        return centers, part, mapping, dict(xyz_mm=xyz, frame=frame, lane=lane)

    def test_interpolation_requires_bracket(self):
        stations = np.array([[0, 0, 0], [20, 2, 0]])
        self.assertEqual(midline(stations, 10.0), (1.0, 0.1))
        self.assertIsNone(midline(stations, -0.1))
        self.assertIsNone(midline(stations, 20.1))

    def test_two_views_and_mutual_partner_can_correct_assigned_side(self):
        xyz, part, mapping, raw = self.features()
        old = np.array([2, 2, 2, 1, -1])
        result = infer(xyz, np.arange(len(xyz)), part, old, raw, mapping)
        np.testing.assert_array_equal(result["fill"], [2, 2, 2, 1, 1])
        np.testing.assert_array_equal(result["bilateral_replace"], [2, 2, 2, 0, 1])
        np.testing.assert_array_equal(result["qualified"], [False, False, False, True, True])

    def test_view_disagreement_retains_incumbent(self):
        xyz, part, mapping, raw = self.features(disagree=True)
        old = np.array([2, 2, 2, 1, -1])
        result = infer(xyz, np.arange(len(xyz)), part, old, raw, mapping)
        np.testing.assert_array_equal(result["bilateral_replace"], old)
        self.assertFalse(result["qualified"].any())


if __name__ == "__main__":
    unittest.main()
