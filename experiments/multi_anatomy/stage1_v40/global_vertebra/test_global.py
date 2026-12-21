"""Regression checks for held point assignment and paired supervision."""
import unittest
import numpy as np
from .evaluate import geometry_metrics, group_positions, legacy_anchor_to_world, measured_numbering
from .revision import hard_negatives
from .train import augmentation


class GlobalChecks(unittest.TestCase):
    def test_center_only_and_boundary_assign_once(self):
        xyz = np.array([[0., 0., 0.], [10., 0., 0.], [22., 0., 0.]])
        parts = np.array([0, 1, 2])
        centers = np.array([0., 22.])
        np.testing.assert_array_equal(group_positions(xyz, parts, centers, [], 15.), [0, 0, 1])
        np.testing.assert_array_equal(group_positions(xyz, parts, centers, [8.], 15.), [0, 1, 1])

    def test_empty_ownership_and_sacrum_numbering(self):
        centers = np.array([-98., -70., -41., -12., 17., 44.])
        prior = {"spacing": 28., "gap": 28.}
        np.testing.assert_array_equal(measured_numbering(centers, 45., 6., prior), [1, 2, 3, 4, 5, 0])
        self.assertFalse(measured_numbering(centers, np.nan, 6., prior).any())
        self.assertEqual(legacy_anchor_to_world(np.array([-45.,0.,0.]), True), 45.)
        self.assertEqual(geometry_metrics(np.array([-1, -1]), np.array([1, 2]))["iou_50"], 0)

    def test_augmentation_preserves_heatmap_registration(self):
        x = np.zeros((1, 2, 11, 256, 16), np.float32)
        x[:, :, 8, 100, :] = 1
        values = np.zeros((1, 3, 256), np.float32)
        values[:, :, 100] = 1
        marks = np.ones_like(values, bool)
        shifted, labels, m = augmentation(x, values, marks, seed=7)
        pos = np.flatnonzero(shifted[0, 0, 8, :, 0])
        np.testing.assert_array_equal(pos, np.flatnonzero(labels[0, 0]))
        np.testing.assert_array_equal(pos, np.flatnonzero(shifted[0, 1, 8, :, 0]))
        self.assertTrue(m[0, 0, pos[0]])
        self.assertFalse(m[0, 0, 0])

    def test_sacral_negatives_exclude_nearby_lumbar_conflict(self):
        positions = np.arange(60.) * 1.5
        xyz = np.column_stack((np.r_[np.repeat(60., 6), np.repeat(75., 6), 61.5], np.zeros((13,2))))
        labels = {"reference_xyz": xyz, "part": np.r_[np.full(12,3), 2],
                  "fixed_index": np.arange(13), "centers_mm": np.array([15., 30., 42., np.nan, np.nan])}
        result = hard_negatives(positions, 1.5, np.ones(len(positions), bool), labels)
        self.assertFalse(result[40])
        self.assertTrue(result[50])


if __name__ == "__main__":
    unittest.main()
