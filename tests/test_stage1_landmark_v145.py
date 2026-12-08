"""Check the raw-return correspondence used by the stability audit."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v145 import comparable_voxels, score_change


class StabilityAuditTests(unittest.TestCase):
    def test_comparable_voxels_ignore_local_index_order(self):
        actual = comparable_voxels(np.array([0,2,3]), np.array([1,0,1]), np.array([0,2,1,0]), 2)
        np.testing.assert_array_equal(actual, [1,0])

    def test_reject_two_archive_voxels_in_one_replay_vertex(self):
        with self.assertRaisesRegex(ValueError, "unique comparable"):
            comparable_voxels(np.array([0,1]), np.array([0,0]), np.array([0,1]), 1)

    def test_reject_one_archive_voxel_in_two_replay_vertices(self):
        with self.assertRaisesRegex(ValueError, "unique comparable"):
            comparable_voxels(np.array([0,1]), np.array([0,1]), np.array([0,0]), 2)

    def test_count_raw_returns_and_unique_voxels_separately(self):
        a = {"raw_index":np.array([0,1,2]),"raw_to_fused":np.array([0,0,1]),"level":np.array([5,1])}
        b = {"raw_index":np.array([0,1,2,3]),"raw_to_fused":np.array([1,1,0,2]),"level":np.array([0,4,3])}
        result = score_change(a,b,np.array([5,1,3]),np.ones(3,dtype=bool),np.array([0,0,1,2]))
        self.assertEqual(result["raw"]["before"]["correct"],3)
        self.assertEqual(result["unique"]["before"]["correct"],2)
        self.assertEqual(result["raw"]["after"]["qualified"],3)
        self.assertEqual(result["unique"]["after"]["qualified"],2)
        self.assertEqual(result["raw"]["damaged_assigned_changes"],{-1:2})
        self.assertEqual(result["unique"]["damaged_assigned_changes"],{-1:1})


if __name__ == "__main__":
    unittest.main()
