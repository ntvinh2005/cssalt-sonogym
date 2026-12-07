import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v92_data import qualify_other
from workflows.multi_anatomy.stage1_landmark_v92_quality import patches


class OtherReferenceTests(unittest.TestCase):
    def test_other_is_provisional_only_after_qualification(self):
        common = np.array([-1, -1, -1, -1, -1, -1, 4, 0, 3, -1])
        native = np.array([1, 0, 2, 3, 7, 3, 7, 7, 7, 4])
        verified = np.array([True, True, False, True, True, True, True, True, True, True])
        conflict = np.array([False, False, False, True, False, False, False, False, False, False])
        boundary = np.array([False, False, False, False, True, False, False, False, False, False])
        frames = np.array([2, 2, 2, 2, 2, 1, 2, 2, 2, 2])
        expanded, subtype, tier = qualify_other(common, native, verified, conflict, boundary, frames)
        np.testing.assert_array_equal(expanded, [4, -1, -1, -1, -1, -1, 4, 0, 3, -1])
        np.testing.assert_array_equal(subtype, [1, 0, 0, 0, 0, 0, 3, 0, 0, 0])
        np.testing.assert_array_equal(tier, [2, 0, 0, 0, 0, 0, 1, 0, 0, 0])

    def test_empty_quality_stratum_is_preserved(self):
        self.assertEqual(patches({}), {})
