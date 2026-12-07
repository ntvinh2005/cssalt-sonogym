import unittest

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v91_decoder import decode
from workflows.multi_anatomy.stage1_landmark_v91_run import PROTOCOL


class CenterDecoderTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_json(PROTOCOL)
        self.patch = np.array([(u, v, w) for u in (0.1, 2.2, 4.3) for v in (0.1, 2.2, 4.3)
                               for w in (0.1, 2.2)], dtype=np.float32)

    def test_separates_two_modes_and_keeps_weak_hypothesis(self):
        xyz = np.vstack((self.patch, self.patch + [25, 0, 0], [160, 4, 4]))
        p = np.eye(4)[np.ones(len(xyz), dtype=int)]
        result = decode(xyz, p, self.cfg, 1.0)
        body = result["membership"]
        self.assertEqual(len(np.unique(body[:-1])), 2)
        self.assertEqual(body[-1], -1)
        np.testing.assert_array_equal(np.unique(body[body >= 0]),
                                      result["center_instance_id"][result["center_accepted"]])
        self.assertIn("weak basin", result["center_status"])

    def test_disconnected_samples_can_share_elongated_instance(self):
        xyz = np.array([(u, v, w) for u in (-1, 0, 1) for v in (-1, 1)
                        for w in (-14, -12, -10, -4, -2, 0, 2, 4, 10, 12, 14)], dtype=np.float32)
        p = np.eye(4)[np.full(len(xyz), 2)]
        result = decode(xyz, p, self.cfg, 1.0)
        self.assertEqual(result["center_accepted"].sum(), 1)
        self.assertTrue((result["membership"] >= 0).all())

    def test_parts_are_separate_and_low_confidence_remains_unassigned(self):
        xyz = np.concatenate((self.patch, self.patch, [[1, 1, 1]]))
        p = np.vstack((np.tile([1, 0, 0, 0], (len(self.patch), 1)),
                       np.tile([0, 0, 1, 0], (len(self.patch), 1)), [[.4, .3, .3, 0]]))
        result = decode(xyz, p, self.cfg, 1.0)
        self.assertEqual(result["membership"][-1], -1)
        self.assertEqual(np.unique(result["membership"][:-1]).size, 2)
        np.testing.assert_array_equal(result["center_part"][result["center_accepted"]], [0, 2])

    def test_default_and_zero_offset_use_identical_decoder(self):
        p = np.eye(4)[np.ones(len(self.patch), dtype=int)]
        actual = decode(self.patch, p, self.cfg, 1.0)
        control = decode(self.patch, p, self.cfg, 1.0, votes=self.patch.copy())
        for k in actual:
            np.testing.assert_array_equal(actual[k], control[k])


if __name__ == "__main__":
    unittest.main()
