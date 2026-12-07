import unittest
from unittest.mock import patch

import numpy as np
import torch

from workflows.multi_anatomy.stage1_landmark_v91_votes import (
    CenterOffsetHead, balanced_loss, load_training_case, predict_votes, supervision,
)


class CenterVoteTests(unittest.TestCase):
    def test_offset_training_reference_access_excludes_held_cases(self):
        with self.assertRaisesRegex(ValueError, "outside fitting and calibration"):
            load_training_case("/unused", "/unused", "s0629", {})

    def test_vote_targets_share_a_center_and_exclude_unstable_and_unknown(self):
        xyz = np.array([[1, 2, 3], [3, 4, 5], [10, 0, 1], [7, 8, 9]], dtype=np.float32)
        scene = {"xyz": xyz, "references": [
            {"part": 0, "vertices": [0, 1]}, {"part": 1, "vertices": [2]},
        ]}
        rows = [{"eligible_for_offsets": True, "center": [2, 3, 4]},
                {"eligible_for_offsets": False, "center": [7, 1, 1]}]
        parts = supervision(scene, rows, coordinate_scale_mm=2.0)
        self.assertEqual(len(parts[0]), 1)
        self.assertFalse(parts[1])
        self.assertFalse(parts[2])
        index, target = parts[0][0]
        np.testing.assert_array_equal(xyz[index] + target.numpy() * 2.0,
                                      [[2, 3, 4], [2, 3, 4]])
        estimate = torch.zeros(4, 3, requires_grad=True)
        loss = balanced_loss(estimate, parts, beta=.25)
        loss.backward()
        self.assertGreater(torch.count_nonzero(estimate.grad[:2]).item(), 0)
        torch.testing.assert_close(estimate.grad[2:], torch.zeros(2, 3))

    def test_loss_balances_parts_and_instances(self):
        estimate = torch.zeros(9, 3)
        parts = [
            [(torch.arange(0, 6), torch.ones(6, 3)),
             (torch.arange(6, 7), torch.zeros(1, 3))],
            [(torch.arange(7, 9), torch.full((2, 3), 2.0))],
            [],
        ]
        loss = balanced_loss(estimate, parts, beta=1.0)
        self.assertAlmostEqual(loss.item(), (.25 + 1.5) / 2)

    def test_zero_head_recovers_index_aligned_xyz_without_reference_inputs(self):
        model = CenterOffsetHead(coordinate_scale_mm=24.0)
        xyz = np.array([[12.2, 3.9, 8.3], [2.3, 4.8, 7.0]], dtype=np.float32)
        inp = torch.zeros(2, 3), torch.ones(2, 56), torch.zeros(2, 4)
        with patch("workflows.multi_anatomy.stage1_landmark_v91_votes.scene_inputs",
                   return_value=(inp, {"xyz_mm": xyz})):
            output = predict_votes(model, "/unused", "s0010")
        np.testing.assert_array_equal(output, xyz)
        self.assertEqual(output.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
