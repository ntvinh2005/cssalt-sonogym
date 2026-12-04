import unittest
from unittest.mock import patch

import numpy as np
import torch

from workflows.multi_anatomy.stage1_learned_labels import IGNORE, lane_roles, supervision
from workflows.multi_anatomy.stage1_learned_surface import SurfaceUNet, decode, performance


class SurfaceTests(unittest.TestCase):
    def test_column_labels_preserve_echo_and_ct_depth_and_ignore_ambiguity(self):
        image = np.zeros((20, 6))
        hit = np.zeros_like(image, dtype=bool)
        inside = np.ones_like(hit)
        agrees = np.ones_like(hit)
        hit[10, [0, 1, 2, 4]] = True
        inside[0, 5] = False
        agrees[11, 4] = False
        qualified = np.array([[1, 1, 0, 0, 1, 0], [0, 1, 0, 0, 0, 0]], dtype=bool)
        with patch("workflows.multi_anatomy.stage1_learned_labels.cortical_peaks",
                   return_value=(np.array([11, 12]), None, qualified)):
            target, ref, reasons = supervision(image, hit, inside, agrees,
                                               np.array([1, 1, 0, 0, 1, 0], dtype=bool), {}, 3)
            with self.assertRaisesRegex(ValueError, "archived R2"):
                supervision(image, hit, inside, agrees, np.zeros(6, dtype=bool), {}, 3)
        assert target.tolist() == [11, IGNORE, IGNORE, 20, IGNORE, IGNORE]
        assert ref.tolist() == [10, 10, 10, -1, 10, -1]
        assert sum(reasons.values()) == 4


    def test_actual_pose_neighbor_removed_from_fit(self):
        rows = [{"lane_id": lane, "calibrated_image_origin_robot_base_mm": [6*lane, y, 0]}
                for lane in range(6) for y in range(11)]
        rows[22]["calibrated_image_origin_robot_base_mm"] = [0, 0, 0]
        roles, audit = lane_roles(rows, 6)
        assert audit["lanes"] == {"fit": [2, 3], "selection": [0], "calibration": [5], "buffer": [1, 2, 4]}
        assert roles[22] == "buffer"
        assert audit["removed_close_fit_frames"] == 1


    def test_output_distribution_and_ignore_loss_gradient(self):
        model = SurfaceUNet()
        logits = model(torch.zeros((1, 1, 20, 17)))
        assert logits.shape == (1, 21, 17)
        assert torch.allclose(logits.softmax(dim=1).sum(dim=1), torch.ones((1, 17)))
        logits.retain_grad()
        target = torch.tensor([[1, 20, *([IGNORE]*15)]])
        torch.nn.functional.cross_entropy(logits, target, ignore_index=IGNORE).backward()
        assert not logits.grad[:, :, 2:].any()
        assert logits.grad[:, :, :2].any()


    def test_decoder_does_not_count_none_as_a_neighbor_at_image_edge(self):
        probability = torch.tensor([[[.20], [.10], [.06], [.03], [.01], [.60]]])
        row, mass, none = decode(probability, 1)
        assert row.item() == 0
        self.assertAlmostEqual(mass.item(), .30, places=6)
        self.assertAlmostEqual(none.item(), .60, places=6)


    def test_detection_counts_wrong_depth_as_both_miss_and_incorrect_detection(self):
        target = np.array([[20, 20, 200, IGNORE, 20]])
        row = np.array([[20, 40, 10, 42, 20]])
        scores = np.array([[.9, .9, .8, .8, .1]])
        none = np.array([[.1, .1, .1, .1, .8]])
        counts = performance(target, row, scores, none, .5, {"spacing_mm": .5, "matching_mm": 2})
        self.assertAlmostEqual(counts["precision"], 1/3, places=6)
        self.assertAlmostEqual(counts["recall"], 1/3, places=6)
        assert counts["missed_positives"] == 2
        assert counts["accepted_on_ignored"] == 1
        assert counts["negative_false_positive_fraction"] == 1
