import unittest

import numpy as np
import torch

from workflows.mbb_target_training.data import near
from workflows.mbb_target_training.metrics import average_precision, operating_point
from workflows.mbb_target_training.models import masked_target_loss, predict_constant, to_world


class DirectTargetTest(unittest.TestCase):
    def test_unresolved_images_contribute_zero_target_gradient(self):
        value = torch.randn((1, 12, 14), requires_grad=True)
        heat = torch.zeros_like(value)
        valid = torch.zeros_like(value, dtype=torch.bool)
        loss = masked_target_loss(value, heat, valid, 24)
        loss.backward()
        self.assertEqual(float(loss), 0.)
        self.assertEqual(torch.count_nonzero(value.grad), 0)

    def test_pose_overlap_requires_both_physical_constraints(self):
        position = np.array([[0., 0., 0.], [0., 1., 0.], [0., 3., 0.]])
        rotation = np.repeat(np.eye(3)[None], 3, axis=0)
        rotated = np.deg2rad(2.)
        rotation[1, :2, :2] = [[np.cos(rotated), -np.sin(rotated)], [np.sin(rotated), np.cos(rotated)]]
        overlap = near((position[:1], rotation[:1]), (position, rotation), 2, 1)
        self.assertEqual(overlap.tolist(), [[True, False, False]])

    def test_calibrated_constant_projection_inverts_pixel_projection(self):
        grid = np.array([[[1., 2., 3.], [1.5, 2., 3.], [1., 2., 3.5]]])
        fused = np.array([[64., 37.]])
        point = to_world(fused, grid)[0]
        prediction = predict_constant(point, grid)
        np.testing.assert_allclose(prediction["rc"], fused)
        np.testing.assert_allclose(prediction["score"], [1.])

    def test_metrics_exclude_occluded_and_uncertain_from_false_positives(self):
        result = operating_point(np.array([.9, .8, .7, .6, .1]), np.array([2, 4, 5, 0, 3]),
                                 np.array([.3, np.nan, np.nan, np.nan, 1.]), .5)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))
        self.assertEqual(result["abstention"], .2)
        self.assertEqual(average_precision(np.repeat(.41, 5), np.array([True, False, True, False, False])), .4)


if __name__ == "__main__":
    unittest.main()
