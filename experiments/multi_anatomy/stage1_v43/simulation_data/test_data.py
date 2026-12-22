"""Tests for the simulator data boundary and physical detector matching."""

from unittest import TestCase, main
from unittest.mock import Mock

import numpy as np

from .bank import Bank
from .prepare import ray_cloud
from .reach import directional_reach
from workflows.multi_anatomy.stage1_multilane_clouds import fuse


class SimulatorDataTests(TestCase):
    def test_fit_loader_rejects_outer_and_calibration(self):
        bank = Bank.__new__(Bank)
        bank.folds = {0: {"fit": ["fit"], "validation": ["cal"], "test": ["outer"]}}
        bank.actor = Mock(return_value={"image": np.zeros((2, 1, 200, 150))})
        bank._labels = Mock(return_value={"part": np.full((2, 150), -1)})
        with self.assertRaises(ValueError):
            bank.window(0, "outer", slice(None))
        with self.assertRaises(ValueError):
            bank.window(0, "cal", slice(None))
        with self.assertRaises(ValueError):
            bank.window(0, "outer", slice(None), "test")
        bank.actor.assert_not_called()
        bank._labels.assert_not_called()

    def test_image_coordinates_round_trip_in_mm(self):
        basis = np.array([[[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]])
        pose = dict(origin=np.array([[10., -20., 30.]]), basis=basis,
                    frame=np.array([47]), lane=np.array([3]))
        row = np.array([8, 40])
        col = np.array([74, 90])
        points = ray_cloud(pose, np.zeros(2, dtype=int), row, col, np.ones(2))
        np.testing.assert_allclose(points["xyz_mm"], [[14., -20.5, 30.], [30., -12.5, 30.]])
        local = (points["xyz_mm"] - pose["origin"]) @ basis[0]
        np.testing.assert_array_equal(local[:, 0] / .5 + 75, col)
        np.testing.assert_array_equal(local[:, 2] / .5, row)
        mirrored = np.diag([-1., 1., 1.])
        reflected_pose = {**pose, "origin": pose["origin"] @ mirrored.T, "basis": mirrored @ basis}
        reflected = ray_cloud(reflected_pose, np.zeros(2, dtype=int), row, col, np.ones(2))
        np.testing.assert_allclose(reflected["xyz_mm"], points["xyz_mm"] @ mirrored.T)
        reflected_local = (reflected["xyz_mm"] - reflected_pose["origin"]) @ reflected_pose["basis"][0]
        np.testing.assert_array_equal(local, reflected_local)

    def test_repeated_frames_keep_one_view_id(self):
        pose = dict(origin=np.zeros((3, 3)), basis=np.broadcast_to(np.eye(3), (3, 3, 3)),
                    frame=np.array([17, 18, 91]), lane=np.array([2, 2, 8]))
        cloud = ray_cloud(pose, np.arange(3), np.full(3, 10), np.full(3, 75), np.ones(3))
        fused = fuse(cloud, 2.)
        np.testing.assert_array_equal(fused["lanes"], [2])
        np.testing.assert_array_equal(fused["frames"], [3])
        np.testing.assert_array_equal(fused["observations"], [3])

    def test_directional_match_uses_mm_and_keeps_scan_frames_separate(self):
        target = np.array([[12, 200, -100], [12, 200, 20]])
        result = directional_reach(target, np.array([0, 1]), np.array([2, 2]), np.array([12, 18]))
        np.testing.assert_array_equal(result, [[True, False, False], [False, False, True]])


if __name__ == "__main__":
    main()
