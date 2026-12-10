import unittest

import numpy as np

from workflows.multi_anatomy.stage1_transition_v152_data import (
    clear_of_image, image_coordinates, transform, windows,
)
from workflows.multi_anatomy.stage1_transition_v152_evaluate import average_precision
from workflows.multi_anatomy.stage1_transition_v152_model import aggregate_landmark


class TransitionPilotTests(unittest.TestCase):
    def test_project_round_trip_and_finite_slice_clearance(self):
        basis = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        origin = np.array([20., -6., 38.])
        uv = np.array([[0., 9.], [149., 199.]])
        image, normal = image_coordinates(transform(uv, origin, basis), origin, basis)
        np.testing.assert_allclose(image, uv)
        np.testing.assert_allclose(normal, 0.)
        assert not clear_of_image(image[None], normal[None], 3.)
        assert clear_of_image(image[None] + [170., 0.], normal[None], 3.)
        assert not clear_of_image(np.array([[[154., 30.], [153., 60.]]]), np.zeros((1, 2)), 3.)


    def test_context_does_not_cross_lane_or_gap(self):
        frames = np.arange(10)
        lanes = np.repeat([0, 1], 5)
        station = np.arange(10)
        time = np.arange(10) / 5.
        side = np.zeros(10)
        output = windows(frames, lanes, station, side, time)
        np.testing.assert_array_equal(np.flatnonzero(output[:, 0] >= 0), [2, 7])
        station[8:] += 1
        output = windows(frames, lanes, station, side, time)
        np.testing.assert_array_equal(np.flatnonzero(output[:, 0] >= 0), [2])


    def test_recognition_groups_ties_and_counts_unavailable_frames(self):
        y = np.array([True, False, True, False])
        assert average_precision(y, np.array([.8, .8, -1, .4])) == .5
        assert average_precision(np.zeros(2, bool), np.array([.8, .9])) is None


    def test_single_lane_cannot_produce_a_landmark(self):
        case = {"origin": np.zeros((6, 3)), "basis": np.repeat(np.eye(3)[None], 6, axis=0),
                "lane": np.ones(6)}
        prediction = {"score": np.ones(6), "uv": np.repeat([[[70., 21.], [82., 21.]]], 6, axis=0),
                      "concentration": np.ones((6, 2))}
        cfg = {"minimum_peak_mass": .10, "margin_distance_mm": [3, 22],
               "aggregation": {"minimum_detections": 5, "minimum_lanes": 2,
                               "axial_depth_radius_mm": 12, "lateral_radius_mm": 35, "competing_support_fraction": .75}}
        assert aggregate_landmark(case, prediction, .8, cfg)["reason"] == "no multi-lane consistent cluster"
        case["lane"][3:] = 2
        result = aggregate_landmark(case, prediction, .8, cfg)
        assert result["reason"] == "accepted landmark"
        np.testing.assert_allclose(result["center_mm"], [.5, 0., 10.5])
