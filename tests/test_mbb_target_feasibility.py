import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from two_stage_navigation.contracts import ultrasound_sha256
from two_stage_navigation.simple_landmark_mapping import project_image
from workflows.mbb_target_training.models import regions
from workflows.mbb_target_verification.feasibility import FEASIBILITY_FIELDS, FeasibilityTarget, protocol
from workflows.mbb_target_verification.live import BASE, authorize, read_json


SETTINGS = BASE / "mbb_autonomous_localization_feasibility_v1.json"


def record(i, image, yaw=0, shift=0):
    sine, cosine = np.sin(yaw), np.cos(yaw)
    rotation = [[cosine, 0., sine], [0., 1., 0.], [-sine, 0., cosine]]
    pose = {
        "actor_base_to_ee_position_m": [0., 0., 0.],
        "actor_base_to_ee_rotation_columns": rotation,
    }
    if yaw:
        aim = project_image(record(0, image), (200, 150), .5)[60, 74]
        zero = project_image(pose, (200, 150), .5)[60, 74]
        pose["actor_base_to_ee_position_m"] = ((aim - zero + [shift, 0., 0.]) / 1000).tolist()
    return dict(pose, acquisition_id=f"frame:{i}", frame_sha256=ultrasound_sha256(image),
                frame_sequence=i, phase="longitudinal" if i == 0 else "oblique", waypoint_index=i,
                image_valid=True, contact_ok=True, producer_advanced=True, transition_valid=True,
                producer_sequence=i, stage1_session_id="cf7_00",
                actor_base_to_ee_quaternion_wxyz=[np.cos(yaw/2), 0., np.sin(yaw/2), 0.],
                actor_joint_position_rad=[0.] * 7, simulation_step=i, simulation_time_s=.01*i,
                requested_relative_pose_index=[133, 123, 1.57])


def actor():
    a = FeasibilityTarget.__new__(FeasibilityTarget)
    a.mode, a.settings, a.model = "feasibility", protocol(SETTINGS), None
    a.rules = read_json(BASE / "mbb_direct_sonographic_v2.json")
    a.policy = read_json(BASE / "mbb_local_active_verification_v1.json")
    a.frames, a.results, a.heatmaps, a.planned = [], [], [], []
    a.local_commands, a.attempts, a.verification_steps = [], [], []
    a.source, a.verifier = None, None
    return a


def prediction():
    heat = np.zeros((1, 200, 150))
    heat[0, 60, 74] = .95
    return {**regions(heat), "heatmaps": heat}


class FeasibilityTest(unittest.TestCase):
    def setUp(self):
        self.raster = np.arange(30000, dtype=np.float32).reshape(200, 150)
        self.limits = [[120, 110, 0], [145, 140, 3.14]]

    def test_mode_and_boundary(self):
        authorize("feasibility", SETTINGS)
        with self.assertRaises(ValueError):
            authorize("autonomous", SETTINGS)
        self.assertNotIn("executed_relative_pose_index", FEASIBILITY_FIELDS)
        self.assertNotIn("level_hypotheses", FEASIBILITY_FIELDS)
        with self.assertRaisesRegex(ValueError, "public acquisition contract"):
            actor().observe(dict(record(0, self.raster), human_to_ee_position_m=[0, 0, 0]), self.raster, True, False)

    @patch("workflows.mbb_target_verification.live.image_prediction", return_value=prediction())
    def test_fresh_local_support_bound_to_initial_candidate(self, predict):
        a = actor()
        self.assertFalse(a.observe(record(0, self.raster), self.raster, True, False))
        schedule = a.local_waypoints(self.limits)
        next(schedule)
        self.assertFalse(a.observe(record(1, self.raster, .025), self.raster, False, True))
        next(schedule)
        other = self.raster + 1
        self.assertTrue(a.observe(record(2, other, .025), other, False, True))
        self.assertEqual(a.verifier["support_frames"], [0, 2])
        self.assertEqual(a.attempts[0]["outcome"], "MULTI_VIEW_VERIFIED")

    @patch("workflows.mbb_target_verification.live.image_prediction", return_value=prediction())
    def test_resume_after_disagreement_and_preserve_total_budget(self, predict):
        a = actor()
        a.observe(record(0, self.raster), self.raster, True, False)
        schedule = a.local_waypoints(self.limits)
        next(schedule)
        other = self.raster + 1
        self.assertFalse(a.observe(record(1, other, .025, 5), other, False, True))
        self.assertEqual(a.verifier["status"], "AMBIGUOUS_MULTIVIEW_REGIONS")
        self.assertEqual(len(list(schedule)), 15)
        self.assertIsNone(a.source)
        a.observe(record(2, self.raster + 2), self.raster + 2, False, False)
        self.assertEqual(len(list(a.local_waypoints(self.limits))), 8)
        self.assertEqual(len(a.local_commands), 24)
        self.assertEqual(len(list(a.local_waypoints(self.limits))), 0)

