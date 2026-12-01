import json
from pathlib import Path

import numpy as np
from tempfile import TemporaryDirectory
import unittest
import torch

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.localize import distinct_poses, region_distance
from workflows.mbb_target_training.models import normalize, regions
from workflows.mbb_target_verification.live import (
    BASE, THRESHOLD, LiveTarget, authorize, candidate_from_prediction, image_prediction,
)
from workflows.mbb_target_verification.match import match


RULES = json.loads((BASE / "mbb_direct_sonographic_v2.json").read_text())


def frame(x=0., hash_value="A", angle=0.):
    c, s = np.cos(angle), np.sin(angle)
    matrix = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return {"actor_base_to_ee_position_m": [x, 0., 0.], "actor_base_to_ee_rotation_columns": matrix,
            "frame_sha256": hash_value, "frame_sequence": 0}


class TargetVerificationTest(unittest.TestCase):
    def test_image_only_preprocessing_matches_frozen_model_api(self):
        class ObservedInput(torch.nn.Module):
            def forward(self, image):
                torch.testing.assert_close(image, normalize(raw[None]), rtol=0., atol=0.)
                assert image.shape == (1, 1, 200, 150)
                return image[:, 0], None, None

        raw = np.linspace(0., 1., 30000, dtype=np.float32).reshape(200, 150)
        pred = image_prediction(ObservedInput(), raw)
        assert pred["heatmaps"].shape == (1, 200, 150)
        assert not {"pose", "grid", "reference", "semantic"} & set(pred)


    def test_threshold_abstention_and_calibrated_translation(self):
        heat = np.zeros((1, 200, 150), dtype=float)
        heat[0, 51, 64] = np.nextafter(THRESHOLD, 0.)
        prediction = {**regions(heat), "heatmaps": heat}
        first = candidate_from_prediction(prediction, frame(), RULES)
        assert first["status"] == "BELOW_FROZEN_THRESHOLD"
        assert first["candidate_xyz_mm"] == []
        heat[0, 51, 64] = THRESHOLD
        prediction = {**regions(heat), "heatmaps": heat}
        first = candidate_from_prediction(prediction, frame(), RULES)
        moved = candidate_from_prediction(prediction, frame(x=.003), RULES)
        assert first["model_detected"] and first["candidate_pixels"] == [[51, 64]]
        np.testing.assert_allclose(first["candidate_xyz_mm"][0], first["center_robot_base_mm"], atol=1e-6)
        np.testing.assert_allclose(np.array(moved["candidate_xyz_mm"]) - first["candidate_xyz_mm"], [[3, 0, 0]])


    def test_original_distinct_pose_and_spatial_rules(self):
        frames = [frame(hash_value="A"), frame(x=.0002, hash_value="B"),
                  frame(x=.003, hash_value="A"), frame(x=.003, hash_value="C")]
        for i, public in enumerate(frames):
            public["frame_sequence"] = i
        distinct = distinct_poses(frames, RULES)
        assert not distinct[0, 1]
        assert not distinct[0, 2]
        assert distinct[0, 3]
        assert region_distance(np.array([[0., 0., 0.]]), np.array([[0., 2., 0.]])) == RULES["max_disagreement_mm"]


    def test_readiness_and_evaluator_information_boundary(self):
        directory = TemporaryDirectory()
        path = Path(directory.name) / "gate.json"
        path.write_text(json.dumps({"decision": "NOT_READY", "checks": {"discrimination": False},
                                    "selected_image_model": "M1"}))
        assert authorize("shadow", path)
        with unittest.TestCase().assertRaisesRegex(ValueError, "must pass"):
            authorize("autonomous", path)
        path.write_text(json.dumps({"decision": "PASS", "checks": {"discrimination": True},
                                    "selected_image_model": "M1"}))
        assert authorize("autonomous", path)
        actor = LiveTarget.__new__(LiveTarget)
        with self.assertRaisesRegex(ValueError, "public acquisition"):
            actor.observe({"patient_relative_transform": np.eye(4)}, np.zeros((200, 150)), False, False)
        actor.mode = "shadow"
        actor.source = 0
        assert actor.local_waypoints(np.zeros((2, 3))) == []
        directory.cleanup()

    def test_shadow_consumes_the_frozen_public_acquisition_contract(self):
        class ConfidentImage(torch.nn.Module):
            def forward(self, image):
                logits = torch.full((1, 200, 150), -8.)
                logits[:, 98, 68] = 5.
                return logits, None, None

        actor = LiveTarget.__new__(LiveTarget)
        actor.mode, actor.model, actor.rules = "shadow", ConfidentImage(), RULES
        actor.frames, actor.results, actor.heatmaps = [], [], []
        actor.source, actor.verifier = None, None
        image = np.ones((200, 150), dtype=np.float32)
        public = dict(frame(hash_value=ultrasound_sha256(image)), acquisition_id="mock:1", phase="longitudinal",
                      waypoint_index=0, image_valid=True, contact_ok=True, producer_advanced=True, transition_valid=True,
                      producer_sequence=1, stage1_session_id="cf7_00", actor_base_to_ee_quaternion_wxyz=[1, 0, 0, 0],
                      actor_joint_position_rad=[0] * 7, simulation_step=1, simulation_time_s=.01,
                      requested_relative_pose_index=[0, 0, 0], executed_relative_pose_index=[0, 0, 0],
                      level_hypotheses=["L5"])
        self.assertFalse(actor.observe(public, image, True, False))
        self.assertTrue(actor.results[0]["model_detected"])
        self.assertIsNone(actor.source)


    def test_matching_disjoint_groups_and_full_rigid_rotation(self):
        rows = [dict(frame(x, str(i), rotation), visibility=label) for i, (x, rotation, label) in enumerate([
            (0., 0., "TARGET_VISIBLE"), (.001, 0., "TARGET_OUT_OF_FOV"),
            (.0015, 0., "TARGET_OUT_OF_PLANE"), (.005, 0., "TARGET_PARTIALLY_VISIBLE"),
            (.006, np.deg2rad(3), "TARGET_OUT_OF_PLANE"), (.0055, 0., "VISIBILITY_UNCERTAIN"),
        ])]
        config = {"translation_mm": 2., "rotation_deg": 1., "strict_translation_mm": 1., "strict_rotation_deg": .5,
                  "identical_translation_mm": .1, "identical_rotation_deg": .1}
        matches = match(rows, config)
        assert len(matches["supervised_negative"]) == 1
        primary = matches["supervised_negative"][0]
        assert (primary["positive_index"], primary["comparison_index"], primary["strict"]) == (0, 1, True)
        assert len(matches["uncertain"]) == 1

