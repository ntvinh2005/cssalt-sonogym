import unittest
from dataclasses import fields, replace
from unittest.mock import patch

import numpy as np

from workflows.mbb_direct_sonographic.localize import verify_session
from workflows.mbb_direct_sonographic.prepare import read_json
from workflows.mbb_target_verification.live import BASE
from workflows.mbb_target_verification.native_live import CONFIG, NativeTarget, protocol
from workflows.mbb_target_verification.native_verifier import HypothesisAttempt, Observation
from test_mbb_target_feasibility import actor as feasibility_fixture, prediction, record

RULES = read_json(BASE / "mbb_direct_sonographic_v2.json")
IDENTITY = tuple(map(tuple, np.eye(3)))


def make(i, x=0., pose=None, region=None, extent=1., **kw):
    base = Observation(i, f"frame:{i}", f"hash:{i}", .9, (.003 * (i if pose is None else pose), 0., 0.),
                       IDENTITY, ((x, 0., 0.),) if region is None else tuple(region), extent,
                       None if i == 0 else "frame:0", None if i == 0 else 0,
                       "M1_IMAGE_CANDIDATE", True, True)
    return replace(base, **kw)


class M1NativeVerificationTests(unittest.TestCase):
    def setUp(self):
        self.attempt = HypothesisAttempt(make(0), 0, RULES)

    def test_verify_source_and_fresh_local_without_tp_context(self):
        self.attempt.add(make(1, .7))
        result = self.attempt.decision()
        self.assertTrue(result["accepted"])
        self.assertEqual(result["support_frames"], [0, 1])
        self.assertAlmostEqual(result["max_disagreement_mm"], .7)

    def test_single_observation(self):
        self.assertFalse(self.attempt.decision()["accepted"])

    def test_duplicate_image(self):
        outcome = self.attempt.add(make(1, image_hash="hash:0"))
        self.assertEqual(outcome["association"], "DUPLICATE_IMAGE")
        self.assertFalse(self.attempt.decision()["accepted"])

    def test_same_view_with_novel_pixels(self):
        outcome = self.attempt.add(make(1, pose=0))
        self.assertEqual(outcome["association"], "REDUNDANT_VIEW")
        self.assertFalse(self.attempt.decision()["accepted"])

    def test_off_agreement_and_complete_link(self):
        self.attempt.add(make(1, 1.8))
        self.attempt.add(make(2, 3.6))
        result = self.attempt.decision()
        self.assertEqual([g["support_frames"] for g in result["hypotheses"]], [[0, 1], [2]])
        solo = HypothesisAttempt(make(0), 0, RULES)
        solo.add(make(1, 2.001))
        self.assertFalse(solo.decision()["accepted"])

    def test_combined_extent_above_six(self):
        a = make(0, region=((-2.8, 0, 0), (2.8, 0, 0)), extent=5.6)
        b = make(1, region=((-1.8, 0, 0), (3.8, 0, 0)), extent=5.6)
        attempt = HypothesisAttempt(a, 0, RULES)
        attempt.add(b)
        self.assertEqual(attempt.decision()["status"], "MULTIVIEW_REGION_TOO_WIDE")

    def test_unrelated_singleton_is_retained_without_veto(self):
        self.attempt.add(make(1, 20.))
        self.attempt.add(make(2, .1))
        result = self.attempt.decision()
        self.assertTrue(result["accepted"])
        self.assertEqual([g["support_frames"] for g in result["hypotheses"]], [[0, 2], [1]])
        self.assertTrue(result["contradictions"])

    def test_competing_supported_hypotheses(self):
        for i, x in enumerate((.1, 20., 20.5), 1):
            self.attempt.add(make(i, x))
        self.assertEqual(self.attempt.decision()["status"], "COMPETING_SUPPORTED_HYPOTHESES")

    def test_ambiguous_bridge_never_assigned(self):
        self.attempt.add(make(1, 3.))
        event = self.attempt.add(make(2, 1.5))
        self.assertEqual(event["association"], "AMBIGUOUS_HYPOTHESIS")
        self.assertEqual(event["hypotheses"], [0, 1])
        self.assertFalse(self.attempt.decision()["accepted"])

    def test_source_and_attempt_binding(self):
        for row in (make(1, source="frame:2"), make(1, attempt=8)):
            with self.assertRaisesRegex(ValueError, "wrong acquisition"):
                self.attempt.add(row)
        self.assertEqual(self.attempt.latest, 0)

    def test_current_decision_has_no_future_observations(self):
        self.attempt.add(make(1, .3))
        snapshot = self.attempt.decision()
        self.attempt.add(make(2, 14.))
        self.assertEqual(snapshot["latest_observed_frame"], 1)
        self.assertEqual([a["frame"] for a in snapshot["associations"]], [1])
        with self.assertRaisesRegex(ValueError, "noncausal"):
            self.attempt.add(make(1))

    def test_public_fields_and_l5_route_enforced(self):
        self.assertFalse({"reference", "visibility", "human_to_ee", "ct"} & {f.name for f in fields(Observation)})
        with self.assertRaises(TypeError):
            replace(make(1), target_xyz_ct=(1, 2, 3))
        entry = self.attempt.add(make(1, l5_command_band=False))
        self.assertEqual(entry["association"], "OUTSIDE_STAGE1_L5_COMMAND_BAND")
        self.assertFalse(self.attempt.decision()["accepted"])

    def test_integrity_conditions(self):
        self.assertEqual(self.attempt.add(make(1, integrity=False))["association"], "INVALID_ACQUISITION")
        self.assertFalse(self.attempt.decision()["accepted"])

    @patch("workflows.mbb_target_verification.live.image_prediction", return_value=prediction())
    def test_live_acceptance_waits_until_last_local_attempt_finishes(self, _predict):
        fixture = feasibility_fixture()
        active = NativeTarget.__new__(NativeTarget)
        active.__dict__.update(fixture.__dict__)
        active.mode, active.settings = "m1-native", protocol(CONFIG)
        active.l5_boundary = 130.
        active.tracker, active.native_attempts, active.previous_supported, active.accepted = None, [], [], False
        active.policy = {**active.policy, "offsets_index_index_deg": [[0, 2, 0], [0, -2, 0]]}
        image = np.arange(30000, dtype=np.float32).reshape(200, 150)
        self.assertFalse(active.observe(record(0, image), image, False, False))
        schedule = active.local_waypoints([[120, 110, 0], [145, 140, 3.14]])
        next(schedule)
        self.assertFalse(active.observe(record(1, image + 1, .025), image + 1, False, True))
        self.assertFalse(active.accepted)
        next(schedule)
        self.assertFalse(active.observe(record(2, image + 2, .025), image + 2, False, True))
        self.assertFalse(active.accepted)
        self.assertEqual(list(schedule), [])
        self.assertTrue(active.accepted)
        self.assertEqual(active.verifier["support_frames"], [0, 1])

    def test_historical_legacy_context_and_global_veto(self):
        frames = [{"frame_sequence": i, "frame_sha256": f"hash:{i}", "actor_base_to_ee_position_m": [i*.003, 0, 0],
                   "actor_base_to_ee_rotation_columns": IDENTITY} for i in range(3)]
        # A twelve-pixel column shift keeps the first two candidates coincident after a 3 mm pose change.
        rows = [{"status": "M1_IMAGE_CANDIDATE", "direct_candidate": True, "candidate_pixels": [[70, c]],
                 "support_pixels": {}} for c in (74, 68, 115)]
        self.assertEqual(verify_session(frames, rows, [0, 1], RULES)["status"], "LONGITUDINAL_CONTEXT_NOT_SUPPORTED")
        rows[0]["status"] = "LONGITUDINAL_CONTEXT"
        self.assertEqual(verify_session(frames, rows, [0, 1, 2], RULES)["status"], "AMBIGUOUS_MULTIVIEW_REGIONS")

