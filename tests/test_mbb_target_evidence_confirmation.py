import unittest
from dataclasses import fields
from inspect import signature
from unittest.mock import patch

import numpy as np

from workflows.mbb_target_verification.evidence_replay import CONFIG
from workflows.mbb_target_verification.evidence_live import EvidenceTarget, protocol
from workflows.mbb_target_verification.evidence_verifier import (
    CONFIRMATION_ELIGIBLE, PROPOSAL_ONLY, EvidenceAttempt,
)
from workflows.mbb_target_verification.image_echo import qualify_echo
from workflows.mbb_target_verification.native_verifier import HypothesisAttempt, Observation
from workflows.mbb_direct_sonographic.prepare import read_json
from test_mbb_target_native_verifier import RULES, make
from test_mbb_target_feasibility import actor as feasibility_fixture, prediction, record

ECHO = read_json(CONFIG)["echo"]
YES, NO = {"passes": True}, {"passes": False}


class ImageEchoTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((20, 14))

    def check(self, pixels, center, points):
        depth = np.arange(5, 11)
        qualified = np.zeros((6, 14), dtype=bool)
        for r, c in points:
            qualified[r-5, c] = True
        with patch("workflows.mbb_target_verification.image_echo.echo_fields",
                   return_value=(depth, None, None, None, qualified)):
            return qualify_echo(self.image, pixels, center, RULES, ECHO)

    def test_matched_columns_count_once_and_depth_boundary_is_inclusive(self):
        result = self.check([[7, 3], [6, 3], [7, 4], [7, 5]], [7, 4],
                            [(5, 3), (7, 3), (9, 4), (7, 5), (7, 6)])
        self.assertTrue(result["passes"])
        self.assertEqual(result["matched_columns"], 3)
        self.assertEqual(len(result["matched_peaks_rc"]), 4)
        self.assertIn([7, 6], result["nearby_qualified_peaks_rc"])
        self.assertNotIn([7, 6], result["matched_peaks_rc"])

    def test_center_distance_in_millimeters(self):
        p = [[7, 1], [7, 2], [7, 3]]
        near = self.check(p, [7, 7], [(7, 1), (7, 2), (7, 3)])
        far = self.check(p, [7, 7.01], [(7, 1), (7, 2), (7, 3)])
        self.assertTrue(near["passes"])
        self.assertEqual(near["center_to_echo_mm"], 2.)
        self.assertEqual(far["reason"], "CENTER_TOO_FAR_FROM_ECHO")

    def test_empty_invalid_and_no_interpolation(self):
        self.assertEqual(qualify_echo(self.image, [], [], RULES, ECHO)["reason"], "EMPTY_CANDIDATE")
        self.assertEqual(qualify_echo(self.image, [[4, 14]], [4, 13], RULES, ECHO)["reason"], "INVALID_CANDIDATE")
        self.assertEqual(qualify_echo(self.image * np.nan, [[4, 4]], [4, 4], RULES, ECHO)["reason"], "INVALID_B_MODE")
        result = self.check([[7, 1], [7, 2], [7, 3]], [7, 2], [(7, 1), (10, 2), (7, 3)])
        self.assertFalse(result["passes"])
        self.assertEqual(result["matched_columns"], 2)

    def test_unpadded_display_edges(self):
        image = np.zeros((30, 12))
        image[0, 3:7] = 1
        failed = qualify_echo(image, [[0, c] for c in range(3, 7)], [0, 4], RULES, ECHO)
        self.assertFalse(failed["passes"])
        self.assertEqual(failed["matched_peaks_rc"], [])


class ConfirmationTests(unittest.TestCase):
    def attempt(self, eligible=True, source=None):
        return EvidenceAttempt(source or make(0), YES if eligible else NO, 0, RULES)

    def test_source_only_does_not_release_even_when_eligible(self):
        for passes in (True, False):
            self.assertFalse(self.attempt(passes).decision()["accepted"])

    def test_unsupported_source_plus_one_local(self):
        a = self.attempt(False)
        a.add(make(1, .5), YES)
        self.assertFalse(a.decision()["accepted"])

    def test_unsupported_source_plus_two_independent_locals(self):
        a = self.attempt(False)
        a.add(make(1, .5, confidence=.8), YES)
        a.add(make(2, 1., confidence=.75), YES)
        result = a.decision()
        self.assertTrue(result["accepted"])
        self.assertEqual(result["source_role"], PROPOSAL_ONLY)
        self.assertEqual(result["support_frames"], [1, 2])
        self.assertEqual(result["region_xyz_mm"], [[.5, 0, 0], [1., 0, 0]])
        self.assertEqual(result["confirmation_confidence"], .75)

    def test_eligible_source_plus_one_local(self):
        a = self.attempt()
        event = a.add(make(1, 1.8), YES)
        self.assertEqual(event["role"], CONFIRMATION_ELIGIBLE)
        self.assertEqual(a.decision()["support_frames"], [0, 1])

    def test_duplicate_and_redundant_pose_from_source_and_each_other(self):
        a = self.attempt(False)
        self.assertEqual(a.add(make(1, image_hash="hash:0"), YES)["association"], "DUPLICATE_IMAGE")
        self.assertEqual(a.add(make(2, pose=0), YES)["association"], "REDUNDANT_VIEW")
        a.add(make(3, .4), YES)
        self.assertEqual(a.add(make(4, pose=3), YES)["association"], "REDUNDANT_VIEW")
        self.assertFalse(a.decision()["accepted"])

    def test_complete_link_and_disagreement(self):
        a = self.attempt(False)
        a.add(make(1, -1.6), YES)
        self.assertEqual(a.add(make(2, 1.6), YES)["association"], "SEPARATE_HYPOTHESIS")
        self.assertFalse(a.decision()["accepted"])

    def test_joint_extent(self):
        source = make(0, extent=5.5, region=((-2.75, 0., 0.), (2.75, 0., 0.)))
        a = self.attempt(source=source)
        a.add(make(1, extent=5.5, region=((-1.75, 0., 0.), (3.75, 0., 0.))), YES)
        self.assertEqual(a.decision()["status"], "MULTIVIEW_REGION_TOO_WIDE")

    def test_competing_supported_hypotheses_and_unconfirmed_competitors(self):
        a = self.attempt()
        a.add(make(1, .2), YES)
        a.add(make(2, 10.), NO)
        a.add(make(3, 10.1), YES)
        self.assertTrue(a.decision()["accepted"])
        a.add(make(4, 10.2), YES)
        self.assertEqual(a.decision()["status"], "COMPETING_SUPPORTED_HYPOTHESES")

    def test_ambiguous_assignment_does_not_add_support(self):
        a = self.attempt()
        a.add(make(1, .1), YES)
        a.add(make(2, 3), YES)
        event = a.add(make(3, 1.7), YES)
        self.assertEqual(event["association"], "AMBIGUOUS_HYPOTHESIS")
        self.assertEqual(a.decision()["status"], "AMBIGUOUS_HYPOTHESIS_ASSOCIATION")

    def test_wrong_source_attempt_and_noncausal_order(self):
        a = self.attempt()
        for record in (make(1, source="other"), make(1, attempt=2)):
            with self.assertRaises(ValueError):
                a.add(record, YES)
        a.add(make(2), YES)
        with self.assertRaises(ValueError):
            a.add(make(1), YES)

    def test_public_information_contract(self):
        self.assertEqual(list(signature(qualify_echo).parameters), ["image", "pixels", "center_rc", "rules", "config"])
        self.assertFalse({"visibility", "reference", "ct", "labels"} & {f.name for f in fields(Observation)})

    def test_historical_native_verifier_remains_source_inclusive(self):
        original = HypothesisAttempt(make(0), 0, RULES)
        original.add(make(1, .8))
        self.assertEqual(original.decision()["support_frames"], [0, 1])

    @patch("workflows.mbb_target_verification.live.image_prediction", return_value=prediction())
    @patch("workflows.mbb_target_verification.evidence_live.echo_for", side_effect=[NO, YES, YES])
    def test_live_waits_for_completed_attempt_and_excludes_source(self, _echo, _predict):
        active = EvidenceTarget.__new__(EvidenceTarget)
        active.__dict__.update(feasibility_fixture().__dict__)
        active.mode, active.settings = "m1-evidence", protocol(CONFIG)
        active.l5_boundary = 130.
        active.tracker, active.evidence_attempts, active.previous_supported, active.accepted = None, [], [], False
        active.policy = {**active.policy, "offsets_index_index_deg": [[0, 2, 0], [0, -2, 0]]}
        image = np.arange(30000, dtype=np.float32).reshape(200, 150)
        self.assertFalse(active.observe(record(0, image), image, False, False))
        self.assertEqual(active.results[0]["evidence_role"], PROPOSAL_ONLY)
        schedule = active.local_waypoints([[120, 110, 0], [145, 140, 3.14]])
        next(schedule)
        self.assertFalse(active.observe(record(1, image + 1, .025), image + 1, False, True))
        next(schedule)
        self.assertFalse(active.observe(record(2, image + 2, -.025), image + 2, False, True))
        self.assertFalse(active.accepted)
        self.assertEqual(list(schedule), [])
        self.assertTrue(active.accepted)
        self.assertEqual(active.verifier["support_frames"], [1, 2])

