import unittest
from dataclasses import fields
from unittest.mock import patch

import numpy as np

from workflows.mbb_target_verification.evidence_verifier import EvidenceAttempt
from workflows.mbb_target_verification.independent_live import CONFIG, MODE, IndependentTarget, protocol
from workflows.mbb_target_verification.independent_verifier import DISCOVERY_PROPOSAL_ONLY, IndependentAttempt
from workflows.mbb_target_verification.native_verifier import Observation
from test_mbb_target_evidence_confirmation import NO, YES
from test_mbb_target_feasibility import actor as feasibility_fixture, prediction, record
from test_mbb_target_native_verifier import RULES, make


class IndependentLocalTests(unittest.TestCase):
    def setUp(self):
        self.attempt = IndependentAttempt(make(0), YES, 0, RULES)

    def test_proposal_excluded_with_or_without_echo(self):
        for echo in (YES, NO):
            attempt = IndependentAttempt(make(0, confidence=.99), echo, 0, RULES)
            before = attempt.decision()
            self.assertEqual(before["source_role"], DISCOVERY_PROPOSAL_ONLY)
            self.assertEqual(before["hypotheses"][0]["support_frames"], [])
            self.assertFalse(before["accepted"])
            attempt.add(make(1, .5, confidence=.8), YES)
            self.assertFalse(attempt.decision()["accepted"])
            attempt.add(make(2, .9, confidence=.75), YES)
            result = attempt.decision()
            self.assertTrue(result["accepted"])
            self.assertEqual(result["support_frames"], [1, 2])
            self.assertEqual(result["region_xyz_mm"], [[.5, 0, 0], [.9, 0, 0]])
            self.assertEqual(result["confirmation_confidence"], .75)

    def test_wrong_source_or_attempt_cannot_enter(self):
        for i in (1, 2):
            for provenance in ({"source": "different"}, {"attempt": 1}):
                with self.assertRaises(ValueError):
                    self.attempt.add(make(i, **provenance), YES)
        self.assertFalse(self.attempt.decision()["accepted"])

    def test_hash_and_achieved_pose_distinct_from_source_and_each_other(self):
        for record, reason in ((make(1, image_hash="hash:0"), "DUPLICATE_IMAGE"),
                               (make(2, pose=0), "REDUNDANT_VIEW"),
                               (make(3), "CONFIRMS_HYPOTHESIS"),
                               (make(4, image_hash="hash:3"), "DUPLICATE_IMAGE"),
                               (make(5, pose=3), "REDUNDANT_VIEW")):
            self.assertEqual(self.attempt.add(record, YES)["association"], reason)
        self.assertFalse(self.attempt.decision()["accepted"])

    def test_disagreement_and_proposal_only_local(self):
        self.attempt.add(make(1, -1.5), YES)
        result = self.attempt.add(make(2, 1.5), YES)
        self.assertEqual(result["association"], "SEPARATE_HYPOTHESIS")
        self.assertEqual(self.attempt.add(make(3, -1.3), NO)["association"], "ASSOCIATED_PROPOSAL_ONLY")
        self.assertFalse(self.attempt.decision()["accepted"])

    def test_incompatible_to_source_despite_local_agreement(self):
        for i, x in ((1, 10.), (2, 10.3)):
            self.attempt.add(make(i, x), YES)
        verdict = self.attempt.decision()
        self.assertFalse(verdict["accepted"])
        self.assertEqual(verdict["competing_hypotheses"], [1])

    def test_joint_extent(self):
        attempt = IndependentAttempt(make(0, region=((-2.75, 0., 0.), (2.75, 0., 0.)), extent=5.5),
                                     YES, 0, RULES)
        attempt.add(make(1, region=((-3.25, 0., 0.), (2.25, 0., 0.)), extent=5.5), YES)
        attempt.add(make(2, region=((-2.25, 0., 0.), (3.25, 0., 0.)), extent=5.5), YES)
        self.assertEqual(attempt.decision()["status"], "MULTIVIEW_REGION_TOO_WIDE")

    def test_competing_and_ambiguous_local_groups(self):
        a = self.attempt
        for i, x in ((1, .1), (2, .2), (3, 3.), (4, 3.1)):
            a.add(make(i, x), YES)
        self.assertEqual(a.decision()["status"], "COMPETING_SUPPORTED_HYPOTHESES")
        b = IndependentAttempt(make(0), YES, 0, RULES)
        for i, x in ((1, .1), (2, .2), (3, 3.), (4, 1.7)):
            b.add(make(i, x), YES)
        self.assertEqual(b.decision()["status"], "AMBIGUOUS_HYPOTHESIS_ASSOCIATION")
        self.assertEqual(b.groups[0], [make(1, .1), make(2, .2)])

    def test_noncausal_and_privileged_inputs_rejected(self):
        self.attempt.add(make(2), YES)
        with self.assertRaises(ValueError):
            self.attempt.add(make(1), YES)
        self.assertFalse({"visibility", "reference", "ct", "labels"} & {f.name for f in fields(Observation)})

    def test_reject_invalid_acquisition_level_extent_and_low_confidence(self):
        for index, change in enumerate(({"integrity": False}, {"l5_command_band": False}, {"extent": 6.01}), 1):
            self.assertNotEqual(self.attempt.add(make(index, **change), YES)["association"], "CONFIRMS_HYPOTHESIS")
        with self.assertRaises(ValueError):
            self.attempt.add(make(4, confidence=.62), YES)
        self.assertFalse(self.attempt.decision()["accepted"])

    def test_a3_still_counts_an_eligible_source(self):
        historical = EvidenceAttempt(make(0), YES, 0, RULES)
        historical.add(make(1, .5), YES)
        self.assertEqual(historical.decision()["support_frames"], [0, 1])

    @patch("workflows.mbb_target_verification.live.image_prediction", return_value=prediction())
    @patch("workflows.mbb_target_verification.evidence_live.echo_for", side_effect=[YES, YES, YES])
    def test_live_end_of_attempt_and_public_input(self, _echo, _predict):
        active = IndependentTarget.__new__(IndependentTarget)
        active.__dict__.update(feasibility_fixture().__dict__)
        active.mode, active.settings = MODE, protocol(CONFIG)
        active.l5_boundary = 130.
        active.tracker, active.evidence_attempts, active.previous_supported, active.accepted = None, [], [], False
        active.policy = {**active.policy, "offsets_index_index_deg": [[0, 2, 0], [0, -2, 0]]}
        image = np.arange(30000, dtype=np.float32).reshape(200, 150)
        with self.assertRaises(ValueError):
            active.observe({**record(0, image), "reference": []}, image, False, False)
        self.assertFalse(active.observe(record(0, image), image, False, False))
        self.assertEqual(active.results[0]["evidence_role"], DISCOVERY_PROPOSAL_ONLY)
        schedule = active.local_waypoints([[120, 110, 0], [145, 140, 3.14]])
        next(schedule)
        self.assertFalse(active.observe(record(1, image + 1, .025), image + 1, False, True))
        self.assertFalse(active.tracker.decision()["accepted"])
        next(schedule)
        self.assertFalse(active.observe(record(2, image + 2, -.025), image + 2, False, True))
        self.assertFalse(active.accepted)
        self.assertEqual(list(schedule), [])
        self.assertTrue(active.accepted)
        self.assertEqual(active.verifier["support_frames"], [1, 2])
