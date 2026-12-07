"""Check the actor review boundary and original measured indices."""

from base64 import b64decode
import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v93_review import encode_score, html_files, verify_arm


class ConservativeReviewTest(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[1.123456789, 2, 3], [4, 5, 6], [7, 8, 9], [2, 3, 4]])
        self.index = np.arange(len(self.xyz))
        self.baseline = {
            "xyz_mm": self.xyz, "vertex_index": self.index, "membership": [0, 1, -1, -1],
            "semantic": np.array([0, 1, 2, 3]), "original_semantic": np.array([0, 1, 2, 3]),
            "display_semantic": [0, 1, -1, 3], "decoder_eligible": np.array([True, True, False, False]),
            "decoder_probability": np.array([[.9, .04, .03, .03], [.01, .97, .01, .01],
                                             [.2, .2, .4, .2], [.01, .01, .01, .97]]),
            "removed": [False, False, False, False],
        }
        self.filtered = {
            **self.baseline, "semantic": [0, 4, 2, 3], "display_semantic": [0, 4, -1, 3],
            "decoder_eligible": [True, False, False, False], "removed": [False, True, False, False],
            "membership": [0, -1, -1, -1],
        }

    def test_gate_preserves_retained_class_probability_and_unknown_state(self):
        part, eligible, removed = verify_arm("G1", self.filtered, self.baseline, self.xyz, self.index)
        np.testing.assert_array_equal(part, [0, 4, 5, 3])
        np.testing.assert_array_equal(eligible, [True, False, False, False])
        np.testing.assert_array_equal(removed, [False, True, False, False])
        changed = {**self.filtered, "decoder_probability": self.baseline["decoder_probability"].copy()}
        changed["decoder_probability"][0, 0] = .89
        with self.assertRaises(AssertionError):
            verify_arm("G1", changed, self.baseline, self.xyz, self.index)

    def test_gate_cannot_admit_or_relabel_a_target(self):
        admitted = {**self.filtered, "semantic": [0, 4, 2, 3], "display_semantic": [0, 4, 2, 3],
                    "decoder_eligible": [True, False, True, False], "membership": [0, -1, 1, -1]}
        with self.assertRaisesRegex(ValueError, "admitted previously ineligible"):
            verify_arm("G1", admitted, self.baseline, self.xyz, self.index)
        relabelled = {**self.filtered, "semantic": [2, 4, 2, 3], "display_semantic": [2, 4, -1, 3]}
        with self.assertRaises(AssertionError):
            verify_arm("G1", relabelled, self.baseline, self.xyz, self.index)

    def test_gate_cannot_display_a_rejected_point_as_a_target(self):
        contradictory = {**self.filtered, "display_semantic": [0, 1, -1, 3]}
        with self.assertRaisesRegex(ValueError, "display as Other or UNKNOWN"):
            verify_arm("G1", contradictory, self.baseline, self.xyz, self.index)

    def test_score_encoding_checks_alignment_and_domain(self):
        q = np.array([0., .25, .7, 1.])
        reconstructed = np.frombuffer(b64decode(encode_score(q, self.index)), dtype="<u2") / 65535
        np.testing.assert_allclose(reconstructed, q, atol=.5 / 65535, rtol=0)
        with self.assertRaisesRegex(ValueError, "every measured vertex"):
            encode_score(q[:-1], self.index)
        q[-1] = np.nan
        with self.assertRaisesRegex(ValueError, "every measured vertex"):
            encode_score(q, self.index)

    def test_actor_html_physically_omits_the_evaluator_payload(self):
        actor = {"scene": {"v7": {"method": "G0", "views": {"G0": {"regions": []}}}}}
        evaluator = {"scene": {"v7": {**actor["scene"]["v7"], "offline": {"identity": "private-token"}}}}
        with tempfile.TemporaryDirectory() as saved:
            public_path, evaluator_path = html_files(Path(saved), actor, evaluator)
            public = public_path.read_text()
            privileged = evaluator_path.read_text()
            self.assertNotIn("private-token", public)
            self.assertIn("private-token", privileged)
            self.assertNotIn('<option value="evaluator">', public)
            self.assertIn('<option value="evaluator">', privileged)
            text = re.search(r'<script id="dataset" type="application/json">(.*?)</script>', public, re.S)
            self.assertIsNotNone(text)
            self.assertEqual(json.loads(text.group(1)), actor)


if __name__ == "__main__":
    unittest.main()
