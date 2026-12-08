"""Test viewer-only flags, exact exports, and latent-position isolation."""

from base64 import b64decode
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v13_review import numerical
from workflows.multi_anatomy.stage1_landmark_v132_review import (
    FLAG_BEST_ESTIMATE_MAP, FLAG_OUTSIDE, FLAG_PROPAGATED, FLAG_UNCERTAIN_ASSIGNMENT, TRACKS,
    multitrack_metadata, numerical_layers, template,
)


class MultiTrackReviewTest(unittest.TestCase):
    def setUp(self):
        self.pred = {"membership": np.array([40, 40, 81, -1]), "semantic": np.array([0, 0, 1, 3])}
        self.anchor = {"valid": True, "s": 31., "interval": [27., 38.], "vertices": [3]}
        observed = {"slot": 0, "members": [40], "level": 5, "support": .75,
                    "tracks": ["TP-A"], "missing_tracks": ["SP"]}
        latent = {"slot": 1, "members": [81], "level": 4, "latent": True}
        self.result = {
            "anchor": self.anchor, "chains": {k: {"positions": []} for k in ("TP", "SAP", "SP")},
            "tracks": {k: {"positions": [observed] if k == "TP-A" else []} for k in TRACKS},
            "positions": [observed], "latent_positions": [latent],
            "forward": [observed, latent], "backward": [observed],
            "primary": 0, "first_level": 5, "reason": "supported", "hypotheses": [],
            "clusters": [
                {"id": 40, "part": 0, "level": 5, "relative": 1, "side": "L",
                 "duplicate": False, "outlier": False, "propagated": True, "confidence": .6, "uncertain": True},
                {"id": 81, "part": 1, "level": None, "relative": None, "side": None,
                 "duplicate": False, "outlier": True, "outside_scope": True, "confidence": 0.},
            ],
        }

    def test_layers_preserve_memberships_and_unknown_slots(self):
        original = self.pred["membership"].copy()
        labels = numerical_layers(self.pred, self.result, "B4/best")
        np.testing.assert_array_equal(labels[0], [5, 5, 0, 0])
        best = FLAG_PROPAGATED | FLAG_BEST_ESTIMATE_MAP | FLAG_UNCERTAIN_ASSIGNMENT
        np.testing.assert_array_equal(labels[3], [
            best, best,
            FLAG_OUTSIDE | 2, 0,
        ])
        xyz = np.array([[55., .01, -211.055], [.035, 3.1, 5.], [6., 7., 8.], [9., 10., 11.]], np.float32)
        indices = np.array([12, 17, 5, 1], np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            numerical(folder, xyz, indices, self.pred, *labels)
            with np.load(folder/"map.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["flags"], labels[3])
                np.testing.assert_array_equal(data["instance"], original)
        np.testing.assert_array_equal(self.pred["membership"], original)

    def test_only_measured_associations_have_rendered_coordinates(self):
        labels = numerical_layers(self.pred, self.result, "B4")
        data = multitrack_metadata(self.pred, self.result, self.anchor, self.anchor, np.zeros(3),
                                   {40: [1., 2., 3.], 81: [9., 8., 7.]}, labels)
        self.assertEqual(data["consensus"]["tracks"]["TP-A"][0]["vertices"], [[1., 2., 3.]])
        self.assertEqual(data["consensus"]["latent"], [{"slot": 1, "level": 4, "reason": None}])
        self.assertEqual(len(data["consensus"]["forward"]), 1)
        bins = {k: np.frombuffer(b64decode(value), np.uint8) for k,value in data["bins"].items()}
        np.testing.assert_array_equal(bins["tracks"], [1, 1, 0, 0])
        np.testing.assert_array_equal(bins["consensus"], [191, 191, 0, 0])

    def test_template_reuses_exact_coordinates_and_installs_controls_before_draw(self):
        html = template()
        self.assertIn("V13.2 measured vertebral labels", html)
        self.assertIn("decode(l.xyz,Float32Array)", html)
        self.assertLess(html.index("'v132Association'"), html.index("window.addEventListener('resize',draw);rebuild();"))


if __name__ == "__main__":
    unittest.main()
