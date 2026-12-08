"""Verify exact-index exports and the sealed selection contract."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v13_review import numerical
from workflows.multi_anatomy.stage1_landmark_v131_review import anchor_metadata, choose_view, marking, template


class V131ReviewTests(unittest.TestCase):
    def test_preserves_nonsequential_measured_indices_and_membership(self):
        xyz = np.array([[0.001101, -21.12543, 0.0], [2.88999, 3.23232, -100.009]], np.float32)
        indices = np.array([502, 20], np.int32)
        pred = {"semantic": np.array([0, 3], np.uint8), "membership": np.array([73, -1], np.int32)}
        labels = np.array([5, 0], np.int8)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            hashes = numerical(folder, xyz, indices, pred, labels, labels, labels-1, labels*0)
            self.assertEqual(set(hashes), {"map.npz", "map.csv", "map.ply"})
            with (folder/"map.csv").open() as f:
                self.assertEqual([r["anatomical_label"] for r in csv.DictReader(f)], ["L5_TP", "Sacrum"])

    def test_distinguishes_anchor_edges_from_intervals_and_measurements(self):
        anchor = {"s": 50., "interval": [45., 55.], "vertices": [2], "valid": True}
        out = anchor_metadata(anchor, np.array([-60., 20., 30.]))
        self.assertEqual(out["markers"], [[10., 0., 0.], [15., 0., 0.], [5., 0., 0.]])
        np.testing.assert_equal(marking(anchor, 4), [0, 0, 1, 0])
        with self.assertRaises(ValueError):
            marking(anchor, 2)

    def test_prefers_selected_family_when_archived(self):
        methods = ("R2/B3", "R2/B3/TP-SAP")
        selected = {"arm": "R2", "method": "B3", "family": "TP/SAP"}
        self.assertEqual(choose_view(methods, selected), "R2/B3/TP-SAP")
        self.assertEqual(choose_view(methods, {**selected, "family": "method default"}), "R2/B3")

    def test_webgl_uses_original_float32_coordinates(self):
        html = template()
        self.assertIn("decode(l.xyz,Float32Array)", html)
        self.assertIn("decode(item.vertexIndex, Int32Array)", html)
        self.assertNotIn("decode(l.xyz,Int16Array)", html)


if __name__ == "__main__":
    unittest.main()
