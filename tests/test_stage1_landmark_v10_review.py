"""Check the actor graph review boundary and measured node alignment."""

from base64 import b64decode
import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v10_review import (
    graph_payload, html_files, operation_masks, verify_arm,
)


class GraphReviewTest(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[1.123456789, 2, 3], [4, 5, 6], [7, 8, 9], [2, 3, 4]])
        self.index = np.arange(4)
        self.baseline = {"xyz_mm": self.xyz, "vertex_index": self.index,
                         "decoder_eligible": np.array([True, True, False, False]),
                         "semantic": np.array([1, 1, 2, 3]), "membership": np.array([5, -1, -1, -1]),
                         "probability": np.array([[.02, .93, .04, .01], [.01, .97, .01, .01],
                                                  [.2, .2, .4, .2], [.01, .01, .01, .97]]),
                         "display_semantic": np.array([1, 1, -1, 3]),
                         "other_score_s2": np.array([.1, .4, .7, .9])}
        self.graph = {"xyz_mm": self.xyz, "vertex_index": self.index,
                      "vertex_node": np.array([0, 1, -1, -1]), "node_part": np.array([1, 1]),
                      "node_xyz": self.xyz[:2], "edge": np.array([[0, 1]]), "edge_local": np.array([1]),
                      "node_g0": np.array([5, -1]), "node_size": np.array([1, 1]),
                      "features": np.array([[1.3, -.11]])}

    def test_graph_inspection_payload_preserves_node_mapping(self):
        packed = graph_payload(self.graph, self.baseline, self.index, np.zeros(3), ("a", "b"))
        np.testing.assert_array_equal(np.frombuffer(b64decode(packed["vertex_node"]), dtype="<u2"), [1, 2, 0, 0])
        np.testing.assert_array_equal(np.frombuffer(b64decode(packed["edge"]), dtype="<u2"), [0, 1])
        np.testing.assert_equal(packed["feature_min"], [1.3, -.11])
        assert packed["nodes"] == 2 and packed["edges"] == 1
        changed = {**self.graph, "vertex_node": np.array([0, 1, 1, -1])}
        with self.assertRaises(AssertionError):
            graph_payload(changed, self.baseline, self.index, np.zeros(3), ("a", "b"))

    def test_unassigned_target_can_join_an_instance_but_not_unknown(self):
        changed = {**self.baseline, "membership": np.array([0, 0, -1, -1])}
        np.testing.assert_array_equal(verify_arm(changed, self.baseline, self.xyz, self.index), [1, 1, 5, 3])
        changed["membership"][2] = 0
        with self.assertRaisesRegex(ValueError, "outside the frozen target stream"):
            verify_arm(changed, self.baseline, self.xyz, self.index)
        changed["membership"][2] = -1
        changed["decoder_eligible"] = np.array([True, True, True, False])
        with self.assertRaises(AssertionError):
            verify_arm(changed, self.baseline, self.xyz, self.index)

    def test_operation_masks_keep_intermediate_and_final_actions_separate(self):
        trace = [{"kind": "split", "nodes": [0, 1]}, {"kind": "discover", "nodes": [1]}]
        nodes, points, counts = operation_masks(trace, self.graph["vertex_node"])
        np.testing.assert_array_equal(nodes, [2, 10])
        np.testing.assert_array_equal(points, [2, 10, 0, 0])
        self.assertEqual(counts, {"merge": 0, "split": 1, "reassign": 0, "discover": 1})

    def test_actor_html_physically_omits_reference_instances(self):
        actor = {"scene": {"v7": {"method": "A0", "views": {"A0": {"regions": []}}}}}
        evaluator = {"scene": {"v7": {**actor["scene"]["v7"], "offline": {"identity": "private-token"}}}}
        with tempfile.TemporaryDirectory() as saved:
            path, offline = html_files(Path(saved), actor, evaluator)
            self.assertNotIn("private-token", path.read_text())
            self.assertIn("private-token", offline.read_text())
            text = re.search(r'<script id="dataset" type="application/json">(.*?)</script>', path.read_text(), re.S)
            self.assertEqual(json.loads(text.group(1)), actor)
            with self.assertRaisesRegex(ValueError, "Reference evidence"):
                html_files(Path(saved), evaluator, evaluator)


if __name__ == "__main__":
    unittest.main()
