"""Regression tests for semantic and instance refinement on measured nodes."""

import unittest

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v112_graph import build_graph
from workflows.multi_anatomy.stage1_landmark_v112_run import PROTOCOL, qualified, refined


def fixture(parts, origins, edges, q=None):
    n = len(parts)
    e = np.array(edges, dtype=int).reshape(-1, 2)
    probability = np.eye(4)[parts] * .94 + .015 if q is None else np.asarray(q)
    vertex = np.r_[np.repeat(np.arange(n), 6), -1, -1]
    y = np.r_[np.repeat(parts, 6), 3, 0]
    coords = np.arange(len(vertex) * 3, dtype=np.float32).reshape(-1, 3)
    base = dict(xyz_mm=coords, vertex_index=np.arange(len(vertex)), decoder_eligible=vertex >= 0, semantic=y,
                membership=np.r_[np.repeat(origins, 6), -1, -1], probability=np.eye(4)[y] * .94 + .015,
                embedding=coords.copy())
    graph = dict(vertex_node=vertex, node_part=np.array(parts), node_g0=np.array(origins), node_size=np.full(n, 6),
                 edge=e, edge_local=np.ones(len(e), bool), edge_distance=np.ones(len(e)), node_probability=probability)
    return base, graph


class SemanticRefinementTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(PROTOCOL)
        self.partition = self.config["partition"]

    def test_semantic_reassignment_requires_two_supporting_neighbors(self):
        base, graph = fixture([1, 1, 2, 2], [4, 4, 7, 7], [(0, 1), (0, 2), (0, 3), (2, 3)],
            [[.01,.61,.37,.01], [.01,.96,.02,.01], [.01,.01,.97,.01], [.01,.01,.97,.01]])
        affinity = np.array([.30, .98, .98, .99])
        fixed, _ = refined(base, graph, affinity, self.partition)
        changed, actions = refined(base, graph, affinity, self.partition, True)
        self.assertEqual(fixed["semantic"][0], 1)
        self.assertEqual(changed["semantic"][0], 2)
        self.assertEqual(changed["membership"][0], changed["membership"][12])
        self.assertNotEqual(changed["membership"][0], changed["membership"][6])
        self.assertTrue(any(op["kind"] == "semantic_reassignment" and op["gain"] > 0 for op in actions))
        for key in ("xyz_mm","vertex_index","probability","decoder_eligible"):
            np.testing.assert_array_equal(base[key], changed[key])
        np.testing.assert_array_equal(changed["semantic"][-2:], [3, 0])
        np.testing.assert_array_equal(changed["membership"][-2:], [-1, -1])
        affinity[2] = .60
        single, _ = refined(base, graph, affinity, self.partition, True)
        self.assertEqual(single["semantic"][0], 1)

    def test_no_transitive_merge_across_conflicting_boundaries(self):
        base, graph = fixture([1, 1, 1], [2, 3, 4], [(0, 1), (0, 2), (1, 2)])
        value, _ = refined(base, graph, np.array([.99, .01, .97]), self.partition, True)
        self.assertNotEqual(value["membership"][0], value["membership"][12])

    def test_split_removes_contradictory_member_and_preserves_reliable_cluster(self):
        base, graph = fixture([1, 1, 1, 2, 2, 2], [2, 2, 2, 7, 7, -1], [(0, 1), (0, 2), (1, 2), (3, 4)])
        value, actions = refined(base, graph, np.array([.99, .01, .01, .99]), self.partition)
        self.assertEqual(value["membership"][0], value["membership"][6])
        self.assertNotEqual(value["membership"][0], value["membership"][12])
        self.assertTrue(any(op["kind"] == "split" for op in actions))
        np.testing.assert_array_equal(value["membership"][18:30], 7)
        np.testing.assert_array_equal(value["membership"][30:], -1)

    def test_reference_arrays_cannot_affect_graph_and_held_access_fails_closed(self):
        base, _ = fixture([1, 2], [0, 1], [])
        graph = build_graph(base, self.config["graph"])
        altered = build_graph({**base, "truth": np.arange(len(base["semantic"]))}, self.config["graph"])
        for name, value in graph.items():
            np.testing.assert_array_equal(value, altered[name])
        with self.assertRaises(PermissionError):
            qualified(("fake", None, None, None, None, None, None, None), "fresh")


if __name__ == "__main__":
    unittest.main()
