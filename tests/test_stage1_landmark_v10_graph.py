import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v10_graph import FEATURE_NAMES, build_graph
from workflows.multi_anatomy.stage1_landmark_v10_supervise import supervise


def _actor(xyz, part, membership, eligible=None):
    part = np.asarray(part)
    xyz = np.asarray(xyz, dtype=np.float32)
    return {
        "xyz_mm": xyz, "vertex_index": np.arange(len(xyz)), "semantic": part,
        "membership": np.asarray(membership), "decoder_eligible": part < 3 if eligible is None else eligible,
        "decoder_probability": np.eye(4)[part], "embedding": xyz / 24,
    }


class AnatomicalGraphTests(unittest.TestCase):
    def test_reference_isolation_and_exact_measured_vertex_conservation(self):
        actor = _actor([[0, 0, 0], [1, 0, 0], [3, 0, 0], [1, 0, 0]], [0, 0, 0, 3], [8, 8, -1, -1])
        graph = build_graph(actor, {})
        changed = build_graph({**actor, "truth": np.full(4, 123), "owner_level": np.full(4, 999)}, {})
        for name, value in graph.items():
            np.testing.assert_array_equal(value, changed[name])
        np.testing.assert_array_equal(graph["xyz_mm"], actor["xyz_mm"])
        np.testing.assert_array_equal(graph["vertex_index"], actor["vertex_index"])
        np.testing.assert_array_equal(graph["vertex_node"], [0, 0, 1, -1])
        self.assertEqual(graph["node_size"].sum(), 3)
        self.assertEqual(graph["node_g0"].tolist(), [8, -1])
        self.assertEqual(graph["features"].shape, (1, len(FEATURE_NAMES)))

    def test_compatible_candidates_include_disconnected_g0_fragments(self):
        actor = _actor([[0, 0, 0], [18, 0, 0], [23.5, 0, 0], [18, 0.5, 0]], [1, 1, 1, 2], [9, 2, -1, 6])
        graph = build_graph(actor, {})
        self.assertIn([0, 1], graph["edge"].tolist())
        self.assertFalse(graph["edge_local"][graph["edge"].tolist().index([0, 1])])
        self.assertTrue(np.all(graph["node_part"][graph["edge"][:, 0]] == graph["node_part"][graph["edge"][:, 1]]))

    def test_anonymous_g0_permutation_leaves_graph_features_unchanged(self):
        actor = _actor([[0, 0, 0], [1, 0, 0], [3, 0, 0], [9, 0, 0]], [1, 1, 1, 1], [8, 6, 8, -1])
        first = build_graph(actor, {})
        remapped = build_graph({**actor, "membership": np.array([29, 81, 29, -1])}, {})
        for name in first.keys() - {"node_g0"}:
            np.testing.assert_array_equal(first[name], remapped[name])

    def test_mixed_superpoints_and_unknown_labels_remain_ignored(self):
        actor = _actor([[0, 0, 0], [1, 0, 0], [4, 0, 0], [7, 0, 0], [16, 0, 0]], [0] * 5, [9, 9, 9, -1, 7])
        graph = build_graph(actor, {})
        scene = {"xyz": actor["xyz_mm"], "vertex_index": actor["vertex_index"], "truth": np.array([0, 1, 0, -1, 0]),
                 "references": [
                     {"identity": "L4_TP_L", "part": 0, "vertices": np.array([0, 2, 4]), "eligible": False},
                     {"identity": "L4_TP_R", "part": 0, "vertices": np.array([1]), "eligible": False},
                 ]}
        result = supervise(graph, scene, np.array([4, 4, 4, -1, 4]))
        self.assertEqual(result["audit"]["by_part"]["TP"]["mixed_identity_nodes"], 1)
        self.assertEqual(result["audit"]["by_part"]["TP"]["hard_reasons"]["disconnected_positive"]["groups"], 1)
        for i, edge in enumerate(graph["edge"]):
            if 0 in edge or 2 in edge:
                self.assertEqual(result["target"][i], -1)

    def test_reliable_ownership_adds_only_cross_owner_negatives(self):
        actor = _actor([[0, 0, 0], [5, 0, 0], [10, 0, 0], [17, 0, 0]], [0] * 4, [9, 9, 9, 7])
        graph = build_graph(actor, {})
        scene = {"xyz": actor["xyz_mm"], "vertex_index": actor["vertex_index"],
                 "truth": np.full(4, -1, int), "references": []}
        result = supervise(graph, scene, np.array([4, 5, 4, -1]))
        values = dict(zip(map(tuple, graph["edge"]), zip(result["target"], result["source"])))
        self.assertEqual(values[(0, 1)], (0, 2))
        self.assertEqual(values[(0, 2)], (-1, 0))
        self.assertEqual(values[(2, 3)], (-1, 0))
        self.assertTrue(np.all(result["target"] != 1))

    def test_no_target_nodes_preserves_empty_sparse_fields(self):
        actor = _actor([[0, 0, 0]], [3], [-1])
        graph = build_graph(actor, {})
        self.assertEqual(graph["edge"].shape, (0, 2))
        self.assertEqual(graph["features"].shape, (0, len(FEATURE_NAMES)))
        self.assertEqual(graph["vertex_node"][0], -1)
