import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v10_partition import initial_partition, log_odds, refine


def graph(groups, edges, *, parts=None, local=None, points_per_node=6):
    count = len(groups)
    node = np.repeat(np.arange(count), points_per_node)
    node = np.r_[node, -1]
    return {
        "xyz_mm": np.arange(3 * len(node)).reshape(-1, 3).astype(np.float64) / 100,
        "vertex_node": node,
        "node_xyz": np.zeros((count, 3)),
        "node_size": np.full(count, points_per_node),
        "node_part": np.zeros(count, dtype=int) if parts is None else np.asarray(parts),
        "node_g0": np.asarray(groups),
        "edge": np.asarray(edges, dtype=int).reshape((-1, 2)),
        "edge_local": np.ones(len(edges), dtype=bool) if local is None else np.asarray(local),
    }


class PartitionTests(unittest.TestCase):
    def solve(self, measured, probability, **cfg):
        before = {name: array.copy() for name, array in measured.items()}
        membership, actions = refine(measured, probability, {"partition": cfg})
        self.assertEqual(len(membership), len(measured["xyz_mm"]))
        self.assertEqual(int(membership[-1]), -1)
        for name, values in before.items():
            np.testing.assert_array_equal(values, measured[name])
        self.verify_cost(measured, probability, actions)
        return membership, actions

    def verify_cost(self, measured, probability, actions):
        left, right = measured["edge"].T
        weight = log_odds(probability)
        partition = initial_partition(measured["node_part"], measured["node_g0"])
        for action in actions:
            if action["kind"] == "discover":
                self.assertEqual(action["gain"], 0.)
                continue
            old = weight[partition[left] == partition[right]].sum()
            next_id = partition.max() + 1
            for k, member in enumerate(action["after"]):
                partition[member] = next_id + k
            new = weight[partition[left] == partition[right]].sum()
            self.assertGreater(action["gain"], 0.)
            self.assertAlmostEqual(new - old, action["gain"])

    def test_strong_negative_prevents_transitive_merge(self):
        measured = graph([101, 202, 303], [(0, 1), (1, 2), (0, 2)])
        output, actions = self.solve(measured, [.90, .82, .02])
        self.assertEqual(int(output[0]), int(output[6]))
        self.assertNotEqual(int(output[0]), int(output[12]))
        self.assertEqual([event["kind"] for event in actions], ["merge"])

    def test_split_a_mixed_initial_cluster(self):
        measured = graph([6, 6, 6, 6], [(0, 1), (2, 3), (0, 2), (0, 3), (1, 2), (1, 3)])
        output, actions = self.solve(measured, [.99, .99, .02, .08, .06, .04])
        vertices = output[:-1].reshape(-1, 6)[:, 0]
        np.testing.assert_array_equal(vertices, [0, 0, 1, 1])
        self.assertEqual([event["kind"] for event in actions], ["split"])

    def test_merge_disconnected_fragments_and_preserve_unknown_one(self):
        measured = graph([101, 102, -1], [(0, 1)], local=[False])
        output, actions = self.solve(measured, [.92])
        self.assertEqual(int(output[0]), int(output[6]))
        self.assertEqual(int(output[12]), -1)
        self.assertEqual([event["kind"] for event in actions], ["merge"])

    def test_find_supported_instance_among_unassigned_nodes(self):
        measured = graph([-1, -1, -1], [(0, 1), (1, 2)])
        output, actions = self.solve(measured, [.85, .5])
        self.assertEqual(int(output[0]), int(output[6]))
        self.assertGreaterEqual(int(output[0]), 0)
        self.assertEqual(int(output[12]), -1)
        self.assertEqual([event["kind"] for event in actions], ["merge", "discover"])
        output, actions = self.solve(measured, [.85, .5], minimum_vertices=16)
        np.testing.assert_array_equal(output, -1)
        self.assertEqual([event["kind"] for event in actions], ["merge"])

    def test_reassign_with_negative_cross_edge_blocking_whole_merge(self):
        measured = graph([4, 4, 8, 8], [(0, 1), (0, 2), (1, 2), (2, 3)])
        output, actions = self.solve(measured, [.07, .95, .01, .98], split_passes=0)
        vertices = output[:-1].reshape(-1, 6)[:, 0]
        np.testing.assert_array_equal(vertices, [0, 1, 0, 0])
        self.assertEqual([event["kind"] for event in actions], ["reassign"])
        self.assertEqual(actions[0]["nodes"], [0])

    def test_cluster_id_permutation_and_ambiguity(self):
        measured = graph([7, 7, 22, 22, -1], [(0, 1), (1, 2), (2, 3), (3, 4)])
        scores = [.95, .5, .95, .5]
        original, provenance = self.solve(measured, scores)
        measured["node_g0"] = np.array([891, 891, 0, 0, -1])
        permuted, other_provenance = self.solve(measured, scores)
        np.testing.assert_array_equal(permuted, original)
        self.assertEqual(provenance, other_provenance)
        self.assertFalse(provenance)
        self.assertEqual(int(original[24]), -1)

    def test_class_boundaries_remain_excluded(self):
        measured = graph([0, 0], [(0, 1)], parts=[0, 1])
        with self.assertRaisesRegex(ValueError, "same-class"):
            refine(measured, [.99], {})

    def test_isolated_nodes_preserve_only_old_memberships(self):
        measured = graph([7, -1, 9], [])
        output, actions = self.solve(measured, [])
        np.testing.assert_array_equal(output[:-1].reshape(-1, 6)[:, 0], [0, -1, 1])
        self.assertFalse(actions)


if __name__ == "__main__":
    unittest.main()
