"""Numerical and provenance guardrails for V20 fixed-pool selection."""

import inspect
import unittest

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy import stage1_landmark_v20 as actor
from workflows.multi_anatomy.stage1_landmark_v20_factors import (
    AssignmentEvidence, N_ARMS, quality_weights, selective_cost, support_partition,
)


CFG = read_json(actor.PROTOCOL)


def example(anchors=(), with_edges=True):
    nodes = {0: {"track": "TP-A", "s_common": 0., "median": [0, 5, 0], "point_count": 5},
             1: {"track": "SP", "s_common": 20., "median": [20, 0, 0], "point_count": 7},
             2: {"track": "SAP-B", "s_common": 19., "median": [19, -5, 0], "point_count": 9},
             3: {"track": "TP-B", "s_common": 42., "median": [42, -5, 0], "point_count": 11}}
    p = np.array([.005, .005, .01, .85, .1, .01, .01, .005, .005])
    edges = [{"nodes": [0, 1], "probabilities": p, "legacy_weight": 1.0},
             {"nodes": [0, 2], "probabilities": p, "legacy_weight": 1.0}] if with_edges else []
    return AssignmentEvidence(nodes, edges, {"prior": {"spacing": 20, "gap": 10, "gap_sd": 4}}, anchors, CFG)


class AssignmentTest(unittest.TestCase):
    def test_uniform_shift_cancels_relative_and_group(self):
        f = example()
        a, b = {0: 4, 1: 3, 2: 3}, {0: 5, 1: 4, 2: 4}
        m = f.matched(a, b)
        self.assertAlmostEqual(m["advantage"], 0.0)
        self.assertAlmostEqual(f.node(0, a, f.regions(a))["q"][3],
                               f.node(0, b, f.regions(b))["q"][4])

    def test_unavailable_anchor_and_edge_are_neutral(self):
        f = example(with_edges=False)
        self.assertIsNone(f.matched({0: 3}, {0: 5})["advantage"])
        self.assertIsNone(f.matched({0: 3, 1: 2}, {0: 3})["advantage"])
        e = f.node(0, {}, f.regions({}))
        np.testing.assert_array_equal(e["q"], np.zeros(5))
        np.testing.assert_array_equal(selective_cost(e["q"], .08), np.zeros(6))

    def test_selective_cost_and_fixed_normalization(self):
        f = example()
        state = {0: 4, 1: 3, 2: 3}
        weights = {i: dict.fromkeys(N_ARMS, .9) for i in f.nodes}
        score, profile, cost = f.score(state, weights)
        self.assertAlmostEqual(score["N1"], .9*sum(cost[i][state.get(i, 0)] for i in f.nodes)/len(f.nodes))
        self.assertEqual(np.argmax(profile[0]["q"])+1, 4)
        self.assertLess(cost[0][4], cost[0][0])
        self.assertGreater(cost[0][1], cost[0][0])

    def test_common_support_ignores_added_nodes(self):
        f = example()
        x, y = {0: 3, 1: 3}, {0: 4, 1: 3, 2: 3, 3: 2}
        self.assertEqual(f.matched(x, y), f.matched(x, {0: 4, 1: 3}))
        self.assertGreater(f.matched(x, y)["advantage"], 0)
        self.assertAlmostEqual(f.matched(y, x)["advantage"], -f.matched(x, y)["advantage"])
        support = support_partition({0: 4, 1: 3, 3: 1}, {0: 4, 1: 2, 2: 3}, f.nodes)
        self.assertEqual(support["added"]["points"], 9)
        self.assertEqual(support["removed"]["points"], 11)
        self.assertEqual(support["reassigned"]["points"], 7)

    def test_structure_budget_is_bounded_and_no_prior_is_invented(self):
        row = dict.fromkeys(("geometry", "acoustic", "acquisition", "semantic", "instance", "neural"), .8)
        w = quality_weights(row, CFG)
        self.assertAlmostEqual(w["N0"], w["N5"])
        self.assertTrue(all(.75 <= x <= 1 for x in w.values()))
        self.assertTrue(np.all(selective_cost(np.ones(5) * .2, .08) == 0))

    def test_group_uses_other_families(self):
        f = example()
        a = {0: 4, 1: 4, 2: 4}
        b = {0: 5, 1: 4, 2: 4}
        x, y = (f.node(0, c, f.regions(c)) for c in (a, b))
        np.testing.assert_array_equal(x["group"], y["group"])

    def test_actor_never_opens_evaluator_locations(self):
        fn = inspect.getsource(actor.run_case)
        self.assertNotIn('"evaluator"', fn)
        self.assertNotIn('"evaluation"', fn)
        self.assertNotIn("reference_level", fn)
