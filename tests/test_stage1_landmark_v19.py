"""Regression coverage for V19 pooling, energy and evaluator isolation."""

import itertools
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v19 import conservative, fragments
from workflows.multi_anatomy.stage1_landmark_v19_evaluate import oracle
from workflows.multi_anatomy.stage1_landmark_v19_factors import Factors, anchors_for_scene, disagreement


PLAN = {"node_modulation": .25, "relationship_modulation": .2,
        "group_scale_spacing": .35, "group_minimum_families": 3, "group_sequence_weight": .25,
        "group_weight": .2, "anchor_weight": .2, "anchor_dedup_mm": 2.,
        "anchor_uncertainty_fraction": .5, "factor_perturbation": .2,
        "replacement_margin": .02, "tie_tolerance": 1e-9, "minimum_ranking_support_ratio": .98,
        "gate": {"catastrophic_lumbar_accuracy": .2, "minimum_improved_d28_anatomies": 2}}
LEGACY = {"probability_floor": .001, "unresolved_cost": 3., "ordering_cost": .5}


def simple_graph():
    nodes = {i: {"track": part, "s_common": s, "reliability": .8}
             for i, (part, s) in enumerate((("TP-A", 0.), ("SAP-B", 5.), ("SP", 6.), ("TP-A", 19.)))}
    evidence = {i: {"reliability": .75, "center_uncertainty_mm": i} for i in nodes}
    prior = {"prior": {"spacing": 15, "gap": 10, "gap_sd": 4}}
    anchor = {"valid": True, "anchor_xyz": [-15, 0, 0], "s": -15,
              "edge_vertices": 12, "uncertainty_mm": 3}
    p = np.asarray([[.005, .005, .01, .4, .5, .04, .03, .005, .005]] * 3)
    return Factors(nodes, [(0, 1), (1, 2), (0, 3)], p, prior, [anchor], 4, LEGACY, PLAN, evidence)


class TestFactors(unittest.TestCase):
    def test_shift_cancels_relative_evidence_and_assigned_unary(self):
        f = simple_graph()
        a, b = ({0: 4, 1: 4, 2: 4, 3: 3}, {0: 5, 1: 5, 2: 5, 3: 4})
        u, v = [f.score(r) for r in (a, b)]
        for k in ("F1", "F2", "F2-edge", "F3", "node", "edge", "order", "group"):
            self.assertAlmostEqual(u[k], v[k])
        self.assertNotEqual(u["anchor"], v["anchor"])
        self.assertEqual(u["node"], 0)
        self.assertGreater(f.score({})["node"], 0)
        self.assertLess(u["order"], f.score({0: 1, 3: 2})["order"])

    def test_group_requires_independent_families_and_missing_is_possible(self):
        f = simple_graph()
        self.assertEqual(f.score({0: 2, 1: 2, 3: 2})["group"], 0)
        self.assertGreater(f.score({0: 2, 1: 2, 2: 2})["group"], 0)

    def test_dedup_and_partition(self):
        a = {"valid": True, "anchor_xyz": [0, 0, 0], "edge_vertices": 3}
        b = {"valid": True, "anchor_xyz": [1, 0, 0], "edge_vertices": 5}
        c = {"valid": True, "anchor_xyz": [5, 0, 0]}
        self.assertEqual(anchors_for_scene([a, b, c], 2), [1, 2])
        self.assertEqual(list(fragments([[0, 0, 0], [2, 0, 0], [6, 0, 0]], 2)), [0, 0, 1])

    def test_disagreement_cancels_constants_and_exact_fallback(self):
        f = simple_graph()
        a, b = ({0: 4, 1: 4, 2: 4, 3: 3}, {0: 5, 1: 5, 2: 5, 3: 4})
        comparison = disagreement(a, b, f)
        self.assertEqual(comparison["incident_edges"], [])
        self.assertAlmostEqual(comparison["delta"]["F4"], comparison["delta"]["anchor"])
        records = {i: {**f.score(r), "assigned": len(r)} for i, r in enumerate((a, b))}
        self.assertEqual(conservative(0, [1, 0], records, PLAN)["selected"], 0)


class TestOracle(unittest.TestCase):
    @staticmethod
    def sample(full, lumbar, dmg1, dmg2):
        return {"full": full, "lumbar": lumbar, "native": lumbar, "vs_same": {
            "full": {"gained": 0, "damaged": dmg1, "preserved": 499 - dmg1},
            "lumbar": {"gained": 0, "damaged": dmg2, "preserved": 299 - dmg2}}}

    def test_oracle_joint_integer_constraints_against_exhaustive(self):
        rows = []
        for i in range(2):
            records = {"0": self.sample(499, 299, 0, 0),
                       "1": self.sample(501, 305, 0, 4 - i),
                       "2": self.sample(509, 304, 3, 2),
                       "3": self.sample(10000, 59, 0, 0)}
            rows.append({"sid": str(i), "cohort": "D28", "denominators": {"full": 1000, "lumbar": 300},
                         "baseline": {"vs_same": {"full": 499, "lumbar": 299}}, "candidate_metrics": records})
        result = oracle(rows, ["vs_same"], 100, PLAN, "lumbar")
        candidates = []
        for both in itertools.product(*(r["candidate_metrics"].values() for r in rows)):
            if (all(r["lumbar"] >= 60 for r in both) and
                    sum(r["vs_same"]["full"]["damaged"] for r in both) <= 9 and
                    sum(r["vs_same"]["lumbar"]["damaged"] for r in both) <= 5):
                candidates.append(tuple(sum(r[k] for r in both) for k in ("lumbar", "full")))
        self.assertEqual(result["status"], "optimal")
        self.assertEqual((result["lumbar"], result["full"]), max(candidates))
        self.assertEqual(result["budgets"]["vs_same"]["lumbar"]["limit"], 5)
