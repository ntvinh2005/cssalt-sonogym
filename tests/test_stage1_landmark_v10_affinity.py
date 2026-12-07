import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v10_affinity import edge_metrics, sample_indices


class AffinitySamplingTests(unittest.TestCase):
    def test_matched_budget_and_hard_draws(self):
        cases = [{
            "target": np.array([0, 0, 0, 1, 1, -1]),
            "source": np.array([1, 1, 2, 1, 1, 0]),
            "hard": np.array([False, False, True, False, True, False]),
            "part": np.zeros(6, dtype=int),
            "edge_group": np.array([0, 0, 1, 2, 2, -1]),
        } for _ in range(3)]
        for arm in ("A2", "A3", "A4"):
            draws = sample_indices(cases, arm, 0, 0, 2048, .65, np.random.default_rng(10))
            self.assertEqual(sum(len(at) for _, at in draws), 2048)
            sampled = np.concatenate([cases[i]["source"][at] for i, at in draws])
            self.assertFalse(np.any(sampled == 0))
            if arm == "A2":
                self.assertFalse(np.any(sampled == 2))
            if arm == "A4":
                self.assertGreaterEqual(np.sum(sampled == 2), round(.65 * 2048))

    def test_ignore_edges_make_no_accuracy_contribution(self):
        case = {"target": np.array([0, 1, -1]), "source": np.array([1, 1, 0]),
                "hard": np.array([True, True, False]), "part": np.array([0, 0, 2])}
        report = edge_metrics([case], [np.array([.25, .75, .95])])
        self.assertEqual(report["TP"]["hard"]["negative_correct"], 1)
        self.assertEqual(report["TP"]["hard"]["positive_correct"], 1)
        self.assertEqual(report["SP"]["full"]["positive"], 0)
        self.assertIsNone(report["SP"]["full"]["average_precision"])
