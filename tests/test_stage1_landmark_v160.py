import itertools
import unittest
import warnings

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v160_graph import (
    alternatives, canonical, energy, integrate_offsets, optimize, oracle_relations,
)


class RelativeGraphTest(unittest.TestCase):
    def test_signed_oracle_keeps_separate_component_origins(self):
        edges = [(1, 2), (2, 3), (1, 3), (3, 4), (5, 6)]
        relations = oracle_relations(edges, {1: 4, 2: 3, 3: 5, 5: 2, 6: 3})
        self.assertEqual(relations, {(1, 2): -1, (2, 3): 2, (1, 3): 1, (5, 6): 1})
        self.assertEqual(integrate_offsets(relations), (((1, 1), (2, 0), (3, 2)), ((5, 0), (6, 1))))
        with self.assertRaisesRegex(ValueError, "cycle"):
            integrate_offsets({**relations, (1, 3): 0})

    def test_milp_matches_exhaustive_search_with_abstention(self):
        penalties = {1: 3., 2: 3., 3: .05}
        offsets = np.arange(5)[None, :]-np.arange(5)[:, None]
        matrices = {}
        for edge, preferred in (((1, 2), 1), ((2, 3), 0), ((1, 3), -3)):
            matrix = np.zeros((6, 6))
            matrix[:5, :5] = abs(offsets-preferred)
            matrices[edge] = matrix
        exhaustive = min(energy({i: x for i, x in zip(penalties, values) if x < 5}, penalties, matrices)
                         for values in itertools.product(range(6), repeat=3))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected")
            labels, result = optimize(penalties, matrices, 2.)
        self.assertTrue(result["certified"])
        self.assertAlmostEqual(result["bound"], exhaustive)
        self.assertAlmostEqual(energy(labels, penalties, matrices), exhaustive)
        self.assertNotIn(3, labels)
        variants = alternatives(labels, penalties, matrices, 6)
        self.assertEqual(variants[0], canonical(labels, matrices))
        self.assertEqual(len(variants), len(set(variants)))
        self.assertLessEqual(len(variants), 6)


if __name__ == "__main__":
    unittest.main()
