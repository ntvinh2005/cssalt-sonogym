"""Regression tests for historical ordering, support, and anchor hazards."""

import unittest

import numpy as np

from archives import score
from grouping import anonymous_chain, explicit_e2, number_chain


def node(identifier, center, part, side=None):
    return {"id": identifier, "s_common": center, "part": part, "side": side, "reliability": 1.0}


class StructuralTests(unittest.TestCase):
    def test_fragment_count_does_not_consume_ordinal_slots(self):
        nodes = [
            node(0, 20.0, 0, "L"), node(1, 20.2, 0, "L"), node(2, 21.0, 0, "R"),
            node(3, 20.3, 1, "L"), node(4, 20.5, 1, "R"), node(5, 21.1, 2),
            node(6, 60.0, 0, "L"), node(7, 60.1, 0, "R"), node(8, 60.6, 2),
        ]
        chain = anonymous_chain(nodes, 20.0, {})
        self.assertEqual([slot for slot, _ in chain], [0, 2])
        self.assertEqual(set(chain[0][1].nodes), set(range(6)))
        self.assertEqual(set(chain[1][1].nodes), {6, 7, 8})
        prior = {"prior": {"gap": 20.0, "spacing": 20.0, "gap_sd": 3.0}}
        claim, reason = number_chain(chain, {"valid": True, "s": 0, "uncertainty_mm": 4}, prior,
                                     anchor_limit=3.0, anchor_margin=0.5)
        self.assertEqual(reason, "numbered")
        self.assertEqual({claim[k] for k in range(6)}, {5})
        self.assertEqual({claim[k] for k in (6, 7, 8)}, {3})
        self.assertEqual(number_chain(chain, {"valid": False}, prior, anchor_limit=3, anchor_margin=0.5)[0], {})

    def test_missing_e2_is_not_an_uncertain_observation(self):
        evidence = explicit_e2({"edges": [(1, 2)], "probabilities": {"E2_only": [[0, 0, 0, 0, 0.5]]}})
        self.assertEqual(evidence, {(1, 2): 0.5})
        self.assertIsNone(evidence.get((2, 3)))

    def test_fixed_domain_missing_never_scores_and_sp_is_midline(self):
        pred = {"part": np.array([2, 3]), "side": np.array([0, -1])}
        ref = {"part": np.array([2, 3, 2]), "owner": np.array([5, 0, 5]), "side": np.array([2, -1, 2])}
        seen, _, correct = score(pred, np.array([5, 1]), np.array([0, 1, -1]), ref)
        np.testing.assert_array_equal(seen, np.array([True, True, False]))
        np.testing.assert_array_equal(correct, np.array([True, True, False]))


if __name__ == "__main__":
    unittest.main()
