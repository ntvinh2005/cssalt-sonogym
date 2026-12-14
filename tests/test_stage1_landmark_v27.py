"""Joint decoding invariants on small known optimization problems."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v27_evaluate import native_success
from workflows.multi_anatomy.stage1_landmark_v27_solver import admissible, solve, structural_ceiling


class JointSearch(unittest.TestCase):
    def test_absolute_unary_removes_relative_gauge(self):
        labels, audit = solve({1:2.}, {}, 2., unary={1:[1.,1.,1.,1.,0.]})
        self.assertEqual(labels,{1:4})
        self.assertTrue(audit["certified"])

    def test_structural_exclusion_removes_uniform_translations(self):
        edge = np.ones((6,6))
        for i in range(4):
            edge[i,i+1] = 0.
        labels, audit = solve({1:4.,2:4.}, {(1,2):edge}, 2.,
                              unary={1:[0.]*5,2:[0.]*5}, excluded=[{1:0,2:1}], minimum_assigned=2)
        self.assertTrue(audit["certified"])
        self.assertNotEqual(labels[2]-labels[1],1)

    def test_precedence_oracle_reports_exact_conflict(self):
        labels, audit = structural_ceiling({4:{},5:{}},
                                          {4:np.array([0,5,0,0,0,0]),5:np.array([0,0,0,0,0,7])},
                                          [(4,5)],2.)
        self.assertTrue(admissible(labels,[(4,5)]))
        self.assertEqual(audit["value"],-7.)
        self.assertEqual(audit["dominant_order_conflicts"],[(4,5,1,5)])

    def test_strict_ninety_uses_integer_counts(self):
        self.assertFalse(native_success(90,100))
        self.assertTrue(native_success(91,100))
        self.assertFalse(native_success(8995,10000))


if __name__=="__main__":
    unittest.main()
