import itertools
import unittest
import warnings

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v160_graph import (
    UNRESOLVED, canonical, energy, optimize,
)
from workflows.multi_anatomy.stage1_landmark_v162_decode import ordered
from workflows.multi_anatomy.stage1_landmark_v163_reproduce import inversion_pairs
from workflows.multi_anatomy.stage1_landmark_v163_solver import branch_paths, constrained


def row(s, track="TP"):
    return {"s_common":s,"track":track,"reliability":.9}


def probabilities(offsets):
    result = np.full((len(offsets),9),.01)
    for k,offset in enumerate(offsets):
        result[k,offset+4] = .92
    return result


def solve(penalties,matrices,seconds=10,**kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=RuntimeWarning)
        return optimize(penalties,matrices,seconds,**kwargs)


class ConstrainedOrder(unittest.TestCase):
    plan = {"probability_floor":.001,"ordering_cost":.5,"unresolved_cost":3.,
            "cap_relative":24,"solve_seconds_per_arm":10}

    def test_coordinate_direction_and_nonadjacent_order(self):
        rows = {0:row(0),1:row(2,None),2:row(10)}
        graph = [(0,1),(1,2)]
        self.assertEqual(inversion_pairs(rows,10),[(0,2)])
        self.assertEqual(branch_paths({0:0,1:1,2:2},graph,[(0,2)]),{(0,1,2)})
        self.assertFalse(branch_paths({0:0,2:2},graph,[(0,2)]))
        self.assertTrue(ordered(canonical({0:4,1:1,2:1},graph),rows,10))
        self.assertTrue(ordered(canonical({0:2,2:4},graph),rows,10))

    def test_equal_slots_and_missing_levels(self):
        rows = {0:row(0),1:row(10),2:row(20)}
        graph = [(0,1),(1,2)]
        groups, info = constrained(rows,graph,probabilities([0,-3]),10,self.plan,())
        self.assertTrue(info["certified"])
        self.assertEqual(dict(groups[0][0]),{0:3,1:3,2:0})

    def test_alternate_path_can_expose_inversion(self):
        rows = {0:row(0),1:row(0,None),2:row(0,None),3:row(10)}
        graph = [(0,1),(0,2),(1,3),(2,3)]
        groups, info = constrained(rows,graph,probabilities([2,2,2,2]),
                                   10,{**self.plan,"unresolved_cost":.7},())
        self.assertTrue(info["certified"])
        self.assertTrue(all(ordered(g,rows,10) for g in groups))
        self.assertEqual(branch_paths({0:0,2:2,3:4},graph,[(0,3)]),{(0,2,3)})

    def test_compare_with_exhaustive_states_and_edge_removals(self):
        rows = {0:row(0),1:row(4,None),2:row(10)}
        edges = [(0,1),(1,2)]
        p = probabilities([2,2])
        for off in (None,1.5):
            with self.subTest(deactivation=off):
                groups, info = constrained(rows,edges,p,10,self.plan,(),deactivate=off)
                from workflows.multi_anatomy.stage1_landmark_v160_graph import costs
                weights = {}
                penalty,matrices = costs(rows,edges,p,10,self.plan,weights=weights)
                best = np.inf
                for slots in itertools.product(range(6),repeat=3):
                    labels = {i:r for i,r in enumerate(slots) if r!=UNRESOLVED}
                    off_edges = [e for e in edges if set(e)<=labels.keys()] if off else []
                    for mask in itertools.product((0,1),repeat=len(off_edges)):
                        removed = {e for e,drop in zip(off_edges,mask,strict=True) if drop}
                        active = [e for e in edges if e not in removed]
                        if not ordered(canonical(labels,active),rows,10):
                            continue
                        val = energy(labels,penalty,{e:matrices[e] for e in active})
                        val += sum(off*weights[e]*(.5+.5*.92) for e in removed)
                        best = min(best,val)
                self.assertTrue(info["certified"])
                self.assertAlmostEqual(info["bound"],best,places=6)
                self.assertAlmostEqual(info["value"],best,places=6)
                self.assertTrue(all(ordered(g,rows,10) for g in groups))

    def test_nonseeded_path_is_added_after_first_path_breaks(self):
        rows = {0:row(0),1:row(4,None),2:row(4,None),3:row(10)}
        graph = [(0,1),(0,2),(1,3),(2,3)]
        used = []

        def iteration(*args, paths, **kwargs):
            used.append(paths)
            r = {"incumbent":True,"value":1.,"bound":1.,"status":0,"seconds":0}
            if len(used)==1:
                return {0:0,2:2,3:4},r
            return {0:2,2:0,3:0},r

        groups, info = constrained(rows,graph,probabilities([2]*4),10,self.plan,(),solve=iteration)
        self.assertEqual(used,[[(0,1,3)],[(0,1,3),(0,2,3)]])
        self.assertTrue(info["incumbent_admissible"])
        self.assertEqual(info["added_paths"],1)
        self.assertTrue(all(ordered(g,rows,10) for g in groups))

    def test_consistent_edges_are_not_removed(self):
        rows = {0:row(0),1:row(10),2:row(20)}
        graph = [(0,1),(1,2)]
        _, info = constrained(rows,graph,probabilities([-1,-1]),10,self.plan,(),deactivate=1.5)
        self.assertEqual(info["removed_edges"],[])
        self.assertEqual(info["active_edges"],graph)

    def test_empty_incumbent_falls_back_and_cannot_certify(self):
        groups = (((0,1),(1,0)),)
        timeout = {"incumbent":False,"value":None,"bound":.4,"status":1,"seconds":0}
        out, info = constrained({0:row(0),1:row(10)},[(0,1)],probabilities([-1]),10,
                                self.plan,groups,[(0,1)],solve=lambda *a,**k: ({},timeout))
        self.assertEqual(out,[groups])
        self.assertFalse(info["certified"])
        self.assertEqual(info["decoder"],"confidence forest")
        self.assertIsNone(info["gap"])

    def test_finite_bound_does_not_certify_inexact_feasible_solution(self):
        feasible = {"incumbent":True,"value":1.5,"bound":1.,"status":1,"seconds":0}
        _, info = constrained({0:row(0),1:row(10)},[(0,1)],probabilities([-1]),10,
                              self.plan,(),solve=lambda *a,**k: ({0:1,1:0},feasible))
        self.assertTrue(info["incumbent_admissible"])
        self.assertFalse(info["certified"])
        self.assertAlmostEqual(info["gap"],1/3)


if __name__=="__main__":
    unittest.main()
