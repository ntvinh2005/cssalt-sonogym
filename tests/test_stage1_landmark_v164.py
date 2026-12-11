import itertools
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v164_actor import (
    assembly, conservative, point_labels, point_signature, start_supported,
)
from workflows.multi_anatomy.stage1_landmark_v164_oracle import (
    Choice, budget, catastrophe, frontier, optimum, transitions,
)


class PreservationOracle(unittest.TestCase):
    def test_exact_frontier_against_exhaustive_and_improved_gate(self):
        cases=[[Choice(0,0,0),Choice(1,3,1),Choice(2,12,5)], [Choice(0,0,0),Choice(1,4,2)],
               [Choice(0,0,0),Choice(1,1,0),Choice(2,4,1),Choice(3,0,3)]]
        result=frontier(cases)
        for cap in range(11):
            for minimum in (0,2):
                choices=(x for x in itertools.product(*cases) if sum(c.damaged for c in x)<=cap
                         and sum(c.net>0 for c in x)>=minimum)
                expected=max((sum(c.net for c in x) for x in choices),default=None)
                actual=optimum(result,cap,minimum)
                self.assertEqual(expected,actual["net"] if actual else None)

    def test_no_change_required(self):
        with self.assertRaises(ValueError):
            frontier([[Choice(1,1,0)]])

    def test_integer_budget_and_catastrophe_boundary(self):
        self.assertEqual([budget(30353,x) for x in (0,25,50,100,200,500)],[0,75,151,303,607,1517])
        self.assertTrue(catastrophe(20,19,100))
        self.assertFalse(catastrophe(20,20,100))
        self.assertFalse(catastrophe(19,0,100))

    def test_exact_point_changes(self):
        a,b,r=np.array([2,3,0,3]),np.array([0,3,4,1]),np.array([2,3,4,1])
        got=transitions(b,a,r,np.array([True,True,True,False]))
        self.assertEqual(got,{"gained":1,"damaged":1,"preserved":1,"correct":2,"assigned":2})

    def test_signature_requires_original_index_order(self):
        y=point_labels(np.array([0,-1,1,1]),{1:4})
        np.testing.assert_array_equal(y,[0,0,4,4])
        self.assertNotEqual(point_signature([3,5,8,9],y),point_signature([5,3,8,9],y))

    def test_graph_requires_shared_anchor_across_partition(self):
        p=[[{"translations":[{"passed":[0],"labels":{"1":2}}]},
            {"translations":[{"passed":[0],"labels":{"2":3}}]}]]
        self.assertTrue(start_supported({"anchor_index":0,"labels":{1:2,2:3}},p))
        self.assertFalse(start_supported({"anchor_index":0,"labels":{1:2}},p))
        self.assertFalse(start_supported({"anchor_index":1,"labels":{1:2,2:3}},p))

    def test_fixed_sources_deduplicate_complete_maps_and_skip_reference(self):
        from workflows.multi_anatomy.stage1_landmark_v163_study import H0,H2
        h={"id":0,"labels":{"0":2},"completed":{"0":2},"anchor_index":0,"source":"archive"}
        a={"arms":{H0:{"pool":[h,h]},H2:{"pool":[]},"reference":{"pool":[{**h,"source":"reference"}]}},
           "constrained":{H2:{"solver":{}}},"anchors":[{}]}
        c,x=assembly(a,{"clusters":[{"id":0,"level":2}]},np.array([0,0]),np.array([2,3]))
        self.assertEqual(len(c),1)
        self.assertEqual(len(c[0]["provenance"]),3)
        self.assertEqual(len(x),2)
        self.assertTrue(all(i["family"]=="A1" for i in x))

    def test_conservative_control_uses_measured_only_and_is_deterministic(self):
        b={"identity":0,"comparison":{"anchor_gains":[]},"provenance":[{"family":"A1"}],
           "reassigned":0,"filled":0,"score":1.}
        overwrite={**b,"identity":1,"score":4.,"reassigned":100}
        fill={**b,"identity":2,"score":2.,"filled":8}
        result,log=conservative([b,overwrite,fill],1.,.5,1.,.5,100)
        self.assertEqual(result,2)
        self.assertEqual(log[1]["damage_upper_bound_measured"],100)
        self.assertEqual(conservative([b,overwrite],1.,.5,1.,.5,100)[0],0)
        anchor={**overwrite,"comparison":{"anchor_gains":[1.],"mean_edge_probability_change":0.},
                "provenance":[{"family":"A1"},{"family":"H2"}]}
        self.assertEqual(conservative([b,anchor],1.,.5,1.,.5,100)[0],1)


if __name__=="__main__":
    unittest.main()
