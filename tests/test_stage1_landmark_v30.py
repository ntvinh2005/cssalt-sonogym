"""Verify side immutability and evaluator-only geometry diagnostics."""

import inspect
import unittest

import numpy as np

from workflows.multi_anatomy import stage1_landmark_v30 as actor
from workflows.multi_anatomy.stage1_landmark_v30_graph import offset, qualified_nodes, revised_nodes, score
from workflows.multi_anatomy.stage1_landmark_v30_oracles import legal_shift


class SideRecoveryTests(unittest.TestCase):
    def test_fill_changes_only_unresolved_lateral_side(self):
        p=np.array([0,1,1,0,2,3,4])
        geo=np.array([-1,1,-1,0,2,-1,-1])
        previous=np.array([0,0,1,1,-1,1,1])
        np.testing.assert_array_equal(actor.fill_only(p,geo,previous),[0,1,1,0,2,-1,-1])
        np.testing.assert_array_equal(geo,[-1,1,-1,0,2,-1,-1])

    def test_neighbor_support_rejects_conflict(self):
        p=np.zeros(8,int)
        geo=np.array([1,1,1,-1,0,-1,-1,-1])
        old=np.array([1,1,1,1,0,0,1,1])
        xyz=np.array([[0,4,0],[0,3,0],[0,2,0],[0,3,0],[20,-3,0],[0,3,0],[0,3,0],[0,-3,0]])
        member=np.array([1,1,1,1,1,1,-1,1])
        cfg={"neighbor_mm":6,"minimum_neighbors":3,"minimum_signed_mm":1,"nearest_support_limit_mm":30}
        range_=np.array([1,1,1,1,1,1,1,35])
        result=actor.supported_fallback(p,geo,old,xyz,range_,member,cfg)
        np.testing.assert_array_equal(result,[1,1,1,1,0,-1,-1,-1])

    def test_actor_has_no_evaluator_import(self):
        content=inspect.getsource(actor)
        self.assertNotIn("stage1_landmark_v30_evaluate",content)
        self.assertNotIn("qualified_nodes",content)
        self.assertNotIn('v17/"evaluation"',content)


class GeometryEvidenceTests(unittest.TestCase):
    def test_cranial_increase_means_smaller_level(self):
        node={3:{"s_common":10},7:{"s_common":35}}
        self.assertEqual(offset(node,(3,7),25),-1)
        self.assertEqual(offset(node,(7,3),25),1)

    def test_mixed_side_stays_unresolved_in_geometric_and_perfect_branch(self):
        rows={4:{"id":4,"part":0,"vertices":list(range(12))}}
        l=np.full(12,5)
        s=np.r_[np.zeros(11,int),1]
        pred=revised_nodes(rows,s,None,{},{"side_consensus":.75})
        self.assertIsNone(pred[4]["track"])
        own,side=qualified_nodes({"nodes":list(rows.values())},np.zeros(12,int),l,s,
                                  {"minimum_cluster_vertices":6,"minimum_owner_purity":.8})
        self.assertEqual(own,{4:5})
        self.assertEqual(side,{})

    def test_matched_graph_denominator_survives_edge_omission(self):
        view={"edges":[[0,1]],"offsets":[-1],"original_edge_offsets":[-1,0],
              "tracks":{"0":"SP","1":"SP","2":"SP"}}
        result=score(view,{0:5,1:4,2:5},[[0,1],[0,2]],{})
        self.assertEqual(result["qualified_edges"],1)
        self.assertEqual(result["original_pair_count"],2)
        self.assertEqual(result["original_pair_signed_correct"],2)
        self.assertEqual(result["same_slots"],1)
        self.assertEqual(result["same_correct"],0)

    def test_single_witness_translates_without_changing_relations(self):
        original={1:4,2:3,3:2}
        self.assertEqual(legal_shift(original,1,5,[(1,2),(2,3)]),{1:5,2:4,3:3})
        self.assertIsNone(legal_shift(original,4,5,[]))
        self.assertIsNone(legal_shift(original,3,5,[]))
        self.assertIsNone(legal_shift(original,1,5,[(3,2)]))


if __name__=="__main__":
    unittest.main()
