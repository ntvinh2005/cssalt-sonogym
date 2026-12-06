"""Exercise measured-scale TP, SAP and SP split and merge behavior."""

from pathlib import Path
import unittest

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v7_study import PROTOCOL
from workflows.multi_anatomy.stage1_landmark_v8 import (
    cluster_arms, compatible_side, complete_link, cut_proposal,
)
from workflows.multi_anatomy.stage1_landmark_v8_evaluation import evaluate, oracle
from workflows.multi_anatomy.stage1_landmark_v8_geometry import local_surface

CFG = read_json(Path("experiments/multi_anatomy/stage1_model_b_v8/clustering.json"))
EVAL = read_json(Path("experiments/multi_anatomy/stage1_model_b_v8/evaluation.json"))
V7 = read_json(PROTOCOL)
LINE={"y":0.,"s":0.,"slope":0.,"mad_mm":0.,"supports":[(0.,0.),(32.,0.),(64.,0.)]}


def patch(x,y,z,length=12.,width=8.):
    u,v=np.meshgrid(np.arange(-length/2,length/2+.1,1.5),
                    np.arange(-width/2,width/2+.1,1.5))
    u,v=u.ravel(),v.ravel()
    return np.column_stack([x+u,y+v,z+.039*u+.035*v+.008*v*v])


def cluster(k,side,i,ids):
    return {"part":k,"side":side,"vertices":np.asarray(ids,int),"sources":[i],
            "events":[],"alternatives":[]}


def fragments(clouds,k,side):
    x=np.vstack(clouds)
    p=np.tile(np.eye(4)[k],(len(x),1))
    parts=[]
    start=0
    for i,s in enumerate(clouds):
        parts.append(cluster(k,side,i,np.arange(start,start+len(s))))
        start+=len(s)
    return x,p,parts


def bridged(count):
    pieces=[]
    for i in range(count):
        pieces.append(patch(i*20,20+2*(i%2),3*(i%2),14,10))
        if i<count-1:
            pieces.append(np.array([[i*20+8.6,20.8,1.2],[i*20+11.2,21.1,1.6]]))
    return np.vstack(pieces)


class ClusteringTests(unittest.TestCase):
    def test_disconnected_tp_is_merged_without_new_vertices(self):
        x,p,q=fragments([patch(0,14,0,10,6),patch(3,24.2,.25,10,6)],0,1)
        result=cluster_arms(x,p,q,LINE,CFG,V7)["C2"]
        self.assertEqual(len(result),1)
        np.testing.assert_array_equal(result[0]["vertices"],np.arange(len(x)))
        self.assertEqual(result[0]["sources"],[0,1])

    def test_neighboring_tp_is_not_merged_by_short_surface_gap(self):
        x,p,q=fragments([patch(0,19,0,23),patch(28,20,.4,23)],0,1)
        self.assertEqual(len(cluster_arms(x,p,q,LINE,CFG,V7)["C2"]),2)

    def test_three_sap_lobes_are_split(self):
        x,p,q=fragments([bridged(3)],1,1)
        out=cluster_arms(x,p,q,LINE,CFG,V7)["C1"]
        self.assertEqual(len(out),3)
        np.testing.assert_array_equal(np.sort(np.concatenate([z["vertices"] for z in out])),np.arange(len(x)))

    def test_minor_sap_extension_stays_with_main_component(self):
        main=patch(0,20,0,29,10)
        tail=np.array([[15.,20.,.5],[17.3,20.6,.5],[20.,20.4,.7]])
        x,p,q=fragments([np.vstack([main,tail])],1,1)
        self.assertEqual(len(cluster_arms(x,p,q,LINE,CFG,V7)["C1"]),1)

    def test_narrow_sp_bridge_has_measured_graph_evidence(self):
        x,p,q=fragments([bridged(2)],2,2)
        out=cluster_arms(x,p,q,LINE,CFG,V7)["C1"]
        self.assertEqual(len(out),2)
        self.assertGreater(out[0]["events"][0]["crossing_edges"],0)

    def test_sparse_tangent_gap_is_kept_as_one_surface(self):
        x=patch(0,20,0,30,10)
        x=x[(abs(x[:,0])>=1.)|((abs(x[:,1]-20)<3)&(x[:,0]>=0))]
        self.assertIsNone(cut_proposal(x,np.arange(len(x)),local_surface(x,np.ones(len(x),int))[0],CFG))

    def test_sp_multi_fragment_surface_union_preserves_membership(self):
        x,p,q=fragments([patch(0,0,0,6,5),patch(6,0,5,6,5),patch(11,.5,8,6,5)],2,2)
        out=cluster_arms(x,p,q,LINE,CFG,V7)["C2"]
        self.assertEqual(len(out),1)
        self.assertEqual(len(out[0]["vertices"]),len(x))

    def test_complete_link_rejects_transitive_chain(self):
        pts=[patch(x,0,0,5,5) for x in (0,11,24)]
        merged=complete_link(pts,range(3),[(7.,0,1),(9.,1,2)],{(0,1):True,(1,2):True},
                             CFG["merge_thresholds"]["2"])
        self.assertEqual(len(merged),2)
        self.assertNotIn({0,1,2},merged)

    def test_opposite_and_ambiguous_tp_sides_protected(self):
        a,b=cluster(0,0,0,[0]),cluster(0,1,1,[1])
        self.assertFalse(compatible_side(a,b,[0,-8,0],[1,8,0],LINE))
        b["side"]=-1
        self.assertFalse(compatible_side(a,b,[0,-8,0],[1,1,0],LINE))

    def test_sparse_structure_keeps_original_eligibility(self):
        q=[cluster(0,1,0,np.arange(3))]
        refs=[{"part":0,"side":1,"identity":"L4_TP_R","eligible":False,"vertices":np.arange(3)}]
        s=evaluate(q,np.zeros(3,dtype=int),refs,np.zeros(3,dtype=int),EVAL)
        self.assertEqual(s["groups"]["TP"]["sparse"],1)
        self.assertEqual(s["groups"]["TP"]["matched_50"],0)

    def test_unknown_membership_is_not_contamination_or_fake_match(self):
        truth=np.array([0]*8+[-1]*20)
        ref=[{"part":1,"side":1,"identity":"L5_SAP_R","eligible":True,"vertices":np.arange(8)}]
        q=[cluster(1,1,0,np.arange(0,4)),cluster(1,1,1,np.arange(4,28))]
        score=evaluate(q,truth,ref,np.ones(len(truth),int),EVAL)
        self.assertEqual(score["groups"]["SAP"]["matched_50"],1)
        self.assertEqual(score["groups"]["SAP"]["fragmented"],1)
        self.assertEqual(score["clusters"][1]["unlabelled"],20)
        self.assertEqual(score["clusters"][1]["purity"],1.)
        joined=oracle(q,truth,EVAL,merge=True)
        self.assertEqual(len(joined),1)
        np.testing.assert_array_equal(joined[0]["vertices"],np.arange(len(truth)))


if __name__=="__main__":
    unittest.main()
