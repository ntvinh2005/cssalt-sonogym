"""Exercise fragmentation and ambiguity at measured fitting-side scales."""

from pathlib import Path
import unittest

import numpy as np

from run_stage1_confirmation import read_json
from tests.test_stage1_landmark_v72 import obs
from workflows.multi_anatomy import stage1_landmark_v72 as base
from workflows.multi_anatomy.stage1_landmark_v7 import region
from workflows.multi_anatomy.stage1_landmark_v73 import bilateral_positions, combine_fragments, neighboring_sap
from workflows.multi_anatomy.stage1_landmark_v71_study import PROTOCOL as V71
from workflows.multi_anatomy.stage1_landmark_v73_investigation import (
    exclusive_at, merge_by_reference, observe_support, split_by_reference,
    numbering_intervention,
)

CFG = read_json(Path("experiments/multi_anatomy/stage1_model_b_v7_2/protocol.json"))
V71 = read_json(V71)
CONFIG = read_json(Path("experiments/multi_anatomy/stage1_model_b_v7_3/protocol.json"))


def surfaces(groups, part):
    coords,owner,regions=[],[],[]
    n=0
    for s,k in groups:
        coords.extend((s+j%4*.6,(j//4)%4*.8,0.) for j in range(20))
        owner.extend([k]*20)
        n+=20
    x=np.asarray(coords)
    p = np.tile(np.eye(4)[part],(n,1))
    for i, _ in enumerate(groups):
        regions.append(region(x,p,part,np.arange(i*20,(i+1)*20),i))
    rec={"instance":np.where(np.asarray(owner)>0,0,-1),
         "owner_level":32-np.asarray(owner),"semantic":np.full(n,part),
         "side":np.ones(n,int)}
    return x,p,rec,regions


class MeasuredFailureTests(unittest.TestCase):
    def test_fragments_19mm_apart_and_distinct_owner_within_18mm(self):
        x,p,rec,regions=surfaces([(11,5),(21,5),(30,5),(47,4)],2)
        seq={"SP":[obs(q["position"][0],2,i) for i,q in enumerate(regions)]}
        result=merge_by_reference(rec,regions,seq)
        self.assertEqual([q["members"] for q in result["SP"]],[[0,1,2],[3]])
        self.assertGreater(regions[2]["position"][0]-regions[0]["position"][0],18)

    def test_mixed_sap_keeps_unverified_points_separate(self):
        x,p,rec,regions=surfaces([(0,5),(23,4),(46,3),(60,0)],1)
        q=region(x,p,1,np.arange(80),17)
        particular=split_by_reference(rec,x,p,[q],1)
        self.assertEqual(len(particular),4)
        np.testing.assert_array_equal(np.sort(np.concatenate([v["vertices"] for v in particular])),np.arange(80))
        np.testing.assert_array_equal(particular[-1]["vertices"],np.arange(60,80))

    def test_elongated_single_owner_stays_whole(self):
        x,p,rec,_=surfaces([(0,5),(14,5),(38,5),(48,5)],1)
        rec["owner_level"][-7:]=28
        q=region(x,p,1,np.arange(80),17)
        [v]=split_by_reference(rec,x,p,[q],1)
        np.testing.assert_array_equal(v["vertices"],q["vertices"])

    def test_shared_support_is_exclusive_only_once(self):
        q={"TP_L":[obs(7,0,1),obs(26,0,2)],"SAP_R":[{**obs(16,1,3),"tol":15.}]}
        pos=np.array([7.,26.])
        ledger=observe_support(q,pos,.36)
        self.assertEqual(ledger["reused"][0]["positions"],[1,2])
        self.assertEqual(ledger["reused"][0]["regions"],[3])
        self.assertEqual(sum(exclusive_at(q,pos,j)["SAP_R"]>0 for j in range(2)),1)

    def test_actor_fragment_merge_requires_common_evidence(self):
        rr=[{"position":np.array([x,1.,0.])} for x in [11.,30.,55.,20.,55.,11.,30.]]
        a={"SP":[obs(11,2,0),obs(30,2,1),obs(55,2,2)],
           "TP_R":[{**obs(20,0,3),"tol":14.},obs(55,0,4)]}
        self.assertEqual([q["members"] for q in combine_fragments(a,rr,31.,CONFIG)["SP"]],[[0,1],[2]])
        a["SAP_R"]=[obs(11,1,5),obs(30,1,6)]
        self.assertEqual([q["members"] for q in combine_fragments(a,rr,31.,CONFIG)["SP"]],[[0],[1],[2]])

    def test_bilateral_sequences_share_positions_with_unequal_coverage(self):
        seq={key:[] for key in ("TP_L","TP_R","SAP_L","SAP_R","SP")}
        seq["TP_L"]=[obs(x,0,i) for i,x in enumerate([9.,38.,70.,101.,132.])]
        seq["TP_R"]=[obs(x,0,i+10) for i,x in enumerate([7.,43.,104.])]
        seq["SAP_R"]=[obs(x,1,i+20) for i,x in enumerate([12.,74.,134.])]
        seq["SP"]=[obs(x,2,i+30) for i,x in enumerate([7.,25.,61.,81.,99.,130.])]
        pos,log=bilateral_positions(seq,31.,CFG,CONFIG)
        self.assertEqual(log["primary_part"],"TP")
        self.assertEqual(len(pos),5)
        self.assertEqual(sum(len(x)==2 for x in log["primary_source_regions"]),3)
        np.testing.assert_allclose(pos,[8.,40.5,70.,102.5,132.],atol=.2)

    def test_sap_label_requires_a_unique_supported_position(self):
        pos=np.array([12.,43.,70.])
        mostly=np.r_[np.linspace(30,52,65),np.linspace(56,78,35)]
        balanced=np.r_[np.linspace(36,47,50),np.linspace(65,75,50)]
        self.assertEqual(neighboring_sap(mostly,pos,7.,12.,CONFIG)[0],1)
        self.assertIsNone(neighboring_sap(balanced,pos,7.,12.,CONFIG))

    def test_one_side_missing_intermediate_structure_with_shifted_offsets(self):
        t=[10,38,70,98,131]
        tp=[obs(x,0,i) for i,x in enumerate(t)]
        sap=[{**obs(t[i]+6,1,20+i),"tol":14.} for i in [0,2,3,4]]
        c,m,_=base.choose_positions({"TP_L":tp,"SAP_R":sap},31.,CFG,insert=True)
        self.assertEqual(len(c),5)
        self.assertEqual(m["SAP_R"][0],{0:0,1:2,2:3,3:4})

    def test_competing_starts_remain_unresolved(self):
        pos=np.array([10.,41.,72.,103.,134.])
        a={"TP_L":[obs(x,0,i) for i,x in enumerate(pos)],
           "SP":[obs(x-1,2,i+10) for i,x in enumerate(pos)]}
        paths,lv,_,ok=numbering_intervention(pos,a,{"valid":True,"s":0.},{"mean":42.,"scale":29.},
                                             31.,CFG,V71,full=True)
        self.assertGreaterEqual(sum(q["valid"] for q in paths),2)
        self.assertFalse(ok)
        self.assertFalse(np.any(lv))

    def test_l5_not_supported_by_missing_or_invalid_edge(self):
        for valid,start in ((True,39.),(False,10.)):
            pos=np.array([start,start+31,start+65])
            a={"TP_L":[obs(x,0,i) for i,x in enumerate(pos)],
               "SP":[obs(x,2,i+10) for i,x in enumerate(pos)]}
            _,lv,_,ok=numbering_intervention(pos,a,{"valid":valid,"s":0.},{"mean":12.,"scale":7.},
                                           31.,CFG,V71,full=True)
            self.assertFalse(ok)
            self.assertFalse(np.any(lv))

    def test_unobserved_interval_keeps_gap_alternatives(self):
        pos=np.array([14.,61.,92.,123.])
        a={"TP_L":[obs(x,0,i) for i,x in enumerate(pos)],
           "SP":[obs(x-1,2,i+10) for i,x in enumerate(pos)]}
        _,lv,_,ok=numbering_intervention(pos,a,{"valid":True,"s":0.},{"mean":14.,"scale":7.},
                                         31.,CFG,V71,full=True)
        self.assertTrue(ok)
        self.assertEqual(lv[0],5)
        self.assertEqual(lv[1],0)


if __name__=="__main__":
    unittest.main()
