"""Check measured transitions, complementary observations and provenance."""

import unittest

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v7 import region, sacrum
from workflows.multi_anatomy.stage1_landmark_v71 import (
    distinct_votes, numberings, relative_fit, robust_anchor, split_regions,
)
from workflows.multi_anatomy.stage1_landmark_v71_study import PROTOCOL, V7


def observation(x,w=.9):
    return {"position":float(x),"weight":w,"tol":12.,"span":9.,"part":0,"members":[0]}


class SequenceRecoveryTests(unittest.TestCase):
    cfg=read_json(PROTOCOL)
    v7=read_json(V7)

    def test_real_primary_exchange_recomputes_alignment(self):
        values={
            "TP_R": [(12,.905),(30,.716),(39,.669),(54,.746),(102,.880)],
            "SAP_R": [(18,.798),(33,.872),(36,.989),(72,.889),(126,.787)],
            "SP": [(3,.921),(24,.761),(42,.973),(45,.815)],
        }
        seq={k:[observation(x,w) for x,w in v] for k,v in values.items()}
        a,aa,_,rank=relative_fit(seq,30,self.cfg)
        b,bb,_,forced=relative_fit(seq,30,self.cfg,"TP_R")
        self.assertEqual((a,b),("SP","TP_R"))
        self.assertEqual((len(aa),len(bb)),(5,4))
        self.assertGreater(rank[0]["score"],forced[0]["score"])

    def test_complementary_missing_tp_and_sap(self):
        seq={k:[observation(x) for x in v] for k,v in {
            "TP_R":[10,39,69],"SAP_R":[11,68,101],"SP":[12,42,103]}.items()}
        _,p,m,_=relative_fit(seq,30,self.cfg)
        np.testing.assert_allclose(p,[11,41,69,102],atol=3.)
        self.assertEqual(set(m["SAP_R"][0].values()),{0,2,3})
        s={**seq,"TP_R":[o for o in seq["TP_R"] if o["position"]!=39.]}
        _,q,_,_=relative_fit(s,30,self.cfg)
        np.testing.assert_allclose(q,p,atol=4.)

    def test_missing_interval_and_missing_first_stay_distinct(self):
        a={"valid":True,"s":0.}
        start={"mean":10.,"scale":7.}
        seq={"TP_R":[observation(10),observation(70)],"SAP_R":[observation(11)]}
        n,valid,_=numberings(np.array([10.,70.]),seq,a,start,30.,self.cfg)
        self.assertTrue(valid)
        self.assertEqual(n[0]["levels"],[5,3])
        seq={"TP_R":[observation(40),observation(70)],"SAP_R":[observation(41)]}
        n,valid,_=numberings(np.array([40.,70.]),seq,a,start,30.,self.cfg)
        self.assertFalse(valid)
        self.assertEqual(n[0]["levels"],[4,3])

    def test_ambiguous_large_gap_keeps_competing_steps(self):
        a={"valid":True,"s":0.}
        seq={"TP_R":[observation(10)],"SP":[observation(10)]}
        n,valid,_=numberings(np.array([10.,55.]),seq,a,{"mean":10.,"scale":7.},30.,self.cfg)
        self.assertTrue(valid)
        self.assertEqual({tuple(x["levels"]) for x in n[:2]},{(5,4),(5,3)})
        self.assertAlmostEqual(n[0]["score"],n[1]["score"])

    def test_unknown_side_is_not_a_duplicate_vote(self):
        self.assertEqual(distinct_votes({"TP_R":.9,"TP_?":.8,"SP":.7},.38),{"TP_R","SP"})

    def test_robust_anchor_rejects_a_narrow_cranial_extension(self):
        body=np.array([(x,y,0) for x in range(-55,1,2) for y in range(-20,21,2)],float)
        tail=np.array([(x,0,0) for x in range(1,75)],float)
        pts=np.r_[body,tail]
        p=np.tile([0,0,0,1.],(len(pts),1))
        strong=robust_anchor(pts,p,self.cfg,self.v7)
        baseline=sacrum(pts,p,self.v7)
        self.assertTrue(strong["valid"])
        self.assertLess(abs(strong["s"]),8)
        self.assertGreater(baseline["s"]-strong["s"],15)

    def test_subdivision_preserves_measured_vertices_and_needs_two_positions(self):
        pts=np.array([(x,y,0.) for u in (10,40) for x in np.linspace(u-6,u+6,16) for y in (-1.,0.,1.)])
        p=np.tile([0,1,0,0.],(len(pts),1))
        base=[region(pts,p,1,np.arange(len(pts)),0)]
        seq={k:[observation(10),observation(40)] for k in ("TP_R","SP")}
        prior={"spacing":30.,"offsets":{"1":0.}}
        split=split_regions(pts,p,base,np.array([10.,40.]),seq,prior,self.cfg)
        self.assertEqual(len(split),2)
        np.testing.assert_array_equal(np.sort(np.concatenate([q["vertices"] for q in split])),np.arange(len(pts)))
        alone=split_regions(pts,p,base,np.array([10.,40.]),{"TP_R":seq["TP_R"]},prior,self.cfg)
        self.assertEqual(len(alone),1)


if __name__=="__main__":
    unittest.main()
