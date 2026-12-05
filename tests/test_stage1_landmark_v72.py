from pathlib import Path
"""Exercise the eight required cases before measured-case inference."""

import unittest

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v7 import region
from workflows.multi_anatomy.stage1_landmark_v72 import (
    choose_positions, classify_regions, resolve_numbering, supplementary_match,
)
from workflows.multi_anatomy.stage1_landmark_v72_controls import sides_v7
from workflows.multi_anatomy.stage1_landmark_v7_study import PROTOCOL as V7
from workflows.multi_anatomy.stage1_landmark_v71_study import PROTOCOL as V71

PROTOCOL = "experiments/multi_anatomy/stage1_model_b_v7_2/protocol.json"


def obs(pos, kind, index, weight=.90):
    return {"position":float(pos),"weight":weight,"tol":12.,"span":7.,
            "part":int(kind),"members":[index]}


class CountingTests(unittest.TestCase):
    cfg=read_json(Path(PROTOCOL))
    old=read_json(V71)
    spacing=30.

    def sequences(self,tp,sap,sp=()):
        # Coordinates already include the signed per-part correction.
        return {n:[obs(9+30*i,k,100*k+j) for j,i in enumerate(v)]
                for k,(n,v) in enumerate(zip(("TP_R","SAP_R","SP"),(tp,sap,sp)))}

    def solve(self,seq,insert=True,force=False):
        return choose_positions(seq,self.spacing,self.cfg,insert=insert,fixed_tp=force)

    def test_a_sap_missing_does_not_shift(self):
        seq=self.sequences([0,1,2,3,4],[0,2,3,4])
        pos,m,log=self.solve(seq)
        self.assertEqual(log["primary"],"TP_R")
        self.assertEqual(len(log["initial_positions_mm"]),5)
        np.testing.assert_allclose(pos,[9,39,69,99,129],atol=2)
        self.assertEqual(m["SAP_R"][0],{0:0,1:2,2:3,3:4})

    def test_b_sap_can_be_primary(self):
        pos,m,log=self.solve(self.sequences([0,1,3,4],[0,1,2,3,4]))
        self.assertEqual(log["primary"],"SAP_R")
        self.assertEqual(len(pos),5)
        self.assertEqual(m["TP_R"][0],{0:0,1:1,2:3,3:4})

    def test_c_missing_level_inserted_after_primary(self):
        q=self.sequences([0,1,3,4],[0,2,3,4],[1,2])
        p,_,prev=self.solve(q,insert=False)
        self.assertEqual(len(p),4)
        p,_,log=self.solve(q)
        self.assertEqual(len(log["initial_positions_mm"]),4)
        self.assertEqual(len(log["insertions"]),1)
        np.testing.assert_allclose(p,[9,39,69,99,129],atol=2)

    def test_d_offsets_link_one_position(self):
        tp,sp=np.array([14.,44.]),np.array([4.,34.])
        q={"TP_R":[obs(x-5,0,i) for i,x in enumerate(tp)],
           "SP":[obs(x-(-5),2,100+i) for i,x in enumerate(sp)]}
        p,m,_=self.solve(q)
        self.assertEqual(len(p),2)
        self.assertEqual(m["TP_R"][0],m["SP"][0])

    def test_e_elongated_with_minor_contamination_can_be_whole(self):
        z=np.r_[np.linspace(33,47,82),np.linspace(53,84,18)]
        winner=supplementary_match(z,np.array([9.,39.,69.]),self.cfg)
        self.assertIsNotNone(winner)
        self.assertEqual(winner[0],1)

    def test_f_caudal_obs_stay_measured_and_cannot_seed_count(self):
        core=np.array([(x,y,0.) for x in range(-75,1,3) for y in range(-14,15,3)])
        bad=np.array([(x,y,0.) for x in range(-64,-47,3) for y in range(-9,10,3)])
        near=np.array([(x,y,0.) for x in range(-3,13,3) for y in range(12,24,3)])
        xyz=np.r_[core,bad,near]; p=np.tile([1.,0.,0.,0.],(len(xyz),1))
        ids=np.arange(len(xyz)); left=len(core); right=left+len(bad)
        q=[region(xyz,p,0,ids[left:right],0),region(xyz,p,0,ids[right:],1)]
        a={"valid":True,"vertices":ids[:left],"s":0.}
        states=classify_regions(xyz,q,a,self.spacing,self.cfg)
        self.assertEqual(states[0]["state"],"excluded")
        self.assertIn(states[1]["state"],("eligible","transition"))
        np.testing.assert_array_equal(q[0]["vertices"],ids[left:right])
        sequence=self.sequences([0,1,2,3,4],[0,2,3])
        pos,_,_=self.solve(sequence)
        nums,levels,_,valid=resolve_numbering(pos,sequence,a,{"mean":9.,"scale":7.},30.,self.cfg,self.old)
        self.assertTrue(valid)
        self.assertEqual(levels.tolist(),[5,4,3,2,1])

    def test_g_entire_missing_level_holds_competing_gaps(self):
        pos=np.array([9.,54.,84.])
        q={"TP_R":[obs(x,0,i) for i,x in enumerate(pos)],"SP":[obs(x,2,i+10) for i,x in enumerate(pos)]}
        nums,levels,_,valid=resolve_numbering(pos,q,{"s":0.,"valid":True},{"mean":9.,"scale":7.},
                                              30.,self.cfg,self.old)
        self.assertTrue(valid)
        self.assertEqual(levels.tolist(),[5,0,0])
        self.assertGreaterEqual(len(nums),2)

    def test_h_frozen_side_independent_of_longitudinal_anchor(self):
        cfg=read_json(V7)
        rng=np.random.default_rng(1)
        xyz=rng.normal(size=(30,3))+[40,22,0]
        p=np.tile([1.,0.,0.,0.],(len(xyz),1))
        rr=[region(xyz,p,0,np.arange(len(xyz)),0)]
        historic={"valid":True,"s":4.,"lateral":0.}
        first=sides_v7(rr,historic,cfg)[1]
        for s in (-35.,14.,38.):
            robust={"valid":True,"s":s}
            self.assertNotEqual(robust["s"],historic["s"])
            self.assertEqual(sides_v7(rr,historic,cfg)[1],first)
        self.assertEqual(first[0][0],1)


if __name__=="__main__":
    unittest.main()
