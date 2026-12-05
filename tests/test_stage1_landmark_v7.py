"""Check missing evidence, measured anchors and preserved anatomical identities."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v7 import align, count, extract, identity, sacrum
from workflows.multi_anatomy.stage1_landmark_v7_study import outputs, reference, PROTOCOL, read_json


class AnatomicalMapTests(unittest.TestCase):
    cfg=read_json(PROTOCOL)
    prior={"step_mm":[12.,40.,68.,96.,124.],"offsets":{},"spread":{}}

    def measured(self, tp=(12,40,68), sap=(12,68), sp=(12,40,68), include_sacrum=True):
        parts=[]
        grid=np.array([[x,y,0.] for x in np.linspace(-20.,0.,11) for y in np.linspace(-10.,10.,11)])
        if include_sacrum:
            parts.append((3,grid))
        for cls,seq,lat in ((0,tp,20.),(1,sap,-20.),(2,sp,0.)):
            for u in seq:
                xy=np.array([[u+x,lat+y,0.] for x in (-1.,0.,1.) for y in (-1.,0.,1.)])
                parts.append((cls,np.repeat(xy,3,axis=0)))
        xyz=np.vstack([points for _,points in parts])
        prob=np.zeros((len(xyz),4))
        j=0
        for k,points in parts:
            prob[j:j+len(points),k]=1.
            j+=len(points)
        return xyz,prob

    def test_monotonic_matching_skips_missing_middle_level(self):
        m,_,_=align(np.array([12.,68.]),np.ones(2),np.array([12.,40.,68.]),15.)
        self.assertEqual(m,{0:0,1:2})

    def test_count_preserves_gaps_and_complementary_evidence(self):
        x,p=self.measured()
        a=sacrum(x,p,self.cfg)
        self.assertTrue(a["valid"])
        q=count(x,extract(x,p,self.cfg),a,self.prior,self.cfg,"C2")
        self.assertTrue(q["transition_supported"])
        self.assertEqual({r["level"] for r in q["regions"] if r["part"]==1},{3,5})
        self.assertIn(4,q["sequences"]["SAP_L"]["missing_at_supported_levels"])
        self.assertTrue((outputs(len(x),q)["region_id"]>=0).all())

    def test_missing_sacrum_cannot_create_lumbar_numbers(self):
        x,p=self.measured(include_sacrum=False)
        q=count(x,extract(x,p,self.cfg),sacrum(x,p,self.cfg),self.prior,self.cfg,"C3")
        self.assertFalse(q["transition_supported"])
        self.assertFalse(outputs(len(x),q)["level"].any())

    def test_missing_first_structure_does_not_shift_remaining_numbers(self):
        x,p=self.measured(tp=(40,68),sap=(40,68),sp=(40,68))
        q=count(x,extract(x,p,self.cfg),sacrum(x,p,self.cfg),self.prior,self.cfg,"C2")
        self.assertFalse(q["transition_supported"])
        self.assertFalse(outputs(len(x),q)["level"].any())

    def test_partial_identities_and_s1_remain_unresolved(self):
        self.assertEqual(identity(1,4,-1),"L4_SAP_SIDE_UNKNOWN")
        self.assertEqual(identity(0,0,1),"LEVEL_UNKNOWN_TP_R")
        self.assertEqual(identity(2,0,-1),"LEVEL_UNKNOWN_SP")
        r={"instance":np.array([-3,-1,-2,0,1,2]),"owner_level":np.array([26,27,25,27,28,31]),
           "semantic":np.array([1,0,3,0,2,-1]),"side":np.array([1,1,0,1,-1,-1])}
        lev,part,side,_,_,joint=reference(r)
        np.testing.assert_array_equal(lev,[0,0,0,5,4,1])
        np.testing.assert_array_equal(part,[-1,-1,3,0,2,-1])
        np.testing.assert_array_equal(side,[-1,-1,-1,1,2,-1])
        np.testing.assert_array_equal(joint,[False,False,True,True,True,False])


if __name__=="__main__":
    unittest.main()
