"""Check anonymous grouping, coordinate changes and region evidence masks."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from workflows.multi_anatomy.stage1_landmark_v61_audit import coverage, foreground
from workflows.multi_anatomy.stage1_landmark_v61_geometry import assign_regions, corrections, pair_features, pair_scores, propose
from workflows.multi_anatomy.stage1_landmark_v61_study import region_ownership


class RegionTests(unittest.TestCase):
    cfg={"region_minimum_vertices":6,"region_radius_mm":4.0,"region_maximum_longitudinal_span_mm":14.,
         "minimum_instance_vertices":12,"proposal_owner_minimum_known":6,"pair_training_purity":.85}
    pars={"search":20.,"veto":-.8,"margin":.08}
    prior={"offset":{},"part_width":{},"default_width":[10,20,8]}

    def samples(self):
        rng=np.random.default_rng(61)
        points=np.vstack([rng.normal(.0,.3,(12,3))+[i,y,0] for i,y in [(0,0),(1,10),(2,20)]])
        p=np.tile([.75,.11,.09,.02,.03],(len(points),1))
        return points,p

    def test_disjoint_indexed_proposals_and_consistent_rotation(self):
        x,p=self.samples()
        m=np.ones(len(x),bool)
        one=propose(x,p,m,self.cfg,np.eye(3))
        R=Rotation.from_euler("xyz",[12,-7,18],degrees=True).as_matrix()
        two=propose(x@R.T+13,p,m,self.cfg,R.T)
        self.assertEqual(len(one.vertices),3)
        np.testing.assert_array_equal(one.point_region,two.point_region)
        np.testing.assert_allclose(one.center,two.center,atol=1e-5)

    def test_transitive_bridge_cannot_bypass_pair_veto(self):
        x,p=self.samples()
        r=propose(x,p,np.ones(len(x),bool),self.cfg,np.eye(3))
        a=np.array([[1.,.9,-.95],[.9,1.,.9],[-.95,.9,1.]])
        label,_,_=assign_regions(r,np.array([0.]),a,self.prior,self.pars,"G2")
        self.assertEqual((label>=0).sum(),2)
        self.assertFalse(label[0]>=0 and label[2]>=0)

    def test_pairs_are_symmetric_and_foreground_keeps_S1_distinct(self):
        x,p=self.samples()
        p[0]=[.03,.02,.01,.92,.02]
        fg=foreground(p,{"non_sacral_cutoff":.55})
        truth=np.resize(np.array([-2,-3,-1,0]),len(p))
        a=propose(x,p,fg,self.cfg,np.eye(3))
        np.testing.assert_array_equal(pair_scores(a,pair_features(a),self.prior),pair_scores(a,pair_features(a),self.prior).T)
        self.assertEqual(a.point_region[0],-1)
        self.assertEqual(coverage(fg,truth)["S1"],9)
        self.assertEqual(coverage(fg,truth)["sacrum"],8)

    def test_mixed_regions_are_evaluable_without_pure_label(self):
        x,p=self.samples()
        r=propose(x,p,np.ones(len(x),bool),self.cfg,np.eye(3))
        y=np.repeat([0,1,2],12)
        y[:4]=1
        dominant,pure,rows=region_ownership(r,y,self.cfg)
        self.assertTrue(rows[0]["mixed"])
        self.assertEqual(pure[0],-1)
        self.assertEqual(dominant[0],0)

    def test_compatible_complementary_group_merge_and_conflict_veto(self):
        x,p=self.samples()
        reg=propose(x,p,np.ones(len(x),bool),self.cfg,np.eye(3))
        out,events=corrections(reg,np.array([0,1,-1]),np.array([[1.,.8,0.],[.8,1.,0.],[0.,0.,1.]]),self.pars,self.cfg)
        np.testing.assert_array_equal(out,[0,0,-1])
        self.assertEqual(events[0]["kind"],"merge")


if __name__=="__main__":
    unittest.main()
