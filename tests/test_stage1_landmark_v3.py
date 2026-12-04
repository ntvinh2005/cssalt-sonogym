import unittest

import numpy as np
from scipy.spatial import cKDTree

from workflows.multi_anatomy.stage1_landmark_v3_decoder import decode, joint_assign
from workflows.multi_anatomy.stage1_landmark_v3_oracle import correct_factors, distinct, pool_bounds


class StructuredDecodeTests(unittest.TestCase):
    def setUp(self):
        self.cfg={"beam_width":128,"graph_log_ratio_limit":1.,"graph_pair_weight":.15,
                  "minimum_point_level_margin":.10,"minimum_configuration_level_log_odds":.223}

    def test_nms_keeps_separate_measured_hypotheses(self):
        xyz=np.array([[0.,0,0],[.5,0,0],[5.,0,0],[6.,0,0],[14.,0,0]])
        selected=distinct(np.array([5,4,3,2,1]),xyz,cKDTree(xyz),4,5)
        np.testing.assert_equal(selected,[0,2,4])
        ret=pool_bounds(selected,[2,4],[4],[1,2,3])
        self.assertEqual(ret["eligible_rank"],2)
        self.assertEqual(ret["strict_rank"],3)

    def test_oracle_replaces_only_verified_selected_factor(self):
        point=np.log([.2,.2,.2,.4])
        factors=[np.array([[.3,.4,.3],[.3,.3,.4],[.1,.7,.2]]),np.full((3,2),.5),np.full((3,3),1/3)]
        labels=np.array([[-1,0,-1],[0,-1,-1],[1,-1,-1]])
        result=correct_factors(point,factors,labels,(0,0,0),(0,),.95)
        self.assertEqual(result[0],point[0])
        self.assertEqual(result[-1],point[-1])
        self.assertGreater(result[1],point[1])
        self.assertLess(result[2],point[2])

    def test_joint_prevents_using_same_vertex_for_two_landmarks(self):
        pools={"L4_SP":[{"index":4,"unary":3.}],"L5_SP":[{"index":4,"unary":2.},{"index":5,"unary":1.5}]}
        value, state, gap=joint_assign(pools,None,self.cfg,0.)
        self.assertEqual(state,(0,1))
        self.assertEqual(value,4.5)
        self.assertGreater(gap,0.)

    def test_graph_changes_assignment_and_none_remains_available(self):
        pools={"L4_SP":[{"index":4,"unary":3.,"graph_region":0}],
               "L5_SP":[{"index":5,"unary":1.,"graph_region":0},{"index":6,"unary":.99,"graph_region":1}],
               "L5_TP_L":[{"index":7,"unary":-2.,"graph_region":1}]}
        weights=np.array([[[.98,.01,.01],[.05,.9,.05]],[[.05,.05,.9],[.98,.01,.01]]])
        self.assertEqual(joint_assign(pools,weights,self.cfg,0.)[1],(0,0,-1))
        self.assertEqual(joint_assign(pools,weights,self.cfg,.15)[1],(0,1,-1))

    def test_absolute_ambiguity_rejects_structurally_valid_singleton(self):
        pools={"L4_SP":[{"index":0,"unary":2.,"confidence":.8,"none":.1,"graph_region":0,
                         "factors":{"part":[0.,0.,1.],"level":[.51,.49],"side":[0.,0.,1.]}}]}
        result=decode(pools,np.ones((1,1,3))/3,self.cfg,"V3-J")
        self.assertTrue(result["calls"]["L4_SP"]["selected"])
        self.assertFalse(result["calls"]["L4_SP"]["anatomical_gate"])
        self.assertEqual(result["alternative_level_hypothesis"]["level_exchanged"]["L4_SP"]["level"],"L5")
