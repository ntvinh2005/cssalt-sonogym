"""Tests for the structured landmark budget, pose support and emission safety."""

import inspect
import unittest

import numpy as np

from workflows.multi_anatomy import stage1_landmark_v21 as actor
from workflows.multi_anatomy.stage1_landmark_v21_factors import (
    family_costs, pick, rescore, shifted, structured, supported_paths,
)


class LandmarkTest(unittest.TestCase):
    def setUp(self):
        self.pairs=np.array([[[5.,10.,0.],[0.,10.,0.]],[[5.,20.,0.],[0.,20.,0.]]])
        self.offsets={"0":{"median_mm":[20,0,0],"scale_mm":[3,5,4]}}
        self.nodes={1:{"part":0,"median":[22.5,15,0],"point_count":5,"reliability":.8}}

    def test_independent_lane_gate_and_source_immutability(self):
        self.assertIsNone(structured(self.pairs,[1,1,1],[2.5,0,0],lanes=[1,1],minimum_lanes=2))
        before=structured(self.pairs,[1,1,1],[2.5,0,0],lanes=[1,2],minimum_lanes=2)
        after=shifted(before,[2,0,0])
        np.testing.assert_allclose(after["endpoints"]-before["endpoints"],[[2,0,0],[2,0,0]])
        np.testing.assert_array_equal(before["pairs"],self.pairs)

    def test_two_margin_translation_and_reversed_pair(self):
        obs=structured(self.pairs,[0,0,0],[2.5,0,0])
        scores,_=family_costs({1:5},self.nodes,obs,self.offsets,"two")
        self.assertAlmostEqual(scores["0"],0.)
        backward=structured(self.pairs[:,::-1],[0,0,0],[2.5,0,0])
        self.assertEqual(family_costs({1:5},self.nodes,backward,self.offsets,"two"), ({},{}))

    def test_propagation_only_along_modal_compatible_edges(self):
        edges=[{"nodes":[1,2],"probabilities":[0,.01,.01,.90,.03,.03,.02,0,0]},
               {"nodes":[2,3],"probabilities":[0,.01,.01,.03,.90,.03,.02,0,0]}]
        paths=supported_paths({}, {1:5,2:4,3:3},edges,[1],.65)
        self.assertEqual(paths,{1:[1],2:[1,2],3:None})
        self.assertIsNone(supported_paths({4:3},{1:5},edges,[1],.65)[4])

    def test_guard_abstains_with_one_unverified_change(self):
        rows={0:{},1:{"robust_gain":.8,"gain":.8,"compatible":True,"paths":{1:[1],2:None},"cost":1.}}
        self.assertEqual(pick(rows,0,{"minimum_landmark_gain":.5},guarded=True),0)
        self.assertEqual(pick(rows,0,{"minimum_landmark_gain":.5}),1)

    def test_replacing_anchor_leaves_relative_budget_alone(self):
        q={"1":{"anchor":[.5,.5,.5,.5,.5],"q":[.1,.1,.1,.1,.1],"assigned":0}}
        w={"1":{"N1":1.0}}
        self.assertEqual(rescore(q,w,{},1.,.2,.08),0.)
        self.assertGreater(rescore(q,w,{"1":0.},1.,.2,.08),0.)

    def test_actor_boundary(self):
        self.assertNotIn('"evaluator"',inspect.getsource(actor.run))
        self.assertNotIn('["images"]',inspect.getsource(actor.detector_observation))
