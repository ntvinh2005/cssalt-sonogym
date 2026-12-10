from unittest import TestCase

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v150 import GAPS
from workflows.multi_anatomy.stage1_transition_v154_data import counts_for_pairs, choose_pair
from workflows.multi_anatomy.stage1_transition_v154_oracle import anonymize, associate, match_ordered


class TransitionEvidenceTests(TestCase):
    def test_upper_margin_requires_lamina_lower_requires_ownership(self):
        pair=np.array([[[0.,0.,0.],[10.,0.,0.]]])
        rays=np.array([[0.,0.,0.],[1.,0.,0.],[10.,0.,0.],[11.,0.,0.]])
        levels=np.array([28,28,27,27])
        args=(pair,rays,levels)
        cols=np.array([1,2,3,4])
        matched=np.ones(4,bool)
        first,echo=counts_for_pairs(*args,np.array([3,3,1,1]),cols,matched,28,27,6)
        self.assertEqual((first[0],echo[0]),(2,2))
        first,echo=counts_for_pairs(*args,np.array([3,1,1,1]),cols,matched,28,27,6)
        self.assertEqual((first[0],echo[0]),(1,1))

    def test_ambiguous_supported_pair_is_not_forced(self):
        chords=np.zeros((2,2,3))
        positions=np.zeros((2,2,2))
        positions[1]+=10
        state,chosen=choose_pair(chords,positions,np.zeros((2,2)),np.array([2,2]),np.array([2,2]),4.)
        self.assertEqual((state,chosen),(5,None))

    def test_anonymous_ordinary_inputs_are_invariant_to_level_permutation(self):
        a=np.arange(6,dtype=float).reshape(1,2,3)
        d={f"geometry_{i}":a+i for i,_ in GAPS}
        original=anonymize(d,"B1")
        d["geometry_29"],d["geometry_30"]=d["geometry_30"],d["geometry_29"]
        altered=anonymize(d,"B1")
        self.assertEqual([x["type"] for x in original],[x["type"] for x in altered])
        for x,y in zip(original,altered,strict=True):
            np.testing.assert_array_equal(x["pair_mm"],y["pair_mm"])
            self.assertEqual(x.keys(),{"type","pair_mm","frame_lane_station"})

    def test_duplicate_frames_cannot_create_evidence_or_reuse_candidate_gap(self):
        a={"type":"lumbar","pair_mm":[[0,1,2],[3,4,5]],"frame_lane_station":[1,2,3]}
        b={"type":"lumbar","pair_mm":[[25,1,2],[27,4,5]],"frame_lane_station":[4,2,6]}
        once=associate([a,b],"lumbar",[10.,42.,12.])
        duplicated=associate([a,b,a,a,b],"lumbar",[10.,42.,12.])
        self.assertEqual(len(once),2)
        self.assertEqual(len(duplicated),2)
        for x,y in zip(once,duplicated,strict=True):
            np.testing.assert_array_equal(x["pairs"],y["pairs"])
        self.assertEqual(match_ordered([(1,0),(1,0)]),1)
        self.assertEqual(match_ordered([(0,.7),(.8,0)]),.8)
