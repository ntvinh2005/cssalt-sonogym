from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from workflows.multi_anatomy.stage1_transition_v154_oracle import associate, scorer, match_ordered
from workflows.multi_anatomy.stage1_transition_v155_association import bundle, many_to_one, merge_touching, prepared_score, stress


class FragmentationTests(TestCase):
    def test_many_to_one_supports_one_transition_from_several_views(self):
        self.assertEqual(many_to_one([(0.8, 0.7, 0.)], [[0, 1, 2]], 3), [0, 0, None])
        self.assertEqual(match_ordered([(0.8, 0.7, 0.)]), .8)

    def test_order_applies_only_within_measured_lateral_band(self):
        affinity = [(0., .9), (.8, 0.)]
        self.assertEqual(many_to_one(affinity, [[0, 1]], 2), [None, 0])
        self.assertEqual(many_to_one(affinity, [[0], [1]], 2), [1, 0])

    def test_bounded_association_depends_on_underlying_observations(self):
        scale = np.array([10,42,12])
        plan = {"radius_mm":2,"lateral_band_scale_fraction":.5,"longitudinal_displacement_mm":2,
                "lateral_displacement_mm":5,"spurious_displacement_mm":18}
        pairs = np.array([[[20.,0.,0.],[10.,0.,0.]],[[20.,12.,0.],[10.,12.,0.]],
                          [[20.,47.,0.],[10.,47.,0.]]])
        groups = associate([{"type":"lumbar","pair_mm":pair*[-1,1,1],"frame_lane_station":None}
                            for pair in pairs],"lumbar",scale)
        n = SimpleNamespace(by_id={i:{"part":0,"point_count":8,"reliability":.8,"spread_mm":1,
                                      "median":p} for i,p in enumerate(((10,0,0),(20,0,0)))})
        profiles = {f"{k}/0":{"center":[0,0,0],"scale":[5,6,5]} for k in (0,1)}
        slots = ((0,(0,)),(1,(1,)))
        original = prepared_score(n,groups,profiles,scale,plan,True)(slots)
        self.assertGreater(original, 0.)
        for name,changed in stress(groups,scale,plan).items():
            if name in ("duplicate","split","merge"):
                self.assertEqual(prepared_score(n,changed,profiles,scale,plan,True)(slots),original)
        self.assertEqual(scorer(n,groups,profiles,1.,2)(slots),
                         match_ordered(scorer(n,groups,profiles,1.,2,matrix_only=True)(slots))/len(groups))

    def test_touching_merge_preserves_the_local_pairs(self):
        pairs = np.array([[[0.,0.,0.],[2.,0.,0.]],[[9.,0.,0.],[11.,0.,0.]],
                          [[18.,0.,0.],[20.,0.,0.]]])
        groups = [bundle(pairs[:2]),bundle(pairs[2:])]
        merged = merge_touching(groups,np.array([10,42,12]))
        self.assertEqual(len(merged),1)
        np.testing.assert_array_equal(merged[0]["pairs"],pairs)

    def test_empty_observations_abstain(self):
        n = SimpleNamespace(by_id={})
        model = prepared_score(n,[],{},np.array([10,42,12]),{"radius_mm":2,"lateral_band_scale_fraction":.5})
        self.assertEqual(model((),details=True)["unmatched"],0)
        self.assertEqual(model(()),0.)
