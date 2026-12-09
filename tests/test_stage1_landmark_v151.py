"""Check certified spatial bounds and the isolated support gate."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v150_oracle import l5_costs, select_replacement
from workflows.multi_anatomy.stage1_landmark_v151 import comparability, extrema, point_costs


class LandmarkUncertaintyTests(unittest.TestCase):
    def setUp(self):
        self.pool=[{"labels":{0:5,1:5},"score":0.0},{"labels":{2:5,3:5,4:5,5:5},"score":1.0}]
        self.rows={i:{"median":[x,y,z],"part":i%2,"point_count":10,"reliability":.8}
                   for i,(x,y,z) in enumerate([(0,2,0),(0,-2,0),(-2,1,1),(-2,-1,-1),(2,3,-1),(2,-3,1)])}
        self.offsets={p:{"median_mm":[0,1,0],"scale_mm":[1,1,1]} for p in ("0","1")}
        self.extent=np.zeros(3)

    def test_interior_kink_controls_worst_advantage(self):
        center=np.array([.5,0.,0.])
        common,families=point_costs(self.pool,0,self.rows,self.offsets,center,self.extent)
        gain,_=extrema(self.pool,0,1,self.rows,self.offsets,center,self.extent,[1,0,0],common[1],families)
        self.assertAlmostEqual(gain,-2.25)

    def test_zero_radius_reuses_point_scoring(self):
        center=np.array([.5,-1.,1.])
        common,families=point_costs(self.pool,0,self.rows,self.offsets,center,self.extent)
        want=select_replacement(self.pool,0,[False,True],self.rows,self.offsets,(center,self.extent))[1]["scores"][1]
        self.assertEqual(extrema(self.pool,0,1,self.rows,self.offsets,center,self.extent,[0,0,0],common[1],families),
                         (want["gain"],want["cost"]))

    def test_box_bounds_match_cartesian_kinks_including_lateral_cusp(self):
        center=np.zeros(3)
        common,families=point_costs(self.pool,0,self.rows,self.offsets,center,self.extent)
        cost = []
        for x in np.arange(-3.,3.01,.5):
            for y in np.arange(-3.,3.01,.5):
                for z in np.arange(-3.,3.01,.5):
                    f=[l5_costs(h,self.rows,np.array([x,y,z]),self.extent,self.offsets)[0] for h in self.pool]
                    cost.append([np.mean([f[0][p]-f[1][p] for p in common[1]]),
                                 np.mean([f[1][p] for p in common[1]])])
        gain,worst=extrema(self.pool,0,1,self.rows,self.offsets,center,self.extent,[3,3,3],common[1],families)
        self.assertAlmostEqual(gain,np.min(cost,axis=0)[0])
        self.assertAlmostEqual(worst,np.max(cost,axis=0)[1])

    def test_relaxation_does_not_disable_another_check(self):
        r={"shift":1,"relative_agreement":.8,"dominant_fraction":.82,"shared_support":.7,
           "groups":3,"omitted_fraction":.251}
        self.assertTrue(comparability(r,True))
        self.assertFalse(comparability(r,False))
        self.assertTrue(comparability({**r,"groups":1},False))
