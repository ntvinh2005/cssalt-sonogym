"""Check geometry and reference-only candidate verification."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v150 import frame_coverage, posterior_envelope, posterior_gap
from workflows.multi_anatomy.stage1_landmark_v150_oracle import select_replacement


class TransitionStudyTests(unittest.TestCase):
    def test_posterior_gap_requires_connected_slices_and_open_interior(self):
        volume = np.zeros((16,16,16),np.uint8)
        volume[3:6,1,5] = 27
        volume[3:6,1,2] = 26
        hi,lo = posterior_envelope(volume,27),posterior_envelope(volume,26)
        self.assertEqual(posterior_gap(volume,hi,lo,np.ones(3,bool),0).shape,(3,2,3))
        volume[3:6,1,3:5] = 28
        self.assertEqual(len(posterior_gap(volume,hi,lo,np.ones(3,bool),0)),0)

    def test_intersection_and_field_of_view_are_different(self):
        chord = np.array([[[3.,-1.,2.],[3.,1.,2.]]])
        status,_ = frame_coverage(chord, np.zeros(3),np.eye(3),(200,150))
        self.assertTrue(status["fov"])
        shifted = chord + [0.,0.,-20.]
        status,_ = frame_coverage(shifted,np.zeros(3),np.eye(3),(200,150))
        self.assertTrue(status["plane"])
        self.assertFalse(status["fov"])

    def test_landmark_selects_only_comparable_archived_candidate(self):
        obs = {i:{"part":i%2,"median":[8. if i<2 else 3.,0.,0.],
                  "point_count":20,"reliability":.8} for i in range(4)}
        offsets={k:{"median_mm":[3.,0.,0.],"scale_mm":[3.,5.,4.]} for k in ("0","1")}
        pool=[{"labels":{0:5,1:5},"score":3.},{"labels":{2:5,3:5},"score":2.}]
        landmark = (np.zeros(3),np.ones(3))
        winner,_=select_replacement(pool,0,[False,True],obs,offsets,landmark)
        self.assertEqual(winner,1)
        self.assertIsNone(select_replacement(pool,0,[False,False],obs,offsets,landmark)[0])
        self.assertIsNone(select_replacement(pool,0,[False,True],obs,offsets,None)[0])


if __name__=="__main__":
    unittest.main()
