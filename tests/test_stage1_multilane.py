import unittest

import numpy as np

from workflows.multi_anatomy.stage1_multilane_clouds import fuse
from workflows.multi_anatomy.stage1_multilane_evaluate import coverage, exterior_faces, face_distances
from workflows.multi_anatomy.stage1_multilane_motion import supported, transit
from workflows.multi_anatomy.stage1_multilane_plan import plan


class RasterTests(unittest.TestCase):
    def test_fixed_grid_and_lane_reversal(self):
        config = {"lateral_extent_mm":42,"longitudinal_extent_mm":90,
                  "lane_spacing_mm":6,"sampling_step_mm":3,"nominal_angle_rad":np.pi/2}
        points = plan(np.array([100,100]), config,(lambda x,z:z>=42,lambda x,z:True),preflight=False)
        self.assertEqual(len(points),915)
        for i in range(14):
            left,right=points[(i+1)*61-1],points[(i+1)*61]
            self.assertEqual(left["longitudinal_mm"],right["longitudinal_mm"])
            self.assertNotEqual(left["direction"],right["direction"])
        self.assertEqual(sum(bool(x["static_skip_reason"]) for x in points),15)

    def test_transit_and_contact_guard(self):
        a,b=np.array([1,1,1.5]),np.array([13,13,1.5])
        move=transit(a,b)
        steps=np.diff(np.stack([a,*move]),axis=0)
        self.assertLessEqual(np.linalg.norm(steps[:,:2],axis=1).max(),4)
        np.testing.assert_allclose(move[-1],b)
        self.assertFalse(supported([100,100],np.array([0,0]),["10","11"]))
        self.assertFalse(supported([0,1],np.array([0,0]),["10","11"]))
        self.assertTrue(supported([1,1],np.array([0,0]),["10","11"]))


class CloudsTests(unittest.TestCase):
    def test_fusion_keeps_observed_vertex_and_counts_frames(self):
        points=np.asarray([[.1,.2,.3],[.2,.2,.3],[.8,.2,.3],[1.8,.2,.3]],dtype=np.float32)
        cloud={"xyz_mm":points,"frame":np.array([1,1,2,3]),"lane":np.array([0,0,0,1]),"score":np.ones(4)}
        result=fuse(cloud,1.5)
        np.testing.assert_array_equal(result["observations"],[3,1])
        np.testing.assert_array_equal(result["frames"],[2,1])
        np.testing.assert_array_equal(result["lanes"],[1,1])
        self.assertTrue(all(any(np.array_equal(x,y) for y in points) for x in result["xyz_mm"]))

    def test_exposed_face_distance_is_continuous_and_excludes_internal_faces(self):
        raw=np.full((2,1,1),28,dtype=np.uint8)
        centers,dim,labels=exterior_faces(raw,raw!=0)
        self.assertEqual(len(centers),10)
        self.assertTrue(np.all(labels==28))
        np.testing.assert_allclose(face_distances(np.array([[0,.25,.25],[1.5,.75,.75],[-2,.5,1.]]),centers,dim),[0,.75,2])

    def test_bidirectional_denominator_is_the_reference(self):
        self.assertEqual(coverage(np.zeros((1,3)),np.array([[0,0,0],[20,0,0]]),2),{"hit":1,"n":2,"fraction":.5})


if __name__=="__main__":
    unittest.main()
