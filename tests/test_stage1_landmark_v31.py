"""Regression tests for V31 observation correspondence and held inference."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v31_data import representatives, verify_hits
from workflows.multi_anatomy.stage1_landmark_v31_sequence import sequence_observations
from workflows.multi_anatomy.stage1_landmark_v31_evaluate import native_lumbar


class ObservationTest(unittest.TestCase):
    def test_exact_echo_survives_axis_transform(self):
        pose = {"frame":np.array([11]),"lane":np.array([2]),
                "origin":np.array([[20.,30.,40.]]),"basis":np.array([[[0,1,0],[1,0,0],[0,0,-1]]])}
        raw = {"frame":np.array([11]),"lane":np.array([2]),"pixel_row":np.array([8]),
               "pixel_col":np.array([77]),"xyz_mm":np.array([[20.,31.,36.]])}
        match,error = verify_hits(raw,pose)
        np.testing.assert_array_equal(match,[0])
        np.testing.assert_array_equal(error,[0.])
        with self.assertRaises(ValueError):
            verify_hits({**raw,"pixel_col":np.array([76])},pose)

    def test_repeat_does_not_displace_second_lane(self):
        rows,ranks,counts = representatives(np.array([0,0,0,1]),np.array([2,2,3,2]),
                                            np.array([.95,.93,.85,.90]),3,2)
        np.testing.assert_array_equal(rows,[0,2,3])
        np.testing.assert_array_equal(ranks,[0,1,0])
        np.testing.assert_array_equal(counts,[2,1,0])

    def test_native_excludes_unknown_part_even_with_owner(self):
        np.testing.assert_array_equal(native_lumbar(np.array([3,3,3,3,3,0]),np.array([-1,0,1,2,3,0])),
                                      [False,True,True,True,False,False])

    def test_path_requires_actual_sacrum_and_three_steps(self):
        f=np.arange(24)
        obs={"frame_ids":f,"frame_lane":np.ones(24),"pose_origin":np.column_stack((-f*3,f*0,f*0)),
             "segment":np.ones(24,int)}
        raw={"frame":f}
        member=np.r_[np.full(6,-1),np.repeat([1,2,3],6)]
        nodes={i:{"s_common":20*i} for i in (1,2,3)}
        anchors=[{"valid":True,"vertices":list(range(6))}]
        c1={"ambiguous":False,"hypotheses":[{"members":[1],"mode":0,"sacrum":0}]}
        cfg={"min_sweep_steps":3}
        evidence,paths=sequence_observations(obs,raw,member,f,nodes,anchors,c1,20,cfg)
        self.assertEqual(evidence[0]["sacrum_frame_count"],{0:6})
        self.assertEqual(paths[0]["nodes"],[(1,5),(2,4),(3,3)])
        for anchor,landmark in (([],c1),(anchors,{**c1,"ambiguous":True})):
            self.assertFalse(sequence_observations(obs,raw,member,f,nodes,anchor,landmark,20,cfg)[1])


if __name__=="__main__":
    unittest.main()
