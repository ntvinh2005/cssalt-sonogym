import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v82 import raw_agreement, split_patches
from workflows.multi_anatomy.stage1_landmark_v82_release import consensus, historical_v8_pairs


class DenseReferenceTests(unittest.TestCase):
    def test_two_readers_accept_only_shared_point_indices(self):
        patch={"vertices":[10,20,30,40]}
        reviews={"A":{"accept":"all"},"B":{"accept":[20,40]}}
        self.assertEqual(consensus(patch,reviews),([20,40],[10,30],[10,20,30,40]))
        self.assertEqual(consensus(patch,{"A":{"accept":[20]}}),([],[],[20]))
        with self.assertRaises(ValueError):
            consensus(patch,{"A":{"accept":[99]}})

    def test_ray_agreement_uses_true_distinct_frames_lanes_and_rejects_conflicts(self):
        mapping=np.array([0,0,0,1,1,2,2])
        ass=np.array([4,4,4,4,8,8,8])
        rep=np.array([4,4,8,0])
        valid=np.array([1,1,1,1,1,1,0],bool)
        f=np.array([1,1,2,1,2,9,11])
        lane=np.array([5,5,6,5,6,2,3])
        conflict,contradiction,frame_count,lane_count=raw_agreement(mapping,4,valid,ass,rep,f,lane)
        np.testing.assert_array_equal(conflict,[False,True,False,False])
        np.testing.assert_array_equal(contradiction,[False,True,False,False])
        np.testing.assert_array_equal(frame_count,[2,1,1,0])
        np.testing.assert_array_equal(lane_count,[2,1,1,0])

    def test_patches_never_cross_owner_side_or_part_and_never_drop_points(self):
        x=np.array([[0,0,0],[1,0,0],[1,1,0],[1,2,0],[2,2,0],[8,0,0]],float)
        part=np.array([1,1,1,1,2,1])
        owner=np.array([27,27,28,27,27,27])
        side=np.array([0,0,0,1,0,0])
        cfg={"measured_connectivity_mm":4,"max_review_patch_span_mm":18}
        rows=list(split_patches(x,np.ones(6,bool),part,owner,side,cfg))
        self.assertEqual(sorted(np.concatenate([z[3] for z in rows])),list(range(6)))
        self.assertEqual(len(rows),5)
        np.testing.assert_array_equal(rows[0][3],[0,1])

    def test_long_component_is_bounded_for_inspection(self):
        x=np.column_stack((np.arange(35.),np.zeros((35,2))))
        rows=list(split_patches(x,np.ones(35,bool),np.zeros(35),np.ones(35)*29,np.ones(35),
                                {"measured_connectivity_mm":4,"max_review_patch_span_mm":18}))
        self.assertEqual(sum(len(q[3]) for q in rows),35)
        self.assertTrue(all(np.ptp(x[q[3],0])<=18 for q in rows))

    def test_original_v8_pair_comparator_keeps_three_reference_point_minimum(self):
        xyz=np.column_stack((np.arange(10.),np.zeros((10,2))))
        truth=np.array([0,0,0,-2,0,0,0,-1,0,0])
        actor=[{"part":1,"vertices":at} for at in ([0,1,2,3],[4,5,6,7],[8,9])]
        refs=[{"identity":"L5_SAP_R"}]
        self.assertEqual(historical_v8_pairs(xyz,truth,refs,actor),
                         [{"part":"SAP","target":"same","identities":["L5_SAP_R","L5_SAP_R"]}])


if __name__=="__main__":
    unittest.main()
