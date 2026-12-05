import unittest

import nibabel as nib
import numpy as np

from workflows.multi_anatomy.stage1_landmark_v5_data import (
    cap_agreement, ray_indices, reject_conflicting_voxels, sample_semantic,
)


class SemanticTransferTests(unittest.TestCase):
    def test_ray_requires_same_frame_col_depth_and_physical_distance(self):
        r2 = {"frame": np.array([2,1]), "pixel_col":np.array([8,8]), "pixel_row":np.array([10,6]),
              "xyz_mm":np.array([[0.,0,0],[0,0,5]])}
        measured = {"frame":np.array([2,1,2,2,3]), "pixel_col":np.array([8,8,9,8,8]),
                    "pixel_row":np.array([13,7,10,10,10]),
                    "xyz_mm":np.array([[0.,0,1.5],[0,0,9],[0,0,0],[0,0,0],[0,0,0]])}
        np.testing.assert_equal(ray_indices(measured,r2,3,1.51),[0,-1,-1,0,-1])

    def test_native_affine_transfer_rejects_points_outside_crop(self):
        sim = np.eye(4)
        sim[:3,3] = [2.,1.,4.]
        crop = sim.copy()
        crop[:3,3] += [2,2,2]
        label = np.zeros((4,4,4),np.uint8)
        label[1,1,1] = 6
        np.testing.assert_equal(sample_semantic(np.array([[3,3,3],[1,3,3]]),sim,label,
                                               np.linalg.inv(crop)),[6,0])

    def test_voxel_conflict_masks_labels_without_removing_vertices(self):
        raw = {"xyz_mm":np.array([[0.,0,0],[.1,0,.1],[1.6,1.7,1.8]])}
        fused = {"xyz_mm":raw["xyz_mm"][[0,2]],"observations":np.array([2,1])}
        lab = {"label":np.array([1,1,2]),"level":np.array([27,28,28]),"quality":np.array([5,5,5])}
        small = {k:v[[0,2]].copy() for k,v in lab.items()}
        np.testing.assert_equal(reject_conflicting_voxels(raw,fused,lab,small,1.5),[True,False])
        np.testing.assert_equal(lab["label"],[-1,-1,2])
        np.testing.assert_equal(small["quality"],[4,5])

    def test_reviewed_cap_remains_independent_of_transfer(self):
        a = {"automatic_proposal":np.array([1,0,2]),"quality":np.array([5,5,3]),"label":np.array([1,0,-1]),
             "r2_index":np.arange(3)}
        table=cap_agreement(a,np.array([[1,0,1],[1,1,0],[2,1,2]]))
        self.assertEqual((table["1"]["agree"],table["1"]["overlap"]),(1,2))
        np.testing.assert_equal(a["label"],[1,-1,-1])
        np.testing.assert_equal(a["reviewed_part"],[1,1,2])
        np.testing.assert_equal(a["quality"],[6,4,3])


class SemanticModelTests(unittest.TestCase):
    def test_encoder_uses_relative_neighbors_and_measured_vertex_indices(self):
        import torch
        from workflows.multi_anatomy.stage1_landmark_v5_model import GeometryEncoder, prepare

        torch.manual_seed(44)
        xyz=np.array([[0.,0,0],[1,0,0],[0,2,0],[0,0,3]],np.float32)
        cfg={"neighbor_ranks":[1,2,3,4]}
        model=GeometryEncoder(3,[4.,8.,16.]).eval()
        scores=model(*prepare("S2",xyz,cfg,"cpu"))
        moved=model(*prepare("S2",xyz+[20.,5.,18.],cfg,"cpu"))
        torch.testing.assert_close(scores,moved)
        xyz[1,0]+=1.25
        other=model(*prepare("S2",xyz,cfg,"cpu"))
        self.assertEqual(tuple(scores.shape),(4,3))
        self.assertGreater(float(torch.max(torch.abs(scores[0]-other[0]))),1e-5)

    def test_unknown_counts_as_miss_without_becoming_other(self):
        from workflows.multi_anatomy.stage1_landmark_v5_model import confusion, mask_targets, metrics

        y=mask_targets(np.array([1,0,4,-1]),[0,1])
        pred=np.array([-1,0,1,0])
        record=metrics(confusion(y,pred,2))
        self.assertEqual(record["confusion"],[[1,0,0],[0,0,1]])
        self.assertEqual(record["balanced_accuracy"],.5)

    def test_duplicate_predicted_regions_and_unlabelled_regions_are_distinct(self):
        from workflows.multi_anatomy.stage1_landmark_v5_evaluate import region_evaluation

        xyz=np.column_stack(([0,1,2,3,5,6,7,8,30,31,32,33],np.zeros((2,12)).T))
        score,ids=region_evaluation(xyz,np.zeros(12,int),np.array([0]*8+[-1]*4),
                                   np.array([27]*4+[28]*4+[-1]*4),np.ones(12,int),[0],
                                   {"region_radius_mm":3.1,"minimum_region_vertices":4,"region_match_iou":.25})
        self.assertEqual(score["0"]["merged_predictions"],1)
        self.assertEqual(score["0"]["unresolved_predictions"],1)
        self.assertNotEqual(ids[0],ids[8])
