import json
import unittest

import numpy as np
import torch

from workflows.multi_anatomy.stage1_landmark_model_a import validate_dependencies
from workflows.multi_anatomy.stage1_landmark_model_b import (
    IGNORE, NONE, POSITIVE, PointLandmarks, calibration_curve, loss_for, target_candidates,
)
from workflows.multi_anatomy.stage1_landmark_observability import acquired_footprint, proposal


class LandmarkTests(unittest.TestCase):
    def test_model_a_exposure_excludes_held_out_and_nontraining(self):
        receipt = {"training_side":["a","b"], "training_side_sessions_by_role":{
            r:["a","b"] for r in ("fit","selection","calibration")}}
        validate_dependencies(["a","b"],receipt,"held")
        with self.assertRaisesRegex(ValueError,"dependency"):
            validate_dependencies(["a","b"],receipt,"a")
        receipt["training_side_sessions_by_role"]["selection"].append("held")
        with self.assertRaisesRegex(ValueError,"per-role"):
            validate_dependencies(["a","b"],receipt,"held")

    def test_landmark_classes_preserve_none_and_uncertain(self):
        row = {"observability":"ANNOTATION_UNCERTAIN","patch_base_mm":[[0,0,0]],
               "reference_base_mm":[0,0,0],"annotation":{"level":"L5"}}
        cloud = {"xyz_mm":np.array([[0.,0,0],[0,0,4.]])}
        reference = {"xyz_mm":np.array([[0.,0.,0.]]),"level":np.array([27])}
        cfg={"region_surface_match_mm":2}
        self.assertEqual(target_candidates(row,cloud,reference,cfg)[0],IGNORE)
        row["observability"]="UNOBSERVED"
        self.assertEqual(target_candidates(row,cloud,reference,cfg)[0],NONE)
        row["observability"]="OBSERVED_SUPPORTED"
        state,selected,mass=target_candidates(row,cloud,reference,cfg)
        self.assertEqual(state,POSITIVE)
        np.testing.assert_equal(selected,[0])
        np.testing.assert_equal(mass,[1])
        reference["level"][:]=28
        self.assertEqual(target_candidates(row,cloud,reference,cfg)[0],NONE)

    def test_network_outputs_observed_points_and_none_with_mask(self):
        model=PointLandmarks(2)
        cloud=torch.zeros((12,3))
        self.assertEqual(model(cloud).shape,(13,2))
        target=torch.zeros((13,2))
        self.assertIsNone(loss_for(model,cloud,target))
        target[-1,0]=1
        loss=loss_for(model,cloud,target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.all(model.points[-1].weight.grad[1]==0))

    def test_calibration_receipt_serializes_numpy_boolean_matches(self):
        curve=calibration_curve([(0.6,0.1,np.bool_(True),np.bool_(True)),
                                 (0.3,0.2,np.bool_(False),np.bool_(False))])
        self.assertEqual(curve[50]["matched"],1)
        self.assertEqual(curve[50]["f1"],1.0)
        json.dumps(curve,allow_nan=False)

    def test_projection_does_not_count_nearby_but_out_of_fov(self):
        meta={"calibrated_image_origin_robot_base_mm":[0,0,0],
              "actor_base_to_ee_rotation_columns":np.eye(3).tolist()}
        result=acquired_footprint([meta],np.array([[0.,0,10.],[39.,0,10.],[0.,2,10.]]))
        self.assertEqual(result["frames_near_in_fov"],1)
        self.assertAlmostEqual(result["patch_fraction_near_acquired_planes"],1/3)

    def test_proposal_is_a_measured_native_surface_point(self):
        pts=np.array([[0.,0,0],[1.5,0,0],[3.,0,0],[4.5,0,0]])
        np.testing.assert_equal(proposal(pts,pts[:,0],3),[3,0,0])
