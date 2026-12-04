import unittest

import numpy as np
import torch

from workflows.multi_anatomy.stage1_landmark_v2 import accepted, classification
from workflows.multi_anatomy.stage1_landmark_v2_data import exact_ray_level, identity
from workflows.multi_anatomy.stage1_landmark_v2_model import LandmarkV2, losses, neighborhood_features


class LandmarkV2Tests(unittest.TestCase):
    def test_neighborhood_features_are_relative_and_keep_vertex_order(self):
        xyz = np.array([[0.,0.,0.],[1.,0.,0.],[4.,3.,0.],[18.,0.,1.]], dtype=np.float32)
        value = neighborhood_features(xyz, [4,8,16])
        translated = neighborhood_features(xyz + [15,-15,15], [4,8,16])
        np.testing.assert_allclose(value, translated, atol=1e-7)
        self.assertEqual(value.shape, (4,39))
        self.assertAlmostEqual(value[-1,12], np.log(2)/5)
        self.assertAlmostEqual(value[0,12], np.log(3)/5)

    def test_echo_part_matching_requires_frame_column_and_depth(self):
        r2 = {"frame":np.array([1,2]),"pixel_col":np.array([4,4]),
              "pixel_row":np.array([15,20]),"level":np.array([27,28])}
        cloud = {"frame":np.array([1,1,2,2]),"pixel_col":np.array([4,5,4,4]),
                 "pixel_row":np.array([17,15,16,20])}
        np.testing.assert_equal(exact_ray_level(cloud,r2),[27,-1,-1,28])
        np.testing.assert_equal(exact_ray_level(cloud,{k:v[:0] for k,v in r2.items()}),[-1]*4)
        self.assertEqual(identity("L5_SP"),(2,1,2))
        self.assertEqual(identity("L4_TP_R"),(0,0,1))

    def test_graph_order_is_antisymmetric_and_geometry_only_is_translation_invariant(self):
        rng = np.random.default_rng(7)
        xyz = torch.from_numpy(rng.normal(size=(40,3)).astype(np.float32)*12)
        feat = torch.from_numpy(neighborhood_features(xyz.numpy(),[4,8,16]))
        cfg={"radii_mm":[4,8,16],"proposals_per_part":4,"proposal_spacing_mm":8,"neighbors_per_point":3,
             "auxiliary_weight":.4,"edge_weight":.3}
        torch.manual_seed(2)
        net=LandmarkV2("V2-C",["L4_SP","L5_TP_L"],cfg)
        pred=net(feat,xyz)
        shifted=net(feat,xyz+torch.tensor([15,-15,15]))
        torch.testing.assert_close(pred["landmark"],shifted["landmark"],atol=3e-5,rtol=0)
        torch.testing.assert_close(pred["edges"],pred["edges"].transpose(0,1)[...,[0,2,1]])
        self.assertEqual(pred["landmark"].shape,(41,2))
        labels=torch.full((40,3),-1,dtype=torch.int8)
        target=torch.zeros((41,2));target[-1,1]=1
        loss, terms=losses(pred,target,labels,cfg)
        self.assertEqual(float(terms["part"]),0.)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_abstention_and_missing_part_denominator(self):
        self.assertFalse(accepted({"anatomical_gate":True,"confidence":.4,"none":.5},.2))
        self.assertFalse(accepted({"anatomical_gate":False,"confidence":.8,"none":.1},.2))
        metrics=classification(np.array([-1,0,0]),np.array([1,1,0]),("TP","SAP"))
        self.assertEqual(metrics["confusion"],[[1,1],[0,0]])
        self.assertIsNone(metrics["per_class"]["SAP"]["f1"])
