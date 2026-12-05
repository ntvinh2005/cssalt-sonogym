import unittest

import numpy as np
import torch

from workflows.multi_anatomy.stage1_landmark_v51_model import RadiusGeometry, hierarchy, radius_neighbors, semantic_loss


class RecoveryTests(unittest.TestCase):
    def test_class_balance_ignores_population_and_missing_class(self):
        logits=torch.tensor([[3.,0,0], [3,0,0], [3,0,0], [2,0,0], [90.,-5,0]], requires_grad=True)
        y=torch.tensor([0,0,0,1,-1])
        loss=semantic_loss(logits,y)
        expected=(torch.nn.functional.cross_entropy(logits[:3],y[:3])+
                  torch.nn.functional.cross_entropy(logits[3:4],y[3:4]))/2
        torch.testing.assert_close(loss,expected)
        loss.backward()
        torch.testing.assert_close(logits.grad[-1],torch.zeros(3))
        self.assertEqual(float(semantic_loss(logits,torch.full((5,),-1))),0.0)

    def test_region_reduction_uses_means_within_class(self):
        x=torch.tensor([[1.,0],[1.,0],[3.,0],[4,0]])
        y=torch.tensor([0,0,0,1])
        region=torch.tensor([0,0,1,0])
        ce=torch.nn.functional.cross_entropy(x,y,reduction="none")
        torch.testing.assert_close(semantic_loss(x,y,regions=region),((ce[:2].mean()+ce[2])/2+ce[3])/2)

    def test_radius_sampling_keeps_self_and_representative_outer_surface(self):
        xyz=np.array([[0.,0,0],[1,0,0],[-1,0,0],[7,0,0],[-14,1,0],[100,0,0]],np.float32)
        ix,d,counts=radius_neighbors(xyz,[4,8,16])
        for n,r in enumerate((4,8,16)):
            np.testing.assert_equal(ix[n][:,0],np.arange(len(xyz)))
            self.assertTrue(np.all(d[n][np.isfinite(d[n])]<=r))
            self.assertEqual(int(np.isfinite(d[n][-1]).sum()),1)
        self.assertIn(4,ix[-1][0])
        self.assertEqual(counts[0].tolist(),[3,4,5])
        m=RadiusGeometry(4,[4,8,16])
        output=m(torch.tensor(xyz),[torch.tensor(v).long() for v in ix],[torch.tensor(v) for v in d])
        self.assertTrue(torch.isfinite(output).all())
        output.square().mean().backward()
        self.assertGreater(float(m.near[0].weight.grad.abs().sum()),0.)

    def test_hierarchical_probability_multiplies_coarse_head(self):
        logits=torch.zeros(3,6)
        p=hierarchy(logits)
        torch.testing.assert_close(p.sum(1),torch.ones(3))
        torch.testing.assert_close(p[:,3],torch.full((3,),.5))
        torch.testing.assert_close(p[:,4],torch.full((3,),.125))

    def test_point_dropout_preserves_semantic_index_alignment(self):
        from workflows.multi_anatomy.stage1_landmark_v5_model import augment

        xyz=np.column_stack((np.arange(30),np.zeros((30,2)))).astype(np.float32)
        lanes=np.repeat([0,1,2],10)
        config={"random_dropout":.25,"lane_dropout_probability":1,"rotate_degrees":0,"jitter_mm":0}
        points,keep=augment(xyz,lanes,np.random.default_rng(11),config)
        np.testing.assert_array_equal(points,xyz[keep])
        self.assertLess(len(points),20)
        self.assertLess(len(np.unique(lanes[keep])),3)
