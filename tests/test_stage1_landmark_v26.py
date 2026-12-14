"""Numerical and supervision invariants for matched J-Long fine-tuning."""

from unittest import TestCase

import numpy as np
import torch
from torch import nn

from workflows.multi_anatomy.stage1_landmark_v26_train import (
    allowed_training, objective_params, reliable_rays, stable_region_loss,
)


class TargetedFineTuneTests(TestCase):
    def test_region_is_balanced_and_unknowns_have_no_gradient(self):
        z=torch.tensor([[1000.,999.,998.,-1000.],[-1000.,-1000.,-1000.,1000.],
                        [1000.,999.,998.,-1000.]],requires_grad=True)
        result=stable_region_loss(z,torch.tensor([0,3,-1]))
        self.assertTrue(torch.isfinite(result))
        result.backward()
        torch.testing.assert_close(z.grad[2],torch.zeros(4))

    def test_region_loss_matches_the_original_probability_sum(self):
        z=torch.tensor([[0.3,1.3,-.2,.8],[.1,.7,.2,-.8],[.2,.4,.9,1.0]],dtype=torch.float64)
        y=torch.tensor([1,2,3])
        p=z.softmax(-1)
        reference=(-torch.log(p[:2,:3].sum(-1)).mean()-torch.log(p[2,3]))/2
        torch.testing.assert_close(stable_region_loss(z,y),reference)

    def test_class_and_frame_agreement_required_for_extra_weight(self):
        raw={"frame":np.array([5,6,5,5,6,7])}
        mapping=np.array([0,0,1,1,2,2])
        ref={"part":np.array([1,3,1]),"owner":np.array([2,0,2])}
        source={"quality":np.full(6,5),"label":np.array([1,1,3,3,1,1]),
                "level":np.array([30,30,25,25,30,29]),"surface_distance_mm":np.full(6,.8)}
        fused={"quality":np.full(3,5),"label":ref["part"],"level":np.array([30,25,30]),
               "surface_distance_mm":np.full(3,.8)}
        policy={"hard_region_maximum_surface_mm":1.,"hard_region_minimum_ray_frames":2}
        mask,n=reliable_rays(raw,mapping,ref,source,fused,policy)
        np.testing.assert_array_equal(mask,[True,False,False])
        np.testing.assert_array_equal(n,[2,1,1])

    def test_anatomy_fold_assignment_is_fail_closed(self):
        plan={"splits":{"f":{"fit":["one"],"inner":["two"],"held":["three"]}}}
        allowed_training(plan,"f","one")
        for sid in ("two","three","historical"):
            with self.assertRaisesRegex(ValueError,"only the sealed fitting set"):
                allowed_training(plan,"f",sid)

    def test_semantic_only_changes_only_the_existing_output_head(self):
        m=nn.Module()
        m.r2=nn.Module()
        m.r2.hidden=nn.Linear(4,8)
        m.r2.out=nn.Linear(8,4)
        m.m1=nn.Linear(12,8)
        options={"semantic":1e-4,"encoder":3e-5,"instance":5e-5}
        groups=objective_params(m,False,options)
        names={n for n,p in m.named_parameters() if p.requires_grad}
        self.assertEqual(names,{"r2.out.weight","r2.out.bias"})
        self.assertEqual(len(groups),1)
        groups=objective_params(m,True,options)
        seen=[p for group in groups for p in group["params"]]
        self.assertEqual(len({id(p) for p in seen}),len(list(m.parameters())))
