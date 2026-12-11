"""Regression checks for V17's geometry, fold isolation and evaluation contracts."""

import unittest

import numpy as np
import torch

from workflows.multi_anatomy.stage1_landmark_v11_model import JointAnatomicalModel,geometry
from workflows.multi_anatomy.stage1_landmark_v17 import mixed_domain,reference_rows
from workflows.multi_anatomy.stage1_landmark_v17_adapt import candidate_preferences,check_fitting_source
from workflows.multi_anatomy.stage1_landmark_v17_data import verify_dependencies
from workflows.multi_anatomy.stage1_landmark_v17_evaluate import shared
from workflows.multi_anatomy.stage1_landmark_v17_update import pair_transitions


class TestModelBV17(unittest.TestCase):
    def test_existing_encoder_and_both_contexts(self):
        model=JointAnatomicalModel()
        self.assertEqual(sum(p.numel() for p in model.parameters()),74648)
        self.assertEqual(model.r2.radii,[4,8,16])
        self.assertEqual(model.r2.context[0].in_features,288)
        self.assertEqual(model.r2.out.out_features,4)
        self.assertEqual(model.m1.dimensions,8)
        inputs=geometry(np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,3]],dtype=float),torch.device("cpu"))
        context=[]
        def capture(_,args):
            context.append(args[0])
        hook=model.r2.context.register_forward_pre_hook(capture)
        with torch.no_grad():
            model.r2(*inputs)
        hook.remove()
        local,avg,maximum=context[0].split(96,dim=1)
        torch.testing.assert_close(avg,local.mean(0).expand_as(local))
        torch.testing.assert_close(maximum,local.amax(0).expand_as(local))

    def test_mixed_pass_covers_both_domains_once_per_pair(self):
        for position in range(28):
            self.assertEqual({mixed_domain(0,position),mixed_domain(1,position)},{"D0","D1"})
        self.assertEqual(sum(mixed_domain(e,p)=="D0" for e in range(36) for p in range(17)),306)

    def test_upstream_lineage_rejects_selection_and_calibration_dependencies(self):
        card={"split":{"fit":["a"],"selection":["b"],"calibration":["c"]}}
        self.assertEqual(verify_dependencies(card,{"a","b","c"},{"h"}),["a","b","c"])
        for case in ("a","b","c"):
            with self.assertRaises(ValueError):
                verify_dependencies(card,{"a","b","c"},{case})

    def test_adaptation_uses_only_omitted_model_b_actors(self):
        p={"splits":{"fold-0":{"fit":["fit"],"outer_fit":["fit","valid"],"held":["held"]}},
           "model_a":{"fold-0":{"dependencies":["fit","valid"]}},
           "archived_jlong":{"training":["held"]}}
        check_fitting_source(p,"fold-0","valid","fold-0","E3")
        for sid,arm in (("fit","E3"),("held","E3"),("valid","E1")):
            with self.assertRaises(ValueError):
                check_fitting_source(p,"fold-0",sid,"fold-0",arm)

    def test_instance_targets_keep_unqualified_points_out(self):
        ref={"truth":np.array([0,0,-1,-2]),"owner":np.array([2,2,-1,0]),
             "part":np.array([1,1,-1,3]),"side":np.array([0,0,-1,-1])}
        rows=reference_rows(ref,np.zeros((4,3)))
        self.assertEqual(rows[0]["identity"],"L2_SAP_L")
        np.testing.assert_array_equal(rows[0]["vertices"],[0,1])
        self.assertFalse(rows[0]["eligible"])

    def test_qualified_observation_split_and_merge(self):
        truth=np.array([0,0,1,1,2,2,-1])
        before=np.array([0,1,1,1,2,2,2])
        after=np.array([0,0,3,3,0,2,0])
        result=pair_transitions(before,after,truth)
        self.assertEqual(result["same_instance_pairs_rejoined"],1)
        self.assertEqual(result["same_instance_pairs_fragmented"],1)
        self.assertEqual(result["cross_instance_pairs_separated"],2)
        self.assertEqual(result["cross_instance_pairs_merged"],2)

    def test_preference_and_shared_damage_frozen_domains(self):
        x=np.array([True,False,True,True])
        y=np.array([True,True,False,False])
        result=shared(x,y,np.array([True,True,True,False]),np.ones(4,bool),np.array([True,True,False,True]))
        self.assertEqual((result["preserved"],result["gained"],result["damaged"]),(1,1,1))
        self.assertEqual(result["lumbar_damaged"],0)
        score=candidate_preferences([{"features":[0.],"completed":{1:2}}],
            {"membership":np.array([1,1,1])},
            {"lumbar":np.array([True,True,False]),"part":np.array([0,0,1]),"owner":np.array([2,3,2])})[0]
        self.assertEqual(score["utility"],.5)


if __name__=="__main__":
    unittest.main()
