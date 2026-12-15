import importlib.util
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v34_counting import (
    BONE, GAP, SACRUM, UNKNOWN, observed_oracles, sequential, spatial,
)


class SpatialCountingTest(unittest.TestCase):
    def options(self):
        return {"merge_mm": 5., "maximum_gap_mm": 7.5}

    def test_reverse_pass_does_not_increase_physical_count(self):
        x = np.array([0,4,7,10,14,18,21,25,30,25,21,18,14,10,7,4])
        ev = np.array([SACRUM,SACRUM,GAP,GAP,BONE,BONE,GAP,GAP,BONE,GAP,GAP,BONE,BONE,GAP,GAP,SACRUM])
        assert len(x) == len(ev)
        ordinary = sequential(ev)
        result, tracks = spatial(ev, x, **self.options())
        self.assertGreater(np.max(ordinary), 2)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(result[[2,3,13,14]].tolist(), [1,1,1,1])
        self.assertEqual(result[[6,7,9,10]].tolist(), [2,2,2,2])

    def test_missing_anchor_and_missing_observation_are_abstentions(self):
        result, tracks = spatial([GAP,BONE,GAP], [5,10,15], **self.options())
        self.assertEqual(result.tolist(), [0,0,0])
        self.assertEqual(tracks[0]["reason"], "missing_anchor")
        result, tracks = spatial([SACRUM,GAP,UNKNOWN,BONE,GAP], [0,5,11,25,30], **self.options())
        self.assertEqual(result.tolist(), [0,1,0,0,0])
        self.assertEqual(tracks[-1]["reason"], "coverage_gap")

    def test_oracle_keeps_strict_complete_and_attempted_denominators(self):
        values = observed_oracles(np.array([SACRUM,GAP,BONE,GAP]),np.array([0,1,0,2]),
                                  np.array([0,5,10,15]),np.ones(4,bool),np.array([0]),
                                  {"merge_mm": 5,"max_sweep_discontinuity_mm": 7.5})
        self.assertFalse(values["eligible_complete"])
        self.assertTrue(values["oracle"]["O3"]["partial_exact"])
        self.assertFalse(values["oracle"]["O3"]["exact_sequence"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the SonoGym model runtime")
class SpatialModelTest(unittest.TestCase):
    def test_matched_models_consume_normalized_image_dtype(self):
        import torch
        from workflows.multi_anatomy.stage1_landmark_v34_c3 import C3, image_input
        inputs = image_input(np.arange(150*200).reshape(1,200,150))
        self.assertEqual(inputs.dtype,np.float32)
        batch = torch.from_numpy(np.repeat(inputs[None,:,None],5,axis=1))
        relative = torch.zeros((1,4,12))
        mask = torch.zeros((1,4),dtype=torch.bool)
        for mode in ("C3-SLIDE","C3-Pose","C3-Spatial"):
            with torch.inference_mode():
                self.assertEqual(C3(mode)(batch,relative,mask).shape,(1,3))

    def test_relative_pose_context_is_global_frame_invariant(self):
        from workflows.multi_anatomy.stage1_landmark_v34_c3 import spatial_context
        pts = np.array([[0,0,0],[2,1,0],[5,1,3],[2,-4,0]], dtype=float)
        basis = np.tile(np.eye(3),(4,1,1))
        world = np.array([[0,1,0],[-1,0,0],[0,0,1]])
        valid = [True,True,True,False]
        old = spatial_context(pts,basis,valid)
        changed = spatial_context(pts@world.T + np.array([13.,-7.,3.]),world@basis,valid)
        for a,b in zip(old,changed,strict=True):
            np.testing.assert_allclose(a,b)
        self.assertEqual(old[2][-1].sum(), 0)


if __name__ == "__main__":
    unittest.main()
