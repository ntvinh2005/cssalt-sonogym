"""Verify protected anatomy and source-grounded graph changes."""

import unittest

import numpy as np

from run_stage1_confirmation import read_json
from tests.test_stage1_landmark_v112 import fixture
from workflows.multi_anatomy.stage1_landmark_v12_refine import conservative
from workflows.multi_anatomy.stage1_landmark_v12_train import PROTOCOL
from workflows.multi_anatomy.stage1_multilane_plan import plan


class V12Tests(unittest.TestCase):
    def setUp(self):
        self.settings = read_json(PROTOCOL)["preservation"]

    def test_target_raster_keeps_home_preflight_and_changes_actual_targets(self):
        settings = {"lateral_extent_mm":12,"longitudinal_extent_mm":24,
                    "lane_spacing_mm":3,"sampling_step_mm":3,"nominal_angle_rad":1.57}
        modified = dict(settings,raster_center_mm=[12,-15],raster_angle_delta_rad=.13,raster_reverse=True)
        valid = (lambda *_:True,lambda *_:True)
        home = np.array([50,50])
        self.assertEqual(plan(home,settings,valid,preflight=True),plan(home,modified,valid,preflight=True))
        raster = plan(home,modified,valid,preflight=False)
        self.assertEqual(raster[0]["direction"],"CAUDAL")
        self.assertAlmostEqual(raster[0]["target"][2],1.70)
        self.assertNotEqual(raster[0]["target"][:2],plan(home,settings,valid,preflight=False)[0]["target"][:2])

    def test_one_node_conflict_cannot_fragment_cluster(self):
        base,graph=fixture([1,1,1,1,1,1],[3]*6,[(0,1),(1,2),(3,4),(4,5),(2,3)])
        result,labels,actions,_=conservative(graph,np.array([.99,.99,.99,.99,.01]),self.settings)
        np.testing.assert_array_equal(result,base["membership"])
        self.assertFalse(actions)

    def test_confident_corrector_can_override_original_alternative_probability(self):
        base,graph=fixture([1,1,1,2,2],[4,4,4,7,7],[(0,1),(0,2),(0,3),(0,4),(3,4)])
        p=np.array([.30,.25,.98,.98,.98])
        known=np.array([[.001,.005,.992,0,.002], [.001,.997,.001,0,.001], [.001,.997,.001,0,.001],
                       [.001,.001,.997,0,.001], [.001,.001,.997,0,.001]])
        result,y,ops,_=conservative(graph,p,self.settings,correction=known)
        self.assertEqual(y[0],2)
        self.assertEqual(result[0],result[18])
        self.assertEqual(ops[0]["kind"],"semantic_reassignment")
        self.assertEqual(graph["node_probability"][0,2],.015)
        self.assertEqual(result[-2],-1)

    def test_strong_Other_move_is_explicit_and_requires_opt_in(self):
        base,graph=fixture([1,1,1,2,2],[4,4,4,7,7],[(0,1),(0,2),(3,4)])
        p=np.array([.26,.22,.99])
        known=np.array([[.001,.005,.001,0,.993], [.001,.997,.001,0,.001], [.001,.997,.001,0,.001],
                       [.001,.001,.997,0,.001], [.001,.001,.997,0,.001]])
        fixed,y,_,_=conservative(graph,p,self.settings,correction=known)
        self.assertEqual(y[0],1)
        self.assertGreaterEqual(fixed[0],0)
        result,y,ops,_=conservative(graph,p,self.settings,correction=known,other=True)
        self.assertEqual(y[0],4)
        self.assertEqual(result[0],-1)
        self.assertGreaterEqual(result[6],0)
        self.assertEqual(ops[0]["kind"],"other_reassignment")


if __name__=="__main__":
    unittest.main()
