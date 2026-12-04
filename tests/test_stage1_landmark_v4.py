import unittest
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from workflows.multi_anatomy.stage1_landmark_v4 import hierarchy, side_metrics
from workflows.multi_anatomy.stage1_landmark_v4_geometry import analyze, fit_line, local_frame, relative_side, sequence_hypotheses


class AnatomyGeometryTests(unittest.TestCase):
    def test_midline_requires_two_distinct_positions_and_rejects_outlier(self):
        cfg={"midline_minimum_span_mm":15,"midline_maximum_residual_mm":5}
        self.assertIsNone(fit_line([[0,0,0]],cfg))
        self.assertIsNone(fit_line([[0,0,0],[1,4,0]],cfg))
        line=fit_line([[0,0,2],[1,20,3],[2,40,4],[28,22,4]],cfg)
        self.assertEqual(line["inliers"],[0,1,2])
        self.assertAlmostEqual(line["tangent"][0],.05)

    def test_midline_uncertainty_and_orientation_are_required(self):
        points=np.array([[-15.,10,3],[15,10,3],[0,10,3],[0,60,3]])
        line={"origin":[0,0,0],"tangent":[0,1,0],"uncertainty_mm":2,"bounds":[0,30]}
        pred,probability,_,_=relative_side(points,line,3,4)
        np.testing.assert_equal(pred,[0,1,2,-1])
        np.testing.assert_allclose(probability.sum(1),1)
        unknown,_,_,_=relative_side(points,line,3,4,False)
        np.testing.assert_equal(unknown,[-1]*4)
        stats=side_metrics(np.array([0,1,2,2]),pred)
        self.assertEqual(stats["unknown"],1)
        self.assertAlmostEqual(stats["balanced_accuracy_with_unknown_as_miss"],5/6)

    def test_shared_local_frame_is_rigidly_covariant(self):
        p=np.array([[-4.,0,1],[2,4,5],[3,7,1]])
        basis=np.eye(3)
        rot=Rotation.from_euler("xyz",[30,27,-19],degrees=True).as_matrix()
        expected,_=local_frame(p,basis)
        actual,_=local_frame(p@rot.T+[2,10,-5],basis@rot.T)
        np.testing.assert_allclose(actual,expected,atol=1e-10)

    def test_no_anchor_or_missing_intermediate_support_cannot_assign_level(self):
        cfg={"section_width_mm":6,"anchor_width_fraction":.75}
        sp=[{"index":ix,"point":[0,s,0]} for ix,s in enumerate((18,36,54))]
        self.assertFalse(sequence_hypotheses({"sp":sp,"sacrum":None},cfg)["counting_candidate"])
        profile=[{"center":[0,s,0],"width_mm":w} for s,w in [(0,50),(6,25),(30,25),(36,25)]]
        result=sequence_hypotheses({"sp":sp,"sacrum":{"cranial_bound_mm":0},"profile":profile},cfg)
        self.assertFalse(result["counting_candidate"])
        self.assertTrue(any("gap" in x for x in result["reasons"]))
        self.assertEqual(result["tentative"][0]["if_first_missing"],"L4")

    def test_analyze_returns_both_midline_fits(self):
        cfg=json.loads(Path("experiments/multi_anatomy/stage1_model_b_v4/protocol.json").read_text())
        pts=np.array([[0.,0,1],[1,3,2],[2,6,1]])
        record,_,_=analyze(pts,np.full((3,3),1/3),np.arange(3),np.arange(3),np.eye(3),cfg)
        self.assertIsNone(record["midline"])
        self.assertIsNone(record["geometry_baseline"])

    def test_hierarchy_keeps_measured_neighbor_suppressed_by_original_nms(self):
        pts=np.array([[0.,0,0],[1,0,0],[12,0,0],[13,0,0]])
        ranks=hierarchy(pts,np.array([1.,.9,.8,.7]),
                        {"retrieval_radii_mm":[8],"retrieval_regions":20,"vertices_per_region":4})
        self.assertEqual(ranks["8"]["primary"],[0,2])
        self.assertEqual(ranks["8"]["hierarchical"],[0,1,2,3])
