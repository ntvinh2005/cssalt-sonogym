"""Coordinator tests for role joins, paired counts and fixed domain geometry."""

import unittest

import numpy as np

from .contracts import identity, role_for, scan_identity
from .statistics import holm,pairs,paired
from experiments.multi_anatomy.stage1_v39.structure.archives import index_for,score
from workflows.multi_anatomy.stage1_model_a_v2 import project,raw_cloud


class Contracts(unittest.TestCase):
    def test_fold_number_cannot_override_identity(self):
        canonical = dict(fold=0, test="x",validation="y",train=list("abcdefg"))
        wrong = dict(canonical, test="y",validation="x")
        with self.assertRaises(ValueError):
            role_for({"split":wrong},canonical)
        self.assertEqual(identity(canonical),identity(role_for({"split":dict(canonical,train=list("gfedcba"))},canonical)))
        scan=dict(scan="s",subject="x",protocol="handheld")
        with self.assertRaises(ValueError):
            scan_identity(scan,dict(scan,protocol="robot_perpendicular"))

    def test_threshold_mask_and_physical_coordinate(self):
        rays=dict(origin=np.array([[100.,200.,300.]]),basis=np.eye(3)[None],lane=np.array([1]),frame=np.array([8]))
        world=project(rays,np.array([20]),np.array([79]),np.array([0]))
        np.testing.assert_array_equal(world,[[102.,200.,310.]])
        raw=raw_cloud(rays,[np.array([[20,20,20]]), np.array([[.46,.1,.47]]), np.array([[.1,.2,.49]])],
                      .45,{},adaptive=False)
        self.assertEqual(raw["frame"].tolist(),[8])
        self.assertEqual(raw["pixel_col"].tolist(),[0])

    def test_fixed_bins_laterality_and_missing(self):
        ref=dict(xyz=np.array([[0.,0.,0.],[1.,0.,0.],[8.,0.,0.]]),part=np.array([0,2,0]),
                 side=np.array([1,2,1]),owner=np.array([2,2,2]))
        actor = dict(part=np.array([0,2]),side=np.array([0,0]))
        ix=index_for(np.array([[0.,0.,0.],[1.,0.,0.]]),ref)
        seen,fields,correct=score(actor,np.array([2,2]),ix,ref)
        np.testing.assert_array_equal(seen,[True,True,False])
        np.testing.assert_array_equal(correct,[False,True,False])
        np.testing.assert_array_equal(fields[2],[False,True,False])

    def test_pairing_bootstrap_and_holm(self):
        with self.assertRaises(ValueError):
            pairs({"one":2},{"two":1})
        x=paired([1,1,1,1])
        self.assertEqual(x["ci95"],[1.,1.])
        self.assertAlmostEqual(x["p_sign_flip"],.125)
        self.assertEqual(holm(dict(robot_perpendicular=.01,handheld=.035,lumbar_joint=None)),
                         dict(robot_perpendicular=.03,handheld=.07,lumbar_joint=None))


if __name__=="__main__":
    unittest.main()
