"""Regression tests for Model A V2 geometry, training masks and split boundaries."""

import unittest

import numpy as np
import torch

from workflows.multi_anatomy.stage1_learned_labels import IGNORE
from workflows.multi_anatomy.stage1_model_a_v2 import consensus, losses, model_for, project
from workflows.multi_anatomy.stage1_model_a_v2_data import grouped_splits
from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry, reduction


class ModelAV2(unittest.TestCase):
    def test_detector_retains_depth_plus_none_interface(self):
        x = torch.zeros(2, 1, 32, 24)
        for arm in ("MA1", "MA2", "MA3"):
            y = model_for(arm)(x)
            self.assertEqual(tuple(y.shape), (2, 33, 24))
        self.assertEqual(sum(p.numel() for p in model_for("MA1").parameters()), 23570)

    def test_depth_loss_shares_mask_and_keeps_none_supervision(self):
        logits = torch.zeros((1, 5, 3), requires_grad=True)
        labels = torch.tensor([[1, 4, IGNORE]])
        _, ce, depth = losses(logits, labels, .5, .08)
        grad, = torch.autograd.grad(depth, logits, retain_graph=True)
        self.assertTrue(torch.all(grad[:, :, 1:] == 0))
        grad, = torch.autograd.grad(ce, logits)
        self.assertLess(float(grad[0, 4, 1]), 0)
        self.assertTrue(torch.all(grad[:, :, 2] == 0))
        near = logits.detach().clone()
        far = logits.detach().clone()
        near[0, 1, 0] = far[0, 3, 0] = 8
        self.assertLess(float(losses(near, labels, .5, .08)[2]), float(losses(far, labels, .5, .08)[2]))

    def test_projection_unsigned_archive_columns(self):
        rays = {"origin": np.array([[10., 20., 30.]]), "basis": np.eye(3)[None, :, :]}
        rows = np.array([4, 100, 198], dtype=np.uint16)
        cols = np.array([5, 75, 145], dtype=np.uint16)
        frame = np.zeros(3, dtype=np.int32)
        expected = [[-25, 20, 32], [10, 20, 80], [45, 20, 129]]
        np.testing.assert_array_equal(project(rays, rows, cols, frame), expected)
        np.testing.assert_array_equal(project(rays, rows, cols.astype(np.int32), frame), expected)

    def test_multi_view_corroboration_preserves_strong_returns(self):
        xyz = np.array([[0,0,0], [.5,0,0], [.5,0,0], [.5,0,0], [5,0,0]], dtype=float)
        origin = np.array([[0,0,0], [10,0,0], [10,0,0], [2,0,0], [10,0,0]], dtype=float)
        strong = np.array([True,False,False,False,False])
        kept = consensus(xyz, np.arange(5), np.array([1,2,1,2,2]), origin, strong, 1.5, 5.)
        np.testing.assert_array_equal(kept, [True,True,False,False,False])

    def test_split_isolation_excludes_historical_and_held_anatomies(self):
        d28 = list(range(28))
        old = {"folds": []}
        for i in range(4):
            held = d28[i*7:(i+1)*7]
            old["folds"].append({"fit": sorted(set(d28)-set(held)), "validation": held})
        groups = {"D28":d28, "calibration":list(range(28,32)), "retrospective":list(range(32,44))}
        splits = grouped_splits(old, groups)
        for stage, split in splits.items():
            self.assertEqual(len(split["selection"]), 2)
            self.assertEqual(len(split["calibration"]), 2)
            self.assertEqual(len(set().union(*map(set, split.values()))), sum(map(len,split.values())))
            self.assertTrue(set(split["fit"]) <= set(d28))
            self.assertEqual(len(split["fit"]), 24 if stage=="historical" else 17)

    def test_fixed_domain_charges_missing_geometry_and_wrong_identity(self):
        geometry = Geometry.__new__(Geometry)
        geometry.fixed = {"xyz":np.array([[0.,0.,0.],[4.,0.,0.],[8.,0.,0.]]),
                          "part":np.array([1,1,1]), "owner":np.array([4,4,4]), "side":np.array([1,1,1])}
        prediction = {"xyz_mm": np.array([[0.,0.,0.],[4.,0.,0.]]), "semantic":np.array([1,1]),
                      "level":np.array([4,4]), "side":np.array([1,0])}
        measured, part_level, correct, index = geometry.fixed_result(prediction)
        np.testing.assert_array_equal(measured, [True,True,False])
        np.testing.assert_array_equal(part_level, [True,True,False])
        np.testing.assert_array_equal(correct, [True,False,False])
        np.testing.assert_array_equal(index, [0,1,-1])

    def test_shared_bins_exclude_conflicting_reference_ownership(self):
        xyz = np.array([[0.,0.,0.],[.1,0.,0.],[3.1,0.,0.],[3.5,0.,0.]])
        np.testing.assert_array_equal(reduction(xyz), [0,2])
        np.testing.assert_array_equal(reduction(xyz, [1,2,4,4]), [2])
