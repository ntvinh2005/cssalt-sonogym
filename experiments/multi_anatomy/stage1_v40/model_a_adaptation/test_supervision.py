"""Check LOSO partition failures and partial annotation loss behavior."""

import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from data import common_args, folds_for, positive_set
observed_loss = runpy.run_path(str(Path(__file__).with_name("train.py")))["observed_loss"]


class Targets(unittest.TestCase):
    def test_overlapping_valid_depths_and_unknown_columns(self):
        raster = SimpleNamespace(valid=np.ones((8, 4), bool), offset=np.zeros(2),
                                 spacing=np.ones(2), scale=.5)
        raster.valid[1, 1] = False
        reference = np.array([[1., .5], [2.5, .5]])
        marked = positive_set(reference, raster)
        self.assertEqual(set(np.flatnonzero(marked[:, 1])), {2, 3, 4, 5, 6})
        self.assertFalse(marked[:, 0].any())
        self.assertFalse(marked[:, 2].any())

    def test_log_mass_and_zero_gradient_of_an_unknown_ray(self):
        logits = torch.zeros((1, 5, 3), requires_grad=True)
        valid = torch.ones((1, 4, 3), dtype=torch.bool)
        target = torch.zeros_like(valid)
        target[:, 1, 1] = True
        target[:, 3, 1] = True
        value = observed_loss(logits, target, valid)
        self.assertAlmostEqual(float(value.detach()), float(np.log(5 / 2)), places=6)
        value.backward()
        self.assertTrue(torch.all(logits.grad[:, :, [0, 2]] == 0))
        self.assertTrue(torch.all(torch.isfinite(logits.grad)))

    def test_nine_subject_loso_no_leakage(self):
        roster = [{"subject_id": f"p{k}"} for k in range(9) for _ in range(2)]
        folds = folds_for(roster)
        self.assertEqual(len(folds), 9)
        for fold in folds:
            self.assertEqual(len(fold["train"]), 7)
            self.assertNotIn(fold["test"], fold["train"])
            self.assertNotIn(fold["validation"], fold["train"])
            self.assertNotEqual(fold["validation"], fold["test"])


if __name__ == "__main__":
    common_args(argparse.ArgumentParser()).parse_args()
    unittest.main(argv=["test_supervision"])
