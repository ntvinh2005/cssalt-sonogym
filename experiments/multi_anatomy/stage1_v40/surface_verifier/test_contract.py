"""Fast surface verifier geometry and subject isolation regression checks."""
import unittest

import numpy as np

from prepare import candidate_labels, split_subjects
from fit_verifier import ranking
from fit_verifier import scan_curves, THRESHOLDS


class Raster:
    scale = .5
    offset = np.array([0, 0])
    spacing = np.array([1, 1])

    def prediction(self, row, columns):
        return np.column_stack((row, columns))*.5


class Contract(unittest.TestCase):
    def test_outer_and_inner_isolation(self):
        folds = split_subjects([str(i) for i in range(9)]*2)
        self.assertEqual(len(folds), 9)
        for fold in folds:
            self.assertEqual(len(fold["training"]), 7)
            self.assertEqual(len(set(fold["training"]+[fold["test"], fold["validation"]])), 9)

    def test_untraced_and_ambiguous_candidates_are_unknown(self):
        label = candidate_labels(np.array([4, 8, 12, 12]), np.array([2, 2, 2, 3]),
                                 np.array([[2., 1.]]), Raster())
        np.testing.assert_array_equal(label, [1, -1, 0, -1])

    def test_none_and_surface_point_counts(self):
        candidate = dict(frame=np.array([0, 0, 0]), col=np.array([2, 2, 3]), row=np.array([10, 4, 4]),
                         rank=np.array([0, 1, 1]), bounds=np.array([0, 3]))
        source = dict(offsets=np.array([0, 1]), origin=np.zeros(2), scale=.5,
                      reference=np.array([[2., 1.]]), area=1.0)
        results = scan_curves(source, candidate, {"fusion": np.array([.1, .8, .4]), "operational": None})
        idx = np.argmax(THRESHOLDS >= .5)
        np.testing.assert_array_equal(results["operational"][idx], [1, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(results["fusion"][idx], [1, 1, 1, 1, 1, 1])

    def test_grouped_ties_are_neutral(self):
        output = ranking(np.array([.5, .5, .5, .5]), np.array([0, 1, 0, 1]))
        self.assertEqual(output["ap"], .5)
        self.assertEqual(output["auroc"], .5)


if __name__ == "__main__":
    unittest.main()
