"""Regression checks for matched sampling and validation checkpoint routing."""

from collections import Counter
import unittest

from .train import best_epoch, plan


class WindowBank:
    def roster(self, fold, role):
        self.fold = fold
        return {"fit": ("a","b","c"), "validation": ("d",), "test": ("e",)}[role]

    def frame_count(self, case):
        return len(case)*200


class TrainingContract(unittest.TestCase):
    def test_repeat_arms_use_the_same_fitting_only_stream(self):
        bank = WindowBank()
        fit, val = plan(bank, 0, 43043, 5, 8, 4, False)
        again, _ = plan(bank, 0, 43043, 5, 8, 4, False)
        self.assertEqual(fit, again)
        by_case = Counter(case for epoch in fit for step in epoch for case, _ in step)
        self.assertEqual(set(by_case), set(bank.roster(0, "fit")))
        self.assertLessEqual(max(by_case.values())-min(by_case.values()), 1)
        self.assertEqual([case for case, _ in val], ["d"])

    def test_patience_and_earliest_tie(self):
        rows = [dict(updates=i+1, validation_total=score)
                for i, score in enumerate([5., 3., 3., 4., 2.])]
        self.assertEqual(best_epoch(rows, 1, 2), 1)
        self.assertEqual(best_epoch(rows, 5, 2), 4)


if __name__ == "__main__":
    unittest.main()
