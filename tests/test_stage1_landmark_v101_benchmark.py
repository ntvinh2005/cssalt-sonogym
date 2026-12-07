import tempfile
import unittest
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v9_data import FIT
from workflows.multi_anatomy.stage1_landmark_v101_benchmark import load_partitions, target_scene
from workflows.multi_anatomy.stage1_landmark_v101_metrics import anatomies, calibration_selection, estimate, paired


class Stage1V101BenchmarkTests(unittest.TestCase):
    def test_anatomy_bootstrap_preserves_pairs_and_counts(self):
        first = np.array([[90, 100], [0, 10], [0, 0]], float)
        second = np.array([[100, 100], [1, 10], [0, 0]], float)
        result = paired(first, second, draws=100, seed=17)
        self.assertEqual(result["anatomies"], 2)
        self.assertAlmostEqual(result["macro_difference"], .1)
        np.testing.assert_allclose(result["macro_interval_95"], [.1, .1])
        with self.assertRaises(ValueError):
            paired(first, second[::-1], draws=100, seed=17)
        none = estimate(first[-1:], draws=20, seed=17)
        self.assertEqual(none["anatomies"], 0)
        self.assertIsNone(none["macro_interval_95"])

    def test_anatomy_macro_does_not_overweight_more_observed_structures(self):
        result = estimate(np.array([[9, 9], [0, 1]]), draws=100, seed=7)
        self.assertEqual(result["micro"], .9)
        self.assertEqual(result["macro"], .5)
        self.assertEqual(result["anatomies"], 2)

    def test_repeated_visits_are_one_bootstrap_unit(self):
        groups = {p: {"reference": 6, "matched_50": 5, "qualified_purities": [.85]}
                  for p in ("TP", "SAP", "SP")}
        challenge = {p: {key: {"correct": 2, "scored": 3, "eligible": 3}
                         for key in ("adjacent", "disconnected", "neighboring_levels")}
                     for p in groups}
        session = {"anatomy": "s1082", "scores": {"B0": {"groups": groups, "challenges": challenge}}}
        merged = anatomies({"s1082": session, "s1082_recovery": session}, ("B0",))
        self.assertEqual(list(merged), ["s1082"])
        self.assertEqual(merged["s1082"]["scores"]["B0"]["TP"]["reference"], 12)

    def test_calibration_uses_anatomies_with_fixed_preservation_guards(self):
        challenge = {p: {key: {"correct": 1, "scored": 1, "eligible": 1}
                         for key in ("adjacent", "disconnected", "neighboring_levels")}
                     for p in ("TP", "SAP", "SP")}

        def score(strict, merges):
            groups = {part: {"reference": 5, "reference_points": 60, "best_cluster_points": 46,
                             "matched_50": strict, "matched_75": 3, "merged": merges if part == "SP" else 0,
                             "fragmented": 0, "duplicate_pure_predictions": 0, "qualified_purities": [.85]}
                      for part in challenge}
            return {"groups": groups, "challenges": challenge}

        first = {"anatomy": "s5000", "scores": {"B0": score(4, 0), "B1": score(5, 1)}}
        second = {"anatomy": "s5001", "scores": {"B0": score(4, 1), "B1": score(4, 0)}}
        settings = {"maximum_class_coverage_loss": .03}
        failure = calibration_selection({"s5000": first}, ("B0", "B1"), settings)
        self.assertEqual(failure["selected"], "B0")
        self.assertIn("merged", failure["candidates"]["B1"]["failures"])
        cohort = calibration_selection({"s5000": first, "s5001": second}, ("B0", "B1"), settings)
        self.assertEqual(cohort["selected"], "B1")
        self.assertEqual(cohort["candidates"]["B1"]["SP_merge_increases"], 1)

    def test_authorization_requires_nested_prefix_and_keeps_reserved_metadata_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partitions.json"
            new = [f"s{5000 + i}" for i in range(8)]
            fixture = {"fitting": new, "calibration": ["s6000"], "held": ["s6001"],
                       "D8": FIT, "D12": (*FIT, *new[:4]), "D16": (*FIT, *new),
                       "reserved_metadata_only": ["s6999"]}
            receipt(path, fixture)
            roles, subsets = load_partitions(path)
            self.assertEqual(roles["held"], ("s6001",))
            self.assertEqual(len(subsets["D16"]), 16)
            receipt(path, {**fixture, "held": ["s6999"]})
            with self.assertRaisesRegex(ValueError, "reserved"):
                load_partitions(path)
            receipt(path, {**fixture, "D12": (*FIT, *new[-4:])})
            with self.assertRaisesRegex(ValueError, "ordered"):
                load_partitions(path)

    def test_held_reference_requires_sealed_actor_predictions(self):
        with self.assertRaises(PermissionError):
            target_scene(Path("/unavailable"), "s6000", "held", {})
