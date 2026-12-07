"""Exercise the binary Other head and its frozen measured input boundary."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v81_data import emit, receipt
from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v93_binary import (
    PROTOCOL, case_weights, fit_head, predict_scores, stats, train,
)


class BinaryOtherTest(unittest.TestCase):
    def test_training_stops_if_existing_gate_qualifies(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt(root / "g1_development.json", {
                "protocol_sha256": file_sha256(PROTOCOL), "run_g2": False, "qualifying": ["G1-0.85"],
            })
            with self.assertRaisesRegex(ValueError, "qualifying G1 gate"):
                train(root, root, root, root)
            self.assertFalse((root / "binary_checkpoint.npz").exists())

    def test_equal_class_and_subtype_weights_ignore_unknown(self):
        labels = np.array([0, 0, 1, 2, 3, 4, 4, 4, -1])
        native = np.array([0, 0, 0, 0, 0, 3, 3, 7, 0])
        weights = case_weights(labels, native, 5)
        self.assertEqual(weights[-1], 0)
        np.testing.assert_allclose([weights[labels == code].sum() for code in range(4)], 5 / 24)
        np.testing.assert_allclose([weights[native == code].sum() for code in (3, 7)], 1 / 12)

    def test_unqualified_features_do_not_change_trained_head(self):
        features = np.array([[-2, 0], [-1, 0], [1, 0], [2, 0], [0, 0]], dtype=float)
        labels = np.array([0, 1, 4, 4, -1])
        subtypes = np.array([0, 0, 3, 7, 0])
        scene = {"features": features, "label": labels, "subtype": subtypes}
        initial, initial_trace = fit_head([scene], 2)
        features[-1] = [100000, -100000]
        changed, changed_trace = fit_head([scene], 2)
        for one, two in zip(initial, changed):
            np.testing.assert_array_equal(one, two)
        self.assertEqual(initial_trace, changed_trace)
        self.assertLess(changed_trace[-1], changed_trace[0])

    def test_prediction_reads_actor_features_in_measured_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "features" / "test.npz"
            xyz = np.array([[1, 0, 0], [0, 0, 0], [2, 0, 0]], dtype=np.float32)
            index = np.arange(len(xyz))
            digest = emit(cache, xyz_mm=xyz, vertex_index=index, features=np.ones((len(xyz), 1)),
                          probability=np.tile([.8, .1, .1, 0], (len(xyz), 1)), semantic=np.zeros(len(xyz)))
            receipt(cache.with_suffix(".json"), {"reference_input": False, "actor_array_sha256": digest})
            checkpoint = root / "binary_checkpoint.npz"
            parameters = np.zeros((2, 9))
            parameters[:, 5] = 1
            emit(checkpoint, costs=np.array([2, 5]), center=np.zeros((2, 8)), scale=np.ones((2, 8)),
                 parameters=parameters, platt=np.array([[1, 0], [1, 0]]))
            scores = predict_scores(checkpoint, root, "test")
            self.assertEqual(set(scores), {2, 5})
            np.testing.assert_array_equal(scores[2], scores[5])
            self.assertEqual(scores[2][0], .5)
            self.assertLess(scores[2][1], scores[2][0])
            self.assertGreater(scores[2][2], scores[2][0])

    def test_routed_statistics_separate_preexisting_exclusions(self):
        case = {"label": np.array([0, 0, 0, 4, 4, -1]), "subtype": np.array([0, 0, 0, 3, 7, 0]),
                "tier": np.array([0, 0, 0, 1, 2, 0]), "semantic": np.array([0, 1, 0, 0, 2, 0]),
                "routed": np.array([True, True, False, True, False, True])}
        result = stats([case], [np.array([.3, .8, 1., .9, .95, .9])], eligibility=True)
        decision = result["thresholds"]["0.85"]
        self.assertEqual(decision["rejected_by_reference_class"]["Other"], [1, 1])
        self.assertEqual(decision["rejected_by_reference_class"]["TP"], [2, 0])
        self.assertEqual(decision["genuine_correct_routing"]["TP"], [3, 1, 1])
        self.assertEqual(decision["unknown_reference_rejected"], 1)


if __name__ == "__main__":
    unittest.main()
