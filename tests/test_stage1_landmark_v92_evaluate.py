import unittest

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import (
    V91_PROTOCOL, center_footprints, decode_foreground, oracle_probability, semantic_metrics, verify_routing,
)


class ForegroundEvaluationTests(unittest.TestCase):
    def test_oracle_keeps_unknown_geometry_and_qualified_targets(self):
        original = np.array([[.8, .1, .1, 0.], [.1, .8, .1, 0.], [.1, .2, .7, 0.]])
        reference = np.array([4, -1, 2])
        revised = oracle_probability(original, reference)
        np.testing.assert_array_equal(revised[0], [0, 0, 0, 1])
        np.testing.assert_array_equal(revised[1:], original[1:])
        np.testing.assert_array_equal(original[0], [.8, .1, .1, 0.])

    def test_decoder_rejects_accidental_admission_of_other(self):
        cfg = read_json(V91_PROTOCOL)
        with self.assertRaises(ValueError):
            decode_foreground(np.zeros((1, 3)), np.array([4]), np.eye(4)[[1]],
                              np.zeros((1, 8)), cfg, 1.0)

    def test_unknown_and_other_have_distinct_scoring(self):
        target = np.array([0, 0, 2, 4, 4, 4, -1])
        prediction = np.array([0, -1, 4, 4, -1, 1, 1])
        native = np.array([0, 0, 0, 3, 7, 2, 0])
        eligible = np.array([True, False, False, False, False, True, True])
        score = semantic_metrics(target, prediction, native, eligible)
        self.assertEqual(score["qualified"], 6)
        self.assertEqual(score["classes"]["Other"]["recall"], 1 / 3)
        self.assertEqual(score["target_predicted_unknown"], 1)
        self.assertEqual(score["other_predicted_unknown"], 1)
        self.assertEqual(score["unqualified_accepted"], 1)
        self.assertEqual(score["decoder_target_class_precision"], 1 / 2)
        self.assertEqual(score["other_by_native_subtype"]["IAP"]["rejected_as_unknown"], 1)
        self.assertEqual(score["matrix_rows_reference_columns_prediction"][4, 4], 1)
        self.assertEqual(score["matrix_rows_reference_columns_prediction"][4, 5], 1)

    def test_unchanged_density_weights_and_floor_for_new_foreground(self):
        cfg = read_json(V91_PROTOCOL)
        original = {"semantic": np.array([0, 3, 2, 0]),
                    "probability": np.array([[.9, .04, .03, .03], [.3, .2, .1, .4],
                                             [.03, .04, .9, .03], [.9, .04, .03, .03]])}
        actor = {"semantic": np.array([1, 2, 4, -1]),
                 "probability": np.array([[.01, .9, .02, .03, .04], [.04, .03, .9, .02, .01],
                                          [.01, .02, .04, .03, .9], [.7, .1, .05, .1, .05]]),
                 "confidence": np.array([.9, .9, .9, .7]),
                 "rejection": np.array([False, False, False, True]),
                 "decoder_probability": np.array([[0., .9, 0., .1], [0., 0., .6, .4],
                                                  [0., 0., 0., 1.], [0., 0., 0., 1.]])}
        verify_routing(actor, original, cfg)
        actor["decoder_probability"][0] = [0., .8, 0., .2]
        with self.assertRaises(AssertionError):
            verify_routing(actor, original, cfg)

    def test_exact_initial_density_basin_counts_include_unknown(self):
        cfg = read_json(V91_PROTOCOL)
        points = np.array([[0., i / 2, 0.] for i in range(12)])
        labels = np.ones(len(points), dtype=np.int8)
        probability = np.eye(4)[labels]
        embedding = np.column_stack((points / 24, np.zeros((len(points), 5))))
        result = decode_foreground(points, labels, probability, embedding, cfg, 1.0)
        reference = {"expanded_target": np.array([4, -1] + [1] * 10),
                     "native_subtype": np.array([3] + [0] * 11)}
        basins = center_footprints(points, probability, embedding, cfg, 1.0, result, reference)
        self.assertEqual(sum(x["measured"] for x in basins), 12)
        self.assertEqual(sum(x["qualified_other"] for x in basins), 1)
        self.assertEqual(sum(x["unknown_reference"] for x in basins), 1)
        self.assertEqual(sum(x["other_native_subtypes"]["Lamina"] for x in basins), 1)


if __name__ == "__main__":
    unittest.main()
