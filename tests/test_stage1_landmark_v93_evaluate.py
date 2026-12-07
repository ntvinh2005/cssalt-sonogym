import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v93_evaluate import pool_retention, retention_metrics


class RetentionTests(unittest.TestCase):
    def setUp(self):
        labels = [0] * 10 + [1, 2, 3, 4, 4, -1, 0, 0]
        self.reference = {
            "expanded_target": np.array(labels),
            "native_subtype": np.array([0] * 13 + [3, 7] + [0] * 3),
        }
        self.scene = {"references": [
            {"identity": "L4_TP_R", "part": 0, "vertices": np.arange(10), "eligible": True},
        ]}
        self.baseline = {
            "semantic": np.array([0] * 8 + [1, 1, 1, 2, 3, 0, 2, 1, 3, 0]),
            "decoder_eligible": np.array([True] * 12 + [False, True, True, True, False, False]),
        }

    def test_veto_precision_includes_wrongly_routed_and_ignores_unqualified_points(self):
        actor = {key: value.copy() for key, value in self.baseline.items()}
        veto = [0, 8, 13, 15]
        actor["semantic"][veto] = -1
        actor["decoder_eligible"][veto] = False
        result = retention_metrics(self.scene, self.reference, actor, self.baseline)
        overall = result["overall"]
        self.assertEqual(overall["newly_rejected"], 4)
        self.assertEqual(overall["qualified_vetoes"], 3)
        self.assertEqual(overall["qualified_target_removed"], 2)
        self.assertEqual(overall["qualified_correctly_routed_target_removed"], 1)
        self.assertEqual(overall["qualified_other_removed"], 1)
        self.assertEqual(overall["qualified_other_reduction"], .5)
        self.assertEqual(overall["qualified_veto_precision"], 1 / 3)
        self.assertEqual(overall["unqualified_reference_removed"], 1)
        self.assertEqual(overall["newly_rejected_display_unknown"], 4)
        self.assertEqual(result["other_by_native_subtype"]["Lamina"]["newly_rejected"], 1)
        self.assertEqual(result["other_by_native_subtype"]["IAP"]["retained_eligible"], 1)

    def test_separates_lost_support_from_rerouting_and_admission(self):
        actor = {key: value.copy() for key, value in self.baseline.items()}
        actor["semantic"][[0, 1, 2, 16]] = [1, -1, -1, 0]
        actor["decoder_eligible"][[1, 2, 16]] = [False, False, True]
        result = retention_metrics(self.scene, self.reference, actor, self.baseline)
        self.assertEqual(result["overall"]["rerouted_to_other_target_class"], 1)
        self.assertEqual(result["overall"]["newly_admitted"], 1)
        self.assertEqual(result["overall"]["newly_rejected"], 2)
        self.assertEqual(result["per_class"]["TP"]["original_eligible"], 8)
        self.assertEqual(result["per_class"]["TP"]["retained_eligible"], 6)
        lost = result["structure_support"]["TP"]
        self.assertEqual(lost["lost_six_points"], 1)
        self.assertEqual(lost["lost_50_percent"], 0)
        self.assertEqual(lost["lost_identities"][0]["retained_correct_routing"], 5)

    def test_display_abstention_does_not_change_foreground_veto_counts(self):
        actor = {**self.baseline, "display_semantic": self.baseline["semantic"].copy()}
        actor["display_semantic"][17] = -1
        result = retention_metrics(self.scene, self.reference, actor, self.baseline)
        self.assertEqual(result["overall"]["display_unknown"], 1)
        self.assertEqual(result["overall"]["newly_rejected_display_unknown"], 0)
        self.assertEqual(result["overall"]["newly_rejected"], 0)

    def test_pooling_uses_counts_and_preserves_session_of_lost_structure(self):
        actor = {key: value.copy() for key, value in self.baseline.items()}
        veto = [0, 1, 2, 3, 13]
        actor["semantic"][veto] = -1
        actor["decoder_eligible"][veto] = False
        base = retention_metrics(self.scene, self.reference, self.baseline, self.baseline)
        filtered = retention_metrics(self.scene, self.reference, actor, self.baseline)
        pooled = pool_retention({"s0010": {"retention": {"G1": base}},
                                 "s0014": {"retention": {"G1": filtered}}}, "G1")
        self.assertEqual(pooled["overall"]["qualified_other_reduction"], .25)
        self.assertEqual(pooled["overall"]["qualified_veto_precision"], .2)
        self.assertEqual(pooled["structure_support"]["TP"]["lost_50_percent"], 1)
        self.assertEqual(pooled["structure_support"]["TP"]["lost_identities"][0]["session"], "s0014")


if __name__ == "__main__":
    unittest.main()
