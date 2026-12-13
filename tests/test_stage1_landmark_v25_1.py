"""Candidate and physical-domain invariants for rerouted numbering."""

from unittest import TestCase

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v18_evaluate import measure
from workflows.multi_anatomy.stage1_landmark_v164_actor import point_signature
from workflows.multi_anatomy.stage1_landmark_v25_1_evaluate import graph_summary, selected_map


class RoutingReplayTests(TestCase):
    def test_candidate_fingerprint_rejects_stale_membership(self):
        level = np.array([2, 2, 0], np.int8)
        pred = {"vertex_index": np.arange(3), "membership": np.array([0, 0, 1]), "level": level}
        card = {"inventory": [{"identity": 1, "completed": {"0": 2},
                               "point_sha256": point_signature(pred["vertex_index"], level)}], "selected_id": 1}
        _, _, labels = selected_map(pred, card)
        self.assertEqual(labels, {0: 2})
        with self.assertRaisesRegex(ValueError, "Candidate points"):
            selected_map({**pred, "membership": np.array([0, 1, 1])}, card)

    def test_arm_local_graph_rejects_missing_cluster(self):
        pred = {"membership": np.array([10, 11, 11])}
        card = {"nodes": [{"id": 10}, {"id": 11}], "edges": [[10, 11]],
                "probabilities": {"learned": [[1.] + [0.] * 8]}}
        prior = {"membership": np.array([1, 2, 2]), "edges": [[1, 2]]}
        self.assertEqual(graph_summary(pred, card, prior)["aligned_edges_retained"], 1)
        with self.assertRaisesRegex(ValueError, "Graph endpoints"):
            graph_summary({"membership": np.array([10, 12, 12])}, card, prior)

    def test_cross_representation_preservation_uses_shared_support(self):
        good = np.array([True, False, True, False])
        d0 = np.array([True, True, False, False])
        e0 = np.array([True, True, False, True])
        matched = np.array([True, True, True, False])
        baseline_matched = np.array([True, False, True, True])
        lumbar = np.array([True, True, True, False])
        r = measure(good, d0, e0, matched, baseline_matched, lumbar)
        self.assertEqual(r["vs_same"]["lumbar"], {"gained": 1, "damaged": 1, "preserved": 1})
        self.assertEqual(r["vs_R0"]["lumbar"], {"gained": 1, "damaged": 0, "preserved": 1})
