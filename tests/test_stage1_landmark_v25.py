"""Lock weight, routing and one-pass recovery invariants."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v25_routing import (
    confidence_route, context_recovery, eligible, evidence, sacrum_input,
)
from workflows.multi_anatomy.stage1_landmark_v91_decoder import decode


class RoutingTests(TestCase):
    def test_region_evidence_and_tiny_mass(self):
        p = np.array([[.31, .14, .11, .44], [.045, .005, 0., .95], [0., 0., 0., 1.]])
        cfg = {"lumbar": .52, "part_given_lumbar": .55, "part": .29}
        valid, part = eligible({"probability": p}, cfg)
        np.testing.assert_array_equal(valid, [True, False, False])
        np.testing.assert_array_equal(part, [0, 0, 0])
        lumbar, conditional, _, _ = evidence(p)
        np.testing.assert_allclose(lumbar, [.56, .05, 0.])
        np.testing.assert_allclose(conditional[1:], [[.9, .1, 0.], [0., 0., 0.]])

    def test_decoder_uses_original_part_weight(self):
        p = np.array([[.31, .14, .11, .44]])
        x = np.zeros((1, 3))
        cfg = {"semantic_min_probability": .60, "bandwidth_mm": [[1., 1., 1.]] * 3}
        call = (np.array([0]), np.zeros((1, 3)), np.zeros((1, 3)),
                np.array([0]), np.array([1]), ["accepted"])
        with patch("workflows.multi_anatomy.stage1_landmark_v91_decoder.discover", return_value=call) as m:
            np.testing.assert_array_equal(decode(x, p, cfg, 1)["membership"], [-1])
            np.testing.assert_array_equal(decode(x, p, cfg, 1, admission=([0], [True]))["membership"], [0])
            np.testing.assert_array_equal(m.call_args.args[2], [.31])
        np.testing.assert_array_equal(p, [[.31, .14, .11, .44]])

    def test_sacrum_extractor_receives_only_compatible_frozen_rows(self):
        p = np.array([[.31, .14, .11, .44], [.1, .1, .1, .7], [.6, .1, .1, .2]])
        pred = {"probability": p, "semantic": p.argmax(axis=1)}
        a = {"semantic": np.array([0, 3, 0])}
        np.testing.assert_array_equal(sacrum_input(pred, a), [[0., 0., 0., 0.], p[1], p[2]])
        np.testing.assert_array_equal(p[0], [.31, .14, .11, .44])

    def test_default_and_explicit_admission_match_without_changes(self):
        p = np.array([[.12, .12, .16, .60]])
        pred = {"xyz_mm": np.zeros((1, 3)), "probability": p, "embedding": np.zeros((1, 8))}
        cfg = {"semantic_min_probability": .6, "m1_units_to_mm": 1}
        base = confidence_route(pred, cfg, 1.)
        new = confidence_route(pred, cfg, 1., threshold=.6)
        for key in ("semantic", "membership", "admitted", "routing"):
            np.testing.assert_array_equal(base[key], new[key])

    def test_context_keeps_seed_and_protects_sacrum(self):
        xyz = np.zeros((6, 3))
        xyz[:, 0] = [0., .5, 1., 1.5, 12., 12.5]
        p = np.array([[.8, .05, .04, .11]] * 3 + [[.31, .12, .10, .47]] * 2 + [[.1, .1, .1, .7]])
        pred = {"xyz_mm": xyz, "probability": p, "embedding": np.zeros((6, 8))}
        seed = {"membership": np.array([0, 0, 0, -1, -1, -1]), "semantic": p.argmax(1),
                "region": np.array([0, 0, 0, 1, 1, 1]), "admitted": np.array([1, 1, 1, 0, 0, 0], bool),
                "routing": np.full(6, "below confidence", dtype="<U32"), "context": np.zeros(6, bool),
                "neighbor_embedding": np.full(6, np.nan), "neighbor_xyz_mm": np.full(6, np.nan),
                "center_instance_id": np.array([0]), "center_part": np.array([0]),
                "center_support": np.array([3]), "centers_xyz_mm": np.zeros((1, 3))}
        cfg = {"bandwidth_mm": [[1., 1., 1.]] * 3, "m1_units_to_mm": 1.}
        policy = {"lumbar": .46, "part_given_lumbar": .52, "part": .26, "embedding_radius": .40,
                  "neighbors": 3, "spatial_radius_mm": 3., "sacrum_core_probability": .65,
                  "sacrum_clearance_mm": 2.5, "maximum_scene_fraction": .50, "maximum_instance_growth": .50}
        output = context_recovery(pred, seed, cfg, 1., policy, spatial=True)
        np.testing.assert_array_equal(output["membership"], [0, 0, 0, 0, -1, -1])
        np.testing.assert_array_equal(output["context"], [0, 0, 0, 1, 0, 0])
        np.testing.assert_array_equal(seed["membership"], [0, 0, 0, -1, -1, -1])
        np.testing.assert_array_equal(output["semantic"], [0, 0, 0, 0, 3, 3])
