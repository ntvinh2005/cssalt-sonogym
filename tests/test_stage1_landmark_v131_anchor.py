"""Sacral calibration and geometry regressions for V13.1."""

import numpy as np
import unittest

from workflows.multi_anatomy.stage1_landmark_v131_anchor import anchor_metrics, anchors, bias_stats, support_audit


def original(edge=20.):
    return {"valid": True, "s": edge, "interval": [edge-2, edge+2], "vertices": np.arange(10),
            "lateral": 1., "reason": "original", "anchor_xyz": [edge, 1., 2.]}


class SacrumAnchorTests(unittest.TestCase):
    def test_bias_correction_sign_and_gap_equivalence(self):
        records = [{"anatomy": "one", "predicted_edge": 20, "reference_edge": 5},
                   {"anatomy": "two", "predicted_edge": 23, "reference_edge": 8}]
        correction = bias_stats(records)
        assert correction["bias_mm"] == 15.
        assert correction["loo_corrected"]["median_absolute_error_mm"] == 0.
        old = original()
        s1 = anchors(None, None, None, old, correction, "S1")[0]
        s2 = anchors(None, None, None, old, correction, "S2")[0]
        assert s1["s"] == 5.
        assert s1["interval"] == [3., 7.]
        assert s1["anchor_xyz"] == [5., 1., 2.]
        assert s1["gap_mean_adjustment"] == 0.
        assert s2["s"] == 20.
        assert s2["gap_mean_adjustment"] == -15.
        assert s1["s"] + 40. == s2["s"] + 40. + s2["gap_mean_adjustment"]
        assert old["s"] == 20.
        assert old["interval"] == [18., 22.]


    def test_fitting_bias_excludes_all_inputs_from_held_anatomy(self):
        records = iter([{"anatomy": "one", "predicted_edge": 20, "reference_edge": 10},
                        {"anatomy": "one", "predicted_edge": 30, "reference_edge": 10},
                        {"anatomy": "two", "predicted_edge": 60, "reference_edge": 20}])
        results = bias_stats(records)
        assert results["original"]["scenes"] == 3
        assert [row["training_bias_mm"] for row in results["leave_one_anatomy_out"]] == [40, 40, 15]


    def test_invalid_anchor_keeps_reference_denominator(self):
        rows = [{"predicted": original(), "reference_edge": 19},
                {"predicted": {"valid": False, "s": 19.}, "reference_edge": 19}]
        metrics = anchor_metrics(rows)
        assert metrics["valid_anchors"] == 1
        assert metrics["reference_edges"] == 2
        assert metrics["interval_coverage"] == 1.
        assert metrics["within_5_mm_rate"] == .5


    def test_shape_prefers_broad_caudal_support_to_isolated_cranial_extension(self):
        caudal = np.array([[s, y, 0] for s in np.arange(0., 31., 2.) for y in np.arange(-16., 17., 2.)])
        extension = np.array([[s, y, 0] for s in np.arange(32., 61., 2.) for y in [-2., 0., 2.]])
        cranial = np.array([[s, y, 1] for s in np.arange(72., 111., 2.) for y in np.arange(-16., 17., 2.)])
        xyz = np.concatenate([caudal, extension, cranial])
        probability = np.empty((len(xyz), 4))
        probability[:] = [.02, .02, .02, .94]
        xyz_original = xyz.copy()
        probability_original = probability.copy()
        visits = {"map": np.arange(len(xyz)), "lane": np.searchsorted([-4, 4], xyz[:, 1])}
        hypotheses = anchors(xyz, probability, visits, original(59.), {"bias_mm": 16.}, "shape")
        first = hypotheses[0]
        assert first["source"] == "shape"
        assert 25 <= first["s"] <= 34
        assert np.max(xyz[first["vertices"], 0]) <= 37
        assert first["evidence"]["caudal_width_mm"] >= 25
        assert len(hypotheses) > 1
        assert all(0 <= proposal["cost"] <= 2 for proposal in hypotheses)
        np.testing.assert_array_equal(xyz, xyz_original)
        np.testing.assert_array_equal(probability, probability_original)


    def test_unreliable_sacrum_never_gets_a_fabricated_shape(self):
        xyz = np.zeros((10, 3))
        probability = np.tile([.2, .2, .2, .4], (10, 1))
        hypotheses = anchors(xyz, probability, None, {"valid": False, "vertices": np.array([], int)}, 18., "shape")
        assert len(hypotheses) == 1
        assert not hypotheses[0]["valid"]
        assert "s" not in hypotheses[0]
        with self.assertRaisesRegex(ValueError, "Unknown sacral anchor policy"):
            anchors(xyz, probability, None, original(), None, "wrong")

    def test_support_audit_counts_lumbar_contamination_offline(self):
        xyz = np.column_stack((np.arange(10), np.zeros((10, 2))))
        observed = original(7.)
        predicted = {"anchor": observed, "positions": [{"center": 30., "members": [22]}],
                     "primary": 0, "clusters": [{"id": 23, "relative": None}],
                     "hypotheses": [{"first_level": 5, "cost": 7.}],
                     "reason": "first position inconsistent with sacral spacing"}
        qualified = {**original(4.), "vertices": np.arange(5)}
        refs = {"sacrum": xyz[:, 0] < 5, "lumbar": xyz[:, 0] >= 7}
        audit = support_audit(xyz, predicted, qualified, refs, {"gap": 38.})
        assert audit["signed_error_mm"] == 3.
        assert audit["qualified_sacral_points_in_support"] == 5
        assert audit["qualified_lumbar_points_in_support"] == 3
        assert audit["unresolved_points_in_support"] == 2
        assert audit["qualified_lumbar_vertices_in_cranial_extension"] == 3
        assert audit["rejected_clusters"] == [23]
        assert "reference_edge" not in observed
