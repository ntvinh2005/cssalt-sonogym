import unittest

from workflows.multi_anatomy.zero_shot_evaluate import summarize


def row(visibility, confidence, extent, distance):
    return {
        "visibility": visibility, "confidence": confidence, "candidate_extent_mm": extent,
        "direct_candidate": confidence >= 0.6232048869132996 and extent <= 6,
        "distance_3d_core_mm": distance, "distance_3d_envelope_mm": distance,
        "distance_2d_visible_mm": (distance if visibility in {"TARGET_VISIBLE", "TARGET_PARTIALLY_VISIBLE"} else None),
    }


class FrozenZeroShotMetrics(unittest.TestCase):
    def test_no_positives_leaves_ap_and_positive_coverage_undefined(self):
        metrics = summarize([row("TARGET_OUT_OF_FOV", .8, 3, 4), row("TARGET_OCCLUDED", .8, 3, 5)])
        self.assertIsNone(metrics["ap"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["fraction_positive_within_2mm"])
        self.assertEqual(metrics["negative_count"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["accepted_occluded"], 1)

    def test_size_filter_preserves_denominators(self):
        rows = [
            row("TARGET_VISIBLE", .9, 6, 1.5),
            row("TARGET_PARTIALLY_VISIBLE", .8, 6.5, 2.5),
            row("TARGET_OUT_OF_PLANE", .75, 7, 4),
            row("VISIBILITY_UNCERTAIN", .8, 4, 6),
        ]
        main = summarize(rows)
        constrained = summarize(rows, True)
        self.assertEqual((main["tp"], main["fp"]), (2, 1))
        self.assertEqual((constrained["tp"], constrained["fp"]), (1, 0))
        self.assertEqual((constrained["positive_count"], constrained["negative_count"]), (2, 1))
        self.assertEqual(constrained["accepted_uncertain"], 1)
        self.assertEqual(constrained["fraction_positive_within_5mm"], .5)
