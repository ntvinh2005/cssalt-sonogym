from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from workflows.multi_anatomy.stage1_landmark_v132_rules import TRACK_FAMILY, tracks
from workflows.multi_anatomy.stage1_landmark_v134a_ordinal import align_tracks, build, independent_tracks


PRIOR = {"spacing": 28.}
OLD = {"minimum_points": 8, "lumbar_levels": 5, "track_duplicate_fraction": .3,
       "max_gap_steps": 3, "min_gap_fraction": .45, "max_gap_fraction": 1.8,
       "gap_scale_fraction": .32, "missing_penalty": .35}


def observations(track, start, coordinates):
    return [{"id": start + i, "track": track, "part": TRACK_FAMILY[track],
             "s_common": s, "point_count": 40, "reliability": .9,
             "vertices": [100 * (start + i)]}
            for i, s in enumerate(coordinates)]


def memberships(path):
    return {cid: item["slot"] for item in path["positions"] for cid in item["members"]}


class OrdinalTrackTests(TestCase):
    def test_close_observations_survive_independent_inference_and_alignment(self):
        data = (observations("TP-A", 1, [0., 28., 35., 62., 90.])
                + observations("SAP-A", 11, [0., 34., 62., 90.])
                + observations("SP", 21, [0., 29., 61., 90.]))
        legacy = tracks(data, PRIOR, OLD)["TP-A"]
        self.assertEqual(memberships(legacy)[2], memberships(legacy)[3])

        independent, alignments = build(data, PRIOR, OLD, {}, None)
        self.assertTrue(any(memberships(p).get(2, 5) < memberships(p).get(3, -1)
                            for p in independent["TP-A"]["hypotheses"]))
        self.assertTrue(any(memberships(p).get(2, 5) < memberships(p).get(3, -1)
                            for p in alignments))

    def test_complementary_track_fills_gap_without_shifting_next_observation(self):
        data = (observations("TP-A", 1, [0., 28., 84., 112.])
                + observations("SAP-A", 11, [0., 28., 56., 84., 112.]))
        independent, alignments = build(data, PRIOR, OLD, {}, None)
        self.assertEqual(independent["TP-A"]["hypotheses"][0]["missing_slots"], [2])
        top = alignments[0]
        self.assertEqual(memberships(top), {1: 0, 2: 1, 3: 3, 4: 4,
                                            11: 0, 12: 1, 13: 2, 14: 3, 15: 4})
        self.assertEqual(top["positions"][2]["tracks"], ["SAP-A"])
        self.assertIn("TP-A", top["positions"][2]["missing_tracks"])

    def test_soft_3d_contradiction_does_not_remove_an_ordinal_alternative(self):
        data = observations("TP-A", 1, [0., 28.]) + observations("SAP-A", 11, [0., 28.])
        independent = independent_tracks(data, PRIOR, OLD, {})
        target = {1: 0, 2: 1, 11: 0, 12: 1}
        with patch("workflows.multi_anatomy.stage1_landmark_v134a_ordinal.pair_evidence",
                   return_value={"score": -20.}) as score:
            options = align_tracks(data, independent, PRIOR, {}, {}, compatibility="3d")
        score.assert_called()
        self.assertTrue(any(memberships(p) == target for p in options))
        alternative = next(p for p in options if memberships(p) == target)
        self.assertLess(alternative["positions"][0]["soft_compatibility"], -.9)

    def test_alignment_preserves_memberships_and_ignores_global_translation(self):
        data = (observations("TP-A", 1, [0., 28., 29., 57.])
                + observations("SAP-A", 11, [0., 29., 58.]))
        original = deepcopy(data)
        independent, alignments = build(data, PRIOR, OLD, {}, None)
        translated = [{**r, "s_common": r["s_common"] + 512.} for r in reversed(data)]
        _, shifted = build(translated, PRIOR, OLD, {}, None)
        self.assertEqual(data, original)
        self.assertEqual(memberships(alignments[0]), memberships(shifted[0]))
        self.assertAlmostEqual(alignments[0]["score"], shifted[0]["score"])
        self.assertTrue(independent["TP-A"]["reverse_hypotheses"])
        for hypothesis in alignments:
            for group in hypothesis["positions"]:
                self.assertEqual(len(group["members"]), len(set(group["tracks"])))
                self.assertTrue(set(group["members"]).isdisjoint(group["duplicate_ids"]))
