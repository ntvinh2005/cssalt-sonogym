from unittest import TestCase

from workflows.multi_anatomy.stage1_landmark_v134a_rules import (
    key_of, local_repairs, probability_free_maps, ranked_pool,
)


PRIOR = {"spacing": 28., "gap": 38., "gap_sd": 6.}
CFG = {"anchor_penalty_scale": .14}


def row(cid, center, track="TP-A", part=0):
    return {"id": cid, "s_common": center, "track": track, "side": None, "part": part,
            "reliability": .9, "vertices": [cid*4], "point_count": 30, "spread_mm": 3.}


def pair(i, j):
    return {"score": 0.}


class VerificationTests(TestCase):
    def test_common_score_does_not_use_generator_scale(self):
        rows = {r["id"]: r for r in (row(1, 38.), row(2, 66.))}
        proposed = {"labels": {1: 5, 2: 4}}
        inputs = [{"source": "old", "score": -200., **proposed},
                  {"source": "new", "score": 1000., **proposed}]
        scored = ranked_pool(inputs, rows, {}, {"valid": True, "s": 0}, PRIOR, CFG, {}, pair)
        other = ranked_pool(inputs[::-1], rows, {}, {"valid": True, "s": 0}, PRIOR, CFG, {}, pair)
        self.assertEqual(len(scored), 1)
        self.assertEqual(scored[0]["score"], other[0]["score"])
        self.assertCountEqual(scored[0]["sources"], ("old", "new"))

    def test_repair_preserves_agreeing_segment(self):
        before = {"labels": {1: 5, 2: 4, 3: 3, 4: 2}}
        options = local_repairs(before, [{"labels": {1: 5, 2: 4, 3: 2, 4: 3}}], 12)
        self.assertTrue(any(key_of(h) == ((1, 5), (2, 4), (3, 2), (4, 3)) for h in options))
        self.assertTrue(all(h["labels"][1] == 5 and h["labels"][2] == 4 for h in options))

    def test_global_shift_disagreement_stays_uncertain(self):
        rows = [row(1, 38.), row(2, 66.)]
        near = [{"id": i, "sources": ["measured"], "score": .8-i*.01, "evidence": {},
                 "labels": {1: 5-i, 2: 4-i}} for i in range(2)]
        def solve(best):
            return probability_free_maps(rows, near, {}, [], {}, [], PRIOR, CFG, pair,
                                         margin=.025, propagation=None, best=best, details=False)
        conservative = solve(False)
        self.assertEqual([r["level"] for r in conservative["clusters"]], [None, None])
        self.assertEqual(conservative["clusters"][0]["alternative_levels"], [4, 5])
        estimate = solve(True)
        self.assertEqual([r["level"] for r in estimate["clusters"]], [5, 4])
        self.assertTrue(all(r["uncertain"] for r in estimate["clusters"]))
