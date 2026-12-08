import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v136b_rank import (
    calibrated_candidate, consistent, error_categories, preference_rows, signature_set,
)
from workflows.multi_anatomy.stage1_landmark_v136b_run import settings


class ExpandedRankTests(unittest.TestCase):
    def test_equivalent_maps_are_scored_once_in_shared_start_context(self):
        n=SimpleNamespace(by_id={},tracks={},anchor={},prior={},cfg={},priors={},extent=None)
        base={"labels":{"11":5,"12":4},"source":"legacy","features":[0.]*9}
        same={"labels":{11:5,12:4},"source":"global","features":[1.]*9}
        alternative={"labels":{"11":4,"12":3},"source":"global","features":[0.]*9}
        def mock(rows,*_):
            unique={}
            from workflows.multi_anatomy.stage1_landmark_v134a_rules import key_of
            for h in rows:
                unique.setdefault(key_of(h),h)
            return [dict(h,id=i,score=.5,evidence={k:.2 for k in
                    ("ordinal","same_level","coverage","observations","spacing","absolute","unexplained_caudal")})
                    for i,h in enumerate(unique.values())]
        with patch("workflows.multi_anatomy.stage1_landmark_v136b_rank.ranked_pool",side_effect=mock):
            first=consistent(n,{"old":[base],"global":[same,alternative],"expanded":[base,alternative]})
            second=consistent(n,{"old":[same],"global":[base,alternative],"expanded":[same,alternative]})
        self.assertEqual(signature_set(first),signature_set(second))
        self.assertEqual([h["features"] for h in first],[h["features"] for h in second])
        self.assertEqual(first[0]["features"][-1],.25)
        self.assertEqual(first[0]["provenance"],["global","old"])

    def test_preference_sampler_keeps_hard_cross_generator_pairs(self):
        candidates=[
            {"labels":{1:5,2:4},"source":"old","provenance":["old"],"features":[0.]*9,"score":0.},
            {"labels":{1:4,2:3},"source":"global","provenance":["global"],"features":[1.]*9,"score":0.},
            {"labels":{1:5,2:5},"source":"global","provenance":["global"],"features":[.8]*9,"score":0.}]
        counts={"1":[0,0,0,0,0,50],"2":[0,0,0,0,50,0]}
        x,log=preference_rows(candidates,(100,counts),{"coefficients":[1.]*9},settings())
        self.assertGreater(log["global/old"]["hard"],0)
        self.assertGreater(log["global/old"]["shift_pairs"],0)
        self.assertGreater(log["global/old"]["adjacent_pairs"],0)
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertEqual(error_categories(candidates[1],counts),(True,0))

    def test_override_uses_original_raw_identity_on_new_scale(self):
        old={"clusters":[{"id":1,"level":5}]}
        moved={"clusters":[{"id":1,"level":4}]}
        n=SimpleNamespace(apply=lambda *args:moved)
        candidates=[{"labels":{1:4},"score":2.,"provenance":["global"]},
                    {"labels":{1:5},"score":1.8,"provenance":["old"]}]
        no,why=calibrated_candidate(n,candidates,old,{1:5},[],{"margin_unit":.1},{"margin":0.,"override":3.})
        yes,replacement=calibrated_candidate(n,candidates,old,{1:5},[],{"margin_unit":.1},{"margin":0.,"override":1.})
        self.assertIs(no,old)
        self.assertEqual(why,"retained")
        self.assertIs(yes,moved)
        self.assertEqual(replacement,"global")


if __name__=="__main__":
    unittest.main()
