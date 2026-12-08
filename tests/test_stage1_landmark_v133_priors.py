import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v133_priors import (
    discrimination, fit_records, pair_evidence, pair_features,
)


def row(cid, part, side, s, y, z, translation=(0, 0, 0)):
    return {
        "id": cid, "part": part, "track": f"{'TP' if part==0 else 'SAP'}-{side}",
        "geometric_side": side, "s_common": s + translation[0],
        "median": (np.array([s, y, z]) + translation).tolist(),
        "local_midline_mm": translation[1], "spread_mm": 8., "point_count": 20,
    }


def pair(s, y, z, translation=(0, 0, 0)):
    return (row(3, 0, "A", 0, -25, 0, translation),
            row(7, 1, "A", s, y-25, z, translation))


def samples():
    records = []
    for sid, diff in enumerate((-2., -1., 1., 2.)):
        for i, step in enumerate((-4., 0., 4.)):
            same = pair(9 + diff + step, 14 + diff, 9 + diff)
            adjacent = pair(25 + diff + step, -7 + diff, -15 + diff)
            distant = pair(-56 + diff + step, -6 + diff, -16 + diff)
            for j, (relation, geometry) in enumerate((("same",same),("adjacent",adjacent),("distant",distant))):
                records.append({**pair_features(*geometry),"anatomy":str(sid), "category":relation,
                                "ids":[i*6+j*2,i*6+j*2+1]})
    return records


class AnatomicalRelationTests(unittest.TestCase):
    def setUp(self):
        self.priors = fit_records(samples())

    def test_longitudinally_close_anatomical_conflict(self):
        first, second = pair(10, -7, -15)
        self.assertGreater(pair_evidence(first,second,self.priors,"longitudinal")["score"],0)
        self.assertLess(pair_evidence(first,second,self.priors,"3d")["score"],0)

    def test_anatomical_evidence_supports_longitudinally_offset_pair(self):
        first, second = pair(22, 14, 9)
        self.assertLess(pair_evidence(first,second,self.priors,"longitudinal")["score"],0)
        self.assertGreater(pair_evidence(first,second,self.priors,"3d")["score"],0)

    def test_translation_order_and_reference_independence(self):
        first, second = pair(14, 14, 9)
        a = pair_evidence(first,second,self.priors)
        c, d = pair(14, 14, 9, (31, -42, 80))
        b = pair_evidence({**d,"arbitrary_reference_level":5},
                          {**c,"arbitrary_reference_level":1},self.priors)
        self.assertEqual(a,b)

    def test_equal_total_weight_per_anatomy(self):
        original = samples()
        duplicated = original+100*[r for r in original if r["anatomy"]=="0"]
        expected = self.priors["relations"]["TP_SAP_same_side"]["same"]
        actual = fit_records(duplicated)["relations"]["TP_SAP_same_side"]["same"]
        np.testing.assert_array_equal(actual["center"],expected["center"])
        np.testing.assert_array_equal(actual["scale"],expected["scale"])
        self.assertGreater(actual["pairs"],expected["pairs"])

    def test_leave_one_anatomy_out_uses_all_fitting_roles(self):
        report = discrimination(samples(),spacing=28.,bootstrap=20)
        self.assertEqual(report["held_groups"],["0","1","2","3"])
        self.assertEqual(report["modes"]["3d"]["all_adjacent"]["anatomies_with_both_classes"],4)
        self.assertEqual(report["modes"]["3d"]["all_adjacent"]["pooled"]["tp"],12)


if __name__=="__main__":
    unittest.main()
