"""Checks for offline confusion and shift-only replay."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v133_diagnose import (
    confusion, reference_compatible_path, shift_only,
)


class CaseDiagnosis(unittest.TestCase):
    def test_confusion_keeps_unknown_and_signed_errors_separate(self):
        matrix = confusion([1, 1, 2, 5, 5], [0, 2, 2, 4, 5])
        self.assertEqual(matrix["columns"], (1, 2, 3, 4, 5, "UNKNOWN"))
        np.testing.assert_array_equal(matrix["counts"][0], [0, 1, 0, 0, 0, 1])
        np.testing.assert_array_equal(matrix["row_percentages"][0], [0, 50, 0, 0, 0, 50])
        self.assertEqual(matrix["signed_errors"], {1: 1, 0: 2, -1: 1})

    def test_shift_preserves_unassigned_and_drops_out_of_scope(self):
        base = {"first_level": 5, "positions":[{"level":5}],"latent_positions":[],
                "clusters":[{"id":7,"relative":1,"level":5,"reason_code":"consensus"},
                            {"id":8,"relative":2,"level":4,"reason_code":"propagated"},
                            {"id":9,"relative":2,"level":None,"reason_code":"mixed_level"}]}
        changed = shift_only(base,1)
        self.assertIsNone(changed["first_level"])
        self.assertEqual([(x["id"],x["relative"],x["level"],x["reason_code"]) for x in changed["clusters"]],
                         [(7,1,None,"outside_scope"), (8,2,5,"propagated"), (9,2,None,"mixed_level")])
        self.assertEqual(base["clusters"][0]["level"],5)


    def test_owner_path_keeps_viable_disjoint_prefix(self):
        nodes = [{"center":s,"reward":score,"members":ids,"tracks":["TP-A"],"lanes":[0]}
                 for s,score,ids in [(0,2,[1,7]),(1,1,[2]),(30,1,[3]),(60,1,[4,7])]]
        cfg={"max_gap_steps":3,"min_gap_fraction":.51,"max_gap_fraction":1.59,
             "gap_scale_fraction":.26,"missing_penalty":.5}
        outcome = reference_compatible_path(nodes,[[5],[5],[4],[3]],[5,4,3],{"spacing":30},cfg)
        self.assertTrue(outcome["feasible"])
        self.assertEqual(outcome["group_indices"],(1,2,3))


if __name__=="__main__":
    unittest.main()
