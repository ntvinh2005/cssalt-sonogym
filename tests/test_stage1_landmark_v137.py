import unittest
from types import SimpleNamespace

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v136_solver import Evidence
from workflows.multi_anatomy.stage1_landmark_v137_repair import (
    changed, check_map, closed_segment, coherent_start,
)
from workflows.multi_anatomy.stage1_landmark_v137_run import counts_for, select_oracle, settings


class TestLocalRepair(unittest.TestCase):
    def test_crossing_rejected_in_both_directions(self):
        base = {1:5,2:4,3:3}
        self.assertIsNone(closed_segment(base,{2:3,3:3},{3},False))
        self.assertIsNone(closed_segment(base,{2:4,3:4},{3},True))

    def test_unaffected_preserved_and_noop_explicit(self):
        base = {1:5,2:4,3:3,7:3}
        self.assertEqual(closed_segment(base,{3:3,4:3},{3},False),{1:5,2:4,3:3,4:3})
        retained = closed_segment(base,{3:3,4:3},{3},True)
        self.assertEqual(changed(base,retained),{4:(0,3)})
        self.assertEqual(changed(base,base),{})

    def test_uniform_donor_offset(self):
        rows={i:{"reliability":1.} for i in range(4)}
        self.assertFalse(coherent_start({1:5,2:4,3:3},{1:4,2:3,3:2},rows,.75))
        self.assertTrue(coherent_start({1:5,2:4,3:3},{1:5,2:4,3:2},rows,.75))

    def test_physical_validation(self):
        ids = np.array([1,2,3])
        locations = np.array([10.,30.,50.])
        n = SimpleNamespace(
            by_id={i:{"s_common":s,"reliability":1.,"track":"TP-A"} for i,s in zip(ids,locations,strict=True)},
            anchor={"valid":True,"s":0.},prior={"spacing":20.,"gap":10.,"gap_sd":2.},priors={},
        )
        problem = Evidence(ids,locations,np.ones(3),np.zeros(3,dtype=int),
                           np.tri(3,k=-1,dtype=bool),np.zeros((3,3,5)),20.)
        self.assertIsNone(check_map(n,problem,{1:5,2:4,3:3},settings(),5.5)[0])
        self.assertEqual(check_map(n,problem,{1:4,2:5,3:3},settings(),5.5)[0],
                         "within_track_order_or_group_centers")
        n.anchor["valid"]=False
        self.assertEqual(check_map(n,problem,{1:5,2:4,3:3},settings(),5.5)[0],"missing_measured_anchor")

    def test_aggregate_budget_not_per_case_budget(self):
        cases={"a":[{"id":"no-op","correct":20,"damage":0},{"id":0,"correct":33,"damage":2}],
               "b":[{"id":"no-op","correct":20,"damage":0},{"id":0,"correct":30,"damage":1}],
               "c":[{"id":"no-op","correct":20,"damage":0},{"id":0,"correct":24,"damage":1}]}
        self.assertEqual(select_oracle(cases)["correct"],87)
        selection=select_oracle(cases,budget=2)
        self.assertEqual((selection["correct"],selection["damage"]),(74,2))
        self.assertEqual(selection["picked"]["a"]["id"],"no-op")

    def test_exact_transition_counts_for_disagreeing_reference_ownership(self):
        counts={1:[0,0,3,5,0,0],2:[0,0,0,7,0,0]}
        row=counts_for({1:2},{1:3,2:3},counts)
        self.assertEqual((row["correct"],row["gain"],row["damage"],row["net"]),(12,12,3,9))
        self.assertEqual(row["correctly_recovered_unassigned"],7)


if __name__=="__main__":
    unittest.main()
