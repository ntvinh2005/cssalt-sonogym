import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v136_run import feasibility, parameters
from workflows.multi_anatomy.stage1_landmark_v136_solver import Evidence, canonical, solve, structural_violations


def fixture():
    centers=np.array([0,2,27,29,62,64.],dtype=float)
    tracks=np.array([0,1,0,1,0,1])
    d=abs(centers[:,None]-centers)
    strong=np.tril((d>14)&(tracks[:,None]==tracks),-1)
    costs=-.40*abs(d[:,:,None]/29.-np.arange(5))
    return Evidence(np.arange(6),centers,np.ones(6)*.9,tracks,strong,costs,29.)


class GlobalAssignmentTests(unittest.TestCase):
    def test_monotone_within_track_and_partitions(self):
        data=fixture()
        violations=structural_violations(data,[3,1,2,2,4,4])
        self.assertTrue(any(v["constraint"]=="strong within-track order" for v in violations))
        found,diagnosis=solve(data,parameters()|{"width":28,"partitions":12})
        self.assertGreater(len(found),1)
        self.assertLessEqual(len(found),12)
        self.assertEqual(len(found),len({tuple(p["slots"]) for p in found}))
        for p in found:
            self.assertFalse(structural_violations(data,p["slots"]))
            self.assertEqual(min(s for s in p["slots"] if s),1)
        self.assertIsNone(diagnosis["exact_bound"])

    def test_internal_empty_slot_is_preserved(self):
        self.assertEqual(canonical(np.array([0,2,2,4,4])).tolist(),[0,1,1,3,3])
        self.assertFalse(structural_violations(fixture(), [1,1,2,2,4,4]))

    def test_full_group_can_be_feasible_generated_and_rejected_absolutely(self):
        base={"structural":{"ids":[0,1,2,3],"longitudinal":[0.,2.,29.,31.],
                           "reliability":[.9]*4,"strong_order":[[2,0],[3,1]]},
              "partitions":[{"indices":[0,1,2,3],"slots":[1,1,2,2]}],
              "legacy_trace":{"group_members":[[0,3]],"group_with_fragments":[[0,3]],"tracks":{},
                              "rows":{},"anchor_valid":False,"anchor_reason":"unsupported"},
              "absolute_trace":[{"absolute_status":"missing measured anchor"}],
              "pools":{"old":[],"global":[],"expanded":[]}}
        result=feasibility(base,{0:5,1:5,2:4,3:4})
        self.assertTrue(result["full_reference_feasible"])
        self.assertTrue(result["full_reference_partition_generated"])
        self.assertEqual(result["generated_relative"]["4"]["clean_max"],2)
        self.assertEqual(result["expanded_absolute"]["exact_level_support"]["4"],0)
        self.assertEqual(result["absolute_rejections"]["missing measured anchor"],1)


if __name__=="__main__":
    unittest.main()
