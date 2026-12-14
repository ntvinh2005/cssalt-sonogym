"""Protect the V32 whole-map optimization and measured routing boundaries."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v32_oracle import preservation_oracle, scores_against
from workflows.multi_anatomy.stage1_landmark_v32_repair import routing
from workflows.multi_anatomy.stage1_landmark_v32_pilot import matched_rows


class PreservationTest(unittest.TestCase):
    def test_support_removed_is_charged_separately(self):
        old=np.ones(4,bool)
        seen=np.array([True,False,True,True])
        good=np.array([True,False,False,True])
        count=scores_against(good,seen,old,old,np.array([True,True,True,False]))["lumbar"]
        self.assertEqual((count["lost_shared"],count["lost_off_support"],count["lost"]),(1,1,2))

    def test_select_one_complete_map(self):
        cfg={"preservation_percent":99,"catastrophe_percent":20,"strong_percent":75,
             "strong_loss_pp":2,"historical_loss":0,"milp_time_seconds":3}
        def candidate(j,i,damage):
            v={"prior_shared":90,"lost_shared":damage,"lost_off_support":0,
               "old_supported":100,"new_supported":100,"new":j-90+damage,"lost":damage}
            return {"lumbar":j,"mode":"A","id":i,"preserve":{"base":{"full":v,"lumbar":v,
                    "anchor_ok":True,"old_lumbar":90}}}
        scenes=[{"case":sid,"cohort":"D28","den":100,"modes":{"A":{"map_rows":[candidate(90,0,0),candidate(98,1,2)]}}}
                for sid in ("first","second")]
        result=preservation_oracle(scenes,("base",),cfg)
        self.assertEqual(result["status"],"optimal")
        self.assertEqual(result["correct"],180)
        self.assertEqual(len(result["witness"]),2)


class RoutingTest(unittest.TestCase):
    def test_confident_sacrum_is_never_readmitted(self):
        n=10
        p={"xyz_mm":np.column_stack([np.arange(n)*.1,np.zeros((n,2))]),"embedding":np.zeros((n,8)),
           "semantic":np.r_[np.zeros(n-1,int),3],"membership":np.r_[np.zeros(n-1,int),-1],
           "probability":np.tile([.93,.03,.03,.01],(n,1))}
        p["probability"][-1]=[.09,.01,.08,.82]
        cfg={"semantic_top_probability_margin":.18,"sacrum_probability_max_for_reassignment":.45,
             "support_mm":4.,"semantic_cluster_consensus":.65,"readmission_part_floor":.28,"repair_regions":3}
        part,new,_=routing(p,np.zeros(n,int),np.ones(n,int),cfg,True)
        self.assertEqual((part[-1],new[-1]),(3,-1))


class PilotPlanTest(unittest.TestCase):
    def test_matched_plan_uses_only_achieved_contact_poses(self):
        rows=[{"id":i,"lane":i//8,"target":[i,0,1.55],"static_skip_reason":None} for i in range(24)]
        achieved=[{"raster_waypoint_id":i,"contact_ok":i%4!=0,
                   "calibrated_image_origin_robot_base_mm":[90.-i,40.+i%3,10.]} for i in range(24)]
        selected=matched_rows(rows,achieved,90.,40.,12)
        ids=[r["id"] for _,r in selected]
        self.assertEqual(len(set(ids)),12)
        self.assertEqual(len({name for name,_ in selected}),3)
        self.assertTrue(all(i%4 for i in ids))


if __name__=="__main__":
    unittest.main()
