"""Joint association boundaries and invariant evidence accounting."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v22_graph import propagate
from workflows.multi_anatomy.stage1_landmark_v23 import (
    PROTOCOL,V22,FrozenGraph,canonical,evidence,guard,
)
from workflows.multi_anatomy.stage1_landmark_v23_association import (
    family_weights,group_options,hypothesize,regions,reweight,s1_options,
)
from workflows.multi_anatomy.stage1_landmark_v23_evaluate import classify_mode


class JointAssociationTest(unittest.TestCase):
    def setUp(self):
        self.cfg = read_json(PROTOCOL)
        self.legacy = read_json(V22)
        self.nodes = {i:{"part":p,"side":s,"track":str(p)+str(s),"chain_side":s,
                         "s_common":-26 if i==3 else 0, "point_count":25,
                         "reliability":.8,"median":[-26 if i==3 else 0,0,0]}
                      for i,(p,s) in enumerate(((0,"L"),(1,"R"),(0,"L"),(1,"L")))}
        self.pair = np.array([[[5.,0.,0.],[0.,0.,0.]],[[5.,2.,0.],[0.,2.,0.]]])

    def test_one_landmark_keeps_same_total_log_budget_across_all_members(self):
        base = np.full((4,6),1/6)
        index = {i:i for i in self.nodes}
        for ids in ([0],[0,1],[0,1,2],[0,1,2,2]):
            h = {"cost":.5,"confidence":.9,"family_weights":family_weights(ids,self.nodes)}
            p = evidence(base,index,h,self.legacy)
            delta = np.log(p[:,5]/p[:,4])
            self.assertAlmostEqual(delta.sum(),.4*.9/1.5)
        self.assertEqual(family_weights([0,1,2],self.nodes),{0:.25,2:.25,1:.5})

    def test_duplicate_region_alias_does_not_add_observed_support(self):
        xyz = np.column_stack((np.zeros(12), np.arange(12),np.zeros(12)))
        report = {"valid":True,"anchor_xyz":[0,0,0],"uncertainty_mm":2.}
        r = regions([{**report,"vertices":list(range(10))},{**report,"vertices":list(range(1,11))}],xyz,self.cfg)
        self.assertEqual(len(r),1)
        self.assertEqual(r[0]["aliases"],[0,1])
        h = [{"mode":0,"members":[0,1],"node":0,"cost":.7,"confidence":.8}]
        self.assertAlmostEqual(sum(k["weight"] for k in reweight(h,.25)),.75)

    def test_extra_equivalent_sacrum_does_not_change_group_weight(self):
        h = [{"mode":0,"members":[0],"cost":.7,"confidence":.8},
             {"mode":0,"members":[1],"cost":.7,"confidence":.8}]
        duplicated = h + [{**h[0],"sacrum":14}]
        before = reweight(h,.25)[0]["weight"]
        after = sum(row["weight"] for row in reweight(duplicated,.25) if row["members"]==[0])
        self.assertAlmostEqual(before,after)

    def test_joint_group_respects_existing_edges_and_anatomical_distance(self):
        def edge(i,j):
            return {"nodes":[i,j],"probabilities":[.02]*4+[.84]+[.02]*4}
        opts = {i:{"track":str(n["part"])+n["side"],"cost":.5} for i,n in self.nodes.items()}
        g = group_options(opts,self.nodes,[edge(0,1),edge(0,2),edge(1,3)],25.,self.cfg)
        self.assertTrue(any({0,1,2}==set(ids) for ids in g))
        self.assertTrue(all(3 not in ids or len(ids)==1 for ids in g))

    def test_sacrum_tests_local_contact_and_margin_polarity(self):
        points = np.array([[x,y,0.] for x in (-2,-1,0.) for y in (-2,0,2,4)])
        r = [{"id":0,"aliases":[0],"xyz":points,"center":[0,0,0],"uncertainty_mm":0.}]
        near = s1_options(r,{"local":self.pair},self.cfg)
        far = s1_options(r,{"local":self.pair+[22.,0,0]},self.cfg)
        reversed_ = s1_options(r,{"local":self.pair[:,::-1]},self.cfg)
        self.assertEqual(near[0]["verified_views"],2)
        self.assertEqual(far[0]["verified_views"],0)
        self.assertFalse(reversed_)

    def test_null_replay_matches_frozen_v22_singletons(self):
        edge = {"nodes":[0,1],"probabilities":[.02]*4+[.84]+[.02]*4,"legacy_weight":1.}
        prior = {"prior":{"spacing":25.}}
        h = [{"node":0,"mode":0,"weight":.75,"cost":.5,"confidence":.8}]
        with patch("workflows.multi_anatomy.stage1_landmark_v22_graph.association",return_value=(h,[])):
            original = propagate(self.nodes,[edge],[],prior,[],{},self.legacy)
        newer = FrozenGraph(self.nodes,[edge],[],prior,self.legacy).infer([canonical(h[0])])
        for arm in ("P3","P4","P5"):
            np.testing.assert_allclose(newer["belief"][arm],original["belief"][arm],atol=1e-15,rtol=0)
            np.testing.assert_allclose(newer["null"][arm],original["null"][arm],atol=1e-15,rtol=0)

    def test_missing_landmark_can_never_emit_a_candidate(self):
        called = self.fail
        decision, reason, *_ = guard({},2,2,[],[],False,self.legacy,called)
        self.assertEqual(decision,2)
        self.assertIn("no identity-verified",reason)

    def test_mode_repeated_frames_cannot_outvote_another_lane(self):
        true = [{"lane":1,"identity":"L5-S1"}]*100
        wrong = [{"lane":2,"identity":"L4-L5"}]
        self.assertEqual(classify_mode(true+wrong,self.cfg),("mixed",None,2))
        self.assertEqual(classify_mode(true,self.cfg),("unresolved",None,1))

    def test_actor_keeps_qualification_outside_its_inputs(self):
        source = Path("workflows/multi_anatomy/stage1_landmark_v23.py").read_text()
        self.assertNotIn("reference_part",source)
        self.assertNotIn("candidate_metrics",source)
        self.assertNotIn("/\"evaluator\"/",source)
