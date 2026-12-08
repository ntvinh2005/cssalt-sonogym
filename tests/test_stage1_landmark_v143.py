import unittest
from workflows.multi_anatomy.stage1_landmark_v143 import choose


class AbsoluteVerificationTest(unittest.TestCase):
    def test_disagreeing_qualified_anchors_preserve_ambiguity(self):
        h={"anchor_index":0,"labels":{1:5},"score":1.}
        row=lambda i,d:{"index":i,"first_gain":d,"multi_gain":d,"candidate_admissible":True}
        info={"anchors":[row(0,.9),row(1,-.2)],"omitted_fraction":0.}
        self.assertIsNone(choose([(h,info)],"C2",.2))

    def test_omitted_support_over_budget_preserves_baseline(self):
        h={"anchor_index":0,"labels":{1:5},"score":1.}
        row={"index":0,"first_gain":.9,"multi_gain":.9,"candidate_admissible":True}
        info={"anchors":[row],"omitted_fraction":.26}
        self.assertIsNone(choose([(h,info)],"C1",.2))
        info["omitted_fraction"]=.25
        self.assertIs(choose([(h,info)],"C1",.2),h)
