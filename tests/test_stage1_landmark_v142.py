import unittest
from unittest.mock import patch

from workflows.multi_anatomy.stage1_landmark_v134a_rules import probability_free_maps
from workflows.multi_anatomy.stage1_landmark_v135a_rank import raw_order
from workflows.multi_anatomy.stage1_landmark_v142 import label_delta


class FrozenRankingTest(unittest.TestCase):
    def test_cached_completion_keeps_raw_and_propagated_labels_distinct(self):
        rows = [{"id":i,"part":2,"side":None,"track":"SP","s_common":i*28.,
                 "reliability":.9} for i in (1,2,3)]
        top = {"id":0,"score":1.,"labels":{1:5,2:4},"completed":{1:5,2:4,3:4},
               "evidence":{},"sources":["frozen"]}
        with patch("workflows.multi_anatomy.stage1_landmark_v134a_rules.propagate",
                   side_effect=AssertionError("The cautious map was already computed")):
            got = probability_free_maps(rows,[top],{},[],{},[],{}, {},None,
                                         margin=0.,propagation="cautious",best=False,details=False)
        self.assertEqual([(r["level"],r["propagated"]) for r in got["clusters"]],
                         [(5,False),(4,False),(4,True)])
        self.assertEqual(top["labels"],{1:5,2:4})

    def test_ranking_uses_all_twelve_features(self):
        pool = [{"features":[0.]*11+[float(i)],"labels":{i:5},"score":0.,"source":"frozen"}
                for i in (1,2)]
        ranked = raw_order(pool,{"coefficients":[0.]*11+[1.]})
        self.assertEqual([h["labels"] for h in ranked],[{2:5},{1:5}])

    def test_moving_a_cluster_counts_correct_support_on_each_level(self):
        self.assertEqual(label_delta({5:4},{5:5},{"5":[0,0,0,0,3,7]}),(7,3))


if __name__=="__main__":
    unittest.main()
