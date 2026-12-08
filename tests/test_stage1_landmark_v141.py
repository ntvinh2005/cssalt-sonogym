import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v141_relation import compare_pairs, fit_relation, logits
from workflows.multi_anatomy.stage1_landmark_v141 import caudal_region
from workflows.multi_anatomy.stage1_landmark_v134b_rules import pool_features


class NumberingEvidenceTest(unittest.TestCase):
    def test_caudal_policy_ranks_qualified_regions_by_core_position(self):
        longitudinal = np.array([-80,-70,-60,-55,-47,-98])
        caudal = {"valid":True,"vertices":[0,1,2],"lanes":[1,2],"s":-60}
        cranial = {"valid":True,"vertices":[3,4],"lanes":[1,2,3],"s":-47}
        fragment = {"valid":False,"vertices":[5],"lanes":[1,2],"s":-98}
        self.assertIs(caudal_region([cranial,fragment,caudal],longitudinal,"P1"),caudal)

    def test_competing_starts_share_the_same_candidate_inventory(self):
        evidence = dict(ordinal=1.,same_level=.5,coverage=.9,observations=.95,spacing=1.,
                        absolute=.8,unexplained_caudal=0.)
        hypotheses = [{"labels":{1:5,2:4},"evidence":evidence},
                      {"labels":{1:4,2:3},"evidence":evidence},
                      {"labels":{3:5,2:4},"evidence":evidence}]
        vectors = pool_features(hypotheses)
        self.assertEqual([h["features"][-1] for h in vectors],[.25,.25,0.])
        self.assertTrue(all("features" not in h for h in hypotheses))

    def test_relation_classifier_balances_each_anatomys_pairs(self):
        samples = np.eye(3)
        truth = np.arange(3)
        first = fit_relation([(samples, truth, samples)])
        repeated = fit_relation([(np.repeat(samples, 3, axis=0), np.repeat(truth, 3), samples)])
        np.testing.assert_allclose(first["coef"],repeated["coef"],atol=1e-8)
        np.testing.assert_array_equal(logits(first,samples).argmax(axis=1),truth)
        self.assertEqual(compare_pairs((samples,truth,samples),first)["learned"],
                         [[1,0,0],[0,1,0],[0,0,1]])
