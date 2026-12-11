import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v134a_rules import anchor_error
from workflows.multi_anatomy.stage1_landmark_v134b_rules import FEATURES, pool_features
from workflows.multi_anatomy.stage1_landmark_v135a_rank import raw_order
from workflows.multi_anatomy.stage1_landmark_v160_graph import optimize, translations
from workflows.multi_anatomy.stage1_landmark_v161_graph import topology
from workflows.multi_anatomy.stage1_landmark_v162 import split
from workflows.multi_anatomy.stage1_landmark_v162_decode import forest, integrate
from workflows.multi_anatomy.stage1_landmark_v162_evaluate import preservation
from workflows.multi_anatomy.stage1_landmark_v162_relation import design, fit, probability, symmetric_logits


def row(i, s=0.):
    return {"id":i,"part":2,"track":"SP","median":[s,0.,0.],"s_common":s,
            "local_midline_mm":0.,"spread_mm":4.,"reliability":.9,
            "point_count":30,"confidence":[.7,.9,1.]}


class SignedRelationTest(unittest.TestCase):
    def test_cranial_direction_and_reversal_and_reference_invariance(self):
        priors={"relations":{},"pool":{},"global":{}}
        a,b=row(0,0.),row(1,30.)
        f,r,g=design({0:a,1:b},[(0,1)],30.,priors)
        np.testing.assert_array_equal(g,design({0:dict(a, reference_level=2),1:dict(b,reference_level=5)},
                                                [(0,1)],30.,priors)[2])
        np.testing.assert_array_equal(f,design({0:dict(a, reference_level=2),1:dict(b,reference_level=5)},
                                                [(0,1)],30.,priors)[0])
        self.assertGreater(g[0,3],g[0,5])
        model=fit({"fitting": (f,r,g,np.array([3]),np.array([True]))},.05,0.)
        np.testing.assert_allclose(probability(symmetric_logits(model,f,r),1),
                                       probability(symmetric_logits(model,r,f),1)[:,::-1])

    def test_fold_isolation_and_fitting_normalization(self):
        with self.assertRaises(ValueError):
            split(["a","b"],["b","c"],["a","b","c"])
        fit_set,held=split(["a","b"],["c"],["a","b","c"])
        self.assertEqual(fit_set,{"a","b"})
        self.assertEqual(held,{"c"})
        feature=np.array([[2.,5.],[4.,7.]])
        model=fit({"a": (feature,feature,0,np.array([4,5]),np.array([True,True]))},.05,0.)
        np.testing.assert_allclose(model["center"],[10/3,19/3])

    def test_fragments_gaps_cycles_unresolved_and_components(self):
        rows={i:row(i,s) for i,s in enumerate((100.,98.,40.,35.,20.,10.))}
        edges=[(0,1),(0,2),(1,2),(3,4),(4,5)]
        probs=np.zeros((5,9))
        probs[0,4]=.99
        probs[1,6]=.97
        probs[2,5]=.95
        probs[3,5]=.99
        probs[4,4]=.5
        groups,reasons=forest(rows,edges,probs,30.,.7)
        self.assertEqual(groups,(((0,0),(1,0),(2,2)),((3,0),(4,1))))
        self.assertEqual(reasons[2],"contradictory cycle")
        self.assertEqual(reasons[4],"below confidence threshold")

    def test_milp_explicit_no_incumbent(self):
        target="workflows.multi_anatomy.stage1_landmark_v160_graph.milp"
        with patch(target,return_value=SimpleNamespace(x=None,status=1,mip_dual_bound=.01)):
            labels,info=optimize({7:.2},{},.01)
        self.assertEqual(labels,{})
        self.assertFalse(info["incumbent"])
        self.assertIsNone(info["value"])

    def test_milp_timeout_with_incumbent_keeps_uncertified_assignment(self):
        target="workflows.multi_anatomy.stage1_landmark_v160_graph.milp"
        answer=SimpleNamespace(x=np.array([1,0,0,0,0,0]),status=1,fun=0.,mip_dual_bound=-.01)
        with patch(target,return_value=answer):
            labels,info=optimize({7:.2},{},.01)
        self.assertEqual(labels,{7:0})
        self.assertTrue(info["incumbent"])
        self.assertFalse(info["certified"])

    def test_legal_lumbar_translations(self):
        n=SimpleNamespace(by_id={0:row(0,52.),1:row(1,20.)},prior={"gap":20.,"gap_sd":5.,"spacing":16.},
                          priors={},cfg={"absolute_anchor_limit":2.})
        opt,selected=translations(((0,0),(1,2)),n,[{"s":0.,"valid":True}],{"anchor_margin":.5})
        self.assertEqual([x["start"] for x in opt],[1,2,3])
        self.assertEqual(selected,3)
        self.assertEqual(anchor_error(20.,5,{"s":0.},n.prior,{}),0.)

    def test_s2_compatibility_and_fallback(self):
        evidence={k:.5 for k in FEATURES[:7]}
        head={"coefficients":np.zeros(9)}
        def h(i,levels):
            return {"id":i,"labels":levels,"completed":levels,"evidence":evidence,"anchor_index":0,
                    "source":"measured","sources":["measured"],"score":0.}
        old=raw_order(pool_features([h(0,{1:4,2:5})]),head)
        baseline={"archived":True}
        after,pool,reason=integrate(None,old,[h(1,{1:3,2:4})],baseline,{1:4,2:5},
                                    [{}],{"head":head,"policy":[2.,"cautious"],"margin_unit":1.})
        self.assertIs(after,baseline)
        self.assertEqual(len(pool),2)
        self.assertIn(reason,("highest S2 candidate is archived","below frozen A1 replacement margin"))

    def test_topology_control_and_exact_point_damage(self):
        rows={i:row(i,30*(i//4)+i%4) for i in range(16)}
        old={"nearest_neighbors":4,"edge_radius_spacing":2.5}
        plan={"local_quota":.4,"graph_radius_spacing":2.5,"minimum_longitudinal_spacing":.55}
        self.assertEqual(len(topology(rows,30,plan,old,"E2")),len(topology(rows,30,plan,old,"E0")))
        self.assertEqual(preservation(np.array([3,5,4]),np.array([5,0,4]),np.array([5,5,4]),
                                      np.array([True,True,False])),{"preserved":0,"damaged":1,"gained":1})
