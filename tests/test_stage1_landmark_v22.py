import ast
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import unittest

from workflows.multi_anatomy.stage1_landmark_v22 import score_candidates
from workflows.multi_anatomy.stage1_landmark_v22_graph import (
    FactorTree, association, contrasts, forests, pair_matrix, propagate, routes,
)


CFG = {
    "anchor_cost_limit": 2.5, "association_ambiguous_cost_gap": .35,
    "shared_absolute_nats": .8, "relative_scale": 3., "group_same_level_mix": .15,
    "forest_count": 4, "null_weight": .25, "unresolved_prior": .2,
}


def nodes(n):
    return {i:{"part":i%3,"track":f"track-{i%3}","reliability":1.,"s_common":-6*i,"point_count":20+i}
            for i in range(n)}


def edge(i, j, delta=1):
    p = np.full(9,.0125)
    p[4+delta] = .9
    return {"nodes":[i,j], "probabilities":p, "legacy_weight":1.}


def anchors():
    return [{"valid":False}]


def prior():
    return {"prior":{"spacing":25}}


class PropagationTest(unittest.TestCase):
    def test_exact_tree_marginals_with_higher_order_factor(self):
        rng = np.random.default_rng(22)
        unary = rng.uniform(.1,2.,(4,6))
        phi = rng.uniform(.2,1.,(6,6,6))
        psi = rng.uniform(.2,1.,(6,6))
        factor = FactorTree(range(4), [((0,1,2),phi),((2,3),psi)])
        exact = np.zeros_like(unary)
        for a,b,c,d in product(range(6),repeat=4):
            state = [a,b,c,d]
            w = np.prod(unary[np.arange(4),state])*phi[a,b,c]*psi[c,d]
            exact[np.arange(4),state] += w
        np.testing.assert_allclose(factor.infer(unary),exact/exact.sum(1,keepdims=True))


    def test_signed_direction_relative_shift_and_unresolved_neutrality(self):
        measured = nodes(2)
        forward = pair_matrix(measured,edge(0,1),25,CFG)
        np.testing.assert_allclose(forward[1:5,1:5],forward[2:6,2:6])
        assert forward[2,3] > forward[3,2]
        assert forward[0,4] == forward[4,0] == 1.
        p = np.zeros((2,6))
        p[0,3] = 1
        p[1,:] = 1
        np.testing.assert_equal(np.argmax(FactorTree(measured,[((0,1),forward)]).infer(p)[1,1:])+1,4)


    def test_cycle_is_detected_and_forest_paths_deduplicate(self):
        measured = nodes(4)
        links = [edge(0,1),edge(1,2),edge(2,0)]
        matrices = [pair_matrix(measured,e,25,CFG) for e in links]
        with self.assertRaisesRegex(ValueError,"cycle"):
            FactorTree(measured,[(e["nodes"],p) for e,p in zip(links,matrices,strict=True)])
        trees = forests(measured,links+links[:1],4)
        assert len({frozenset(t) for t in trees}) == len(trees)
        for t in trees:
            assert len(t) == 2
            path,_ = routes(measured,[(links+links[:1])[k] for k in t],0)
            assert 3 not in path
            assert all(len(r)==len(set(r)) for r in path.values())


    def test_missing_landmark_returns_identical_beliefs_and_fallback_scores(self):
        measured = nodes(3)
        result = propagate(measured,[edge(0,1)],anchors(),prior(),[],{},CFG)
        assert result["seed"] is None and not result["hypotheses"]
        for arm in ("P3","P4","P5"):
            m,kl = contrasts(result,arm)
            np.testing.assert_array_equal(m,np.zeros((3,5)))
            np.testing.assert_array_equal(kl,np.zeros(3))
        scores = score_candidates({0:{0:1},1:{0:4,1:3},2:{}},0,measured,result,"P5")
        assert all(row["score"]==0 for row in scores.values())
        assert scores[1]["support"] == {"added":[1],"removed":[],"reassigned":[0]}
        assert scores[2]["support"]["removed"] == [0]


    def test_competing_modes_share_evidence_and_disconnected_nodes_stay_unchanged(self):
        measured = nodes(4)
        a,b = ({"endpoints":np.zeros((2,3)),"preferred":i,"confidence":.9} for i in (0,2))
        def costs(proposed,data,obs,offsets,mode):
            i = next(iter(proposed))
            return {str(data[i]["part"]):.2 if i==obs["preferred"] else 4.},None
        links = [edge(0,1),edge(1,2)]
        with patch("workflows.multi_anatomy.stage1_landmark_v22_graph.family_costs",side_effect=costs):
            hypotheses, _ = association(measured,[a,b],{},anchors(),CFG)
            result = propagate(measured,links,anchors(),prior(),[a,b],{},CFG)
        assert [h["node"] for h in hypotheses] == [0,2]
        np.testing.assert_allclose([h["weight"] for h in hypotheses],[.375,.375])
        assert all(result["route_counts"][i]==1 for i in (0,1,2))
        assert result["route_counts"][3]==0
        effect,info = contrasts(result,"P5")
        assert info[0]>0 and info[1]>0
        assert info[1]<info[0]
        np.testing.assert_allclose(effect[-1],0.,atol=1e-12)


    def test_actor_run_keeps_label_evaluation_out_and_reuses_index_guard(self):
        directory = Path("workflows/multi_anatomy")
        tree = ast.parse((directory/"stage1_landmark_v22.py").read_text())
        actor = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="run")
        calls = [n.func.id for n in ast.walk(actor) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
        assert "scene" in calls
        assert not any("evaluat" in name for name in calls)
        assert not any("evaluator" in n.value for n in ast.walk(actor)
                       if isinstance(n,ast.Constant) and isinstance(n.value,str))
        previous = ast.parse((directory/"stage1_landmark_v21.py").read_text())
        scene = next(n for n in previous.body if isinstance(n,ast.FunctionDef) and n.name=="scene")
        assert any(isinstance(n,ast.Name) and n.id=="point_signature" for n in ast.walk(scene))
