import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v135a_rank import differences, fit, raw_order, scale_diagnostics
from workflows.multi_anatomy.stage1_landmark_v135a_synthetic import variant


def scene():
    clusters = []
    counts, owners, centers = {}, {}, {}
    for i in range(5):
        x=30.*i
        row={"id":i,"part":i%3,"median":[x,10.,5.],"quantiles":[[x+q,10.,5.] for q in (-3,-1,0,1,3)],
             "point_count":30,"weight":.85,"extent":[6.,1.,1.],"density_points_mm3":.5,"cohesion_mm":1.,
             "side_offset_mm":10.,"chain_side":"L","vertices":list(range(30*i,30*(i+1)))}
        clusters.append(row)
        levels=[0]*6
        levels[5-i]=30
        counts[str(i)]=levels
        owners[str(i)]=5-i
        centers[str(5-i)]={str(i%3):x}
    edge={"valid":True,"s":-28.,"interval":[-34.,-22.],"anchor_xyz":[-28.,0.,0.]}
    actor={"JH":{"rows":clusters,"anchor":edge}}
    ref={"owners":{"JH":owners},"counts":{"JH":counts},"centers":centers,
         "reference_edge":edge,"qualified_targets":160}
    return actor,ref


class SyntheticTests(unittest.TestCase):
    def generate(self, kind, role="fit"):
        a,r=scene()
        return variant(a,r,"JH","example",9,735,{"spacing":[23.,38.],"offset":4.,"anchor":8.},
                       role=role,split="test",kind=kind)

    def test_determinism_and_role(self):
        self.assertEqual(self.generate("geometry"),self.generate("geometry"))
        self.assertNotEqual(self.generate("geometry")[-1]["seed"],self.generate("geometry","stress")[-1]["seed"])
        actor, ref, meta=self.generate("geometry")
        self.assertTrue(meta["plausible_anatomy"])
        self.assertEqual(scene()[1]["owners"],ref["owners"])
        self.assertEqual(ref["qualified_targets"],160)
        self.assertNotEqual(scene()[0]["JH"]["rows"],actor["rows"])

    def test_removal_and_duplicates_preserve_accounting(self):
        _, ref, _=self.generate("internal_level")
        self.assertEqual(ref["qualified_targets"],130)
        actor,ref,info=self.generate("duplicate")
        self.assertEqual(ref["qualified_targets"],160)
        self.assertEqual(sum(sum(i) for i in ref["counts"]["JH"].values()),150)
        origin=info["operations"]["duplicate"]["cluster"]
        copy=info["operations"]["duplicate"]["descendant"]
        self.assertEqual(ref["owners"]["JH"][str(origin)],ref["owners"]["JH"][str(copy)])
        v={r["id"]:r["vertices"] for r in actor["rows"]}
        self.assertFalse(set(v[origin])&set(v[copy]))

    def test_ranker_balances_sources_and_parents(self):
        x=np.ones((3,9))
        h=fit({"first":{"real":[x],"observations":[x,x]},
               "second":{"real":[x],"observations":[x]*10}},.05,.25)
        for row in h["parents"].values():
            self.assertEqual(row["observations"]["weight"],.25)
            self.assertEqual(row["real"]["weight"],.75)

    def test_linear_score_avoids_sigmoid_saturation(self):
        pool=[{"features":[value]*9,"labels":{0:label},"source":"fixture","score":0.} for value,label in ((1.,5),(.99,4))]
        rank=raw_order(pool,{"coefficients":[20.]*9})
        trace=scale_diagnostics(rank)
        self.assertEqual(rank[0]["labels"][0],5)
        self.assertGreater(trace["raw_gap"],1.)
        self.assertEqual(trace["sigmoid_gap"],0.)
        self.assertEqual(differences([dict(x,utility=i) for i,x in enumerate(pool)]).shape,(1,9))


if __name__=="__main__":
    unittest.main()
