"""Smoke the feature, measured anchor, matching and scope contracts."""

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from .relations import Relations,fragments,geometry,labeled_pairs
from .decode import candidate,local
from .train import Bank,score_actor
from experiments.multi_anatomy.stage1_v39.structure.archives import index_for,score


def scene(translation):
    level=np.repeat([5,5,3,3],8)
    groups=np.repeat(np.arange(4),8)
    x=np.repeat([75.,74.,15.,14.],8)
    y=np.tile(np.r_[np.linspace(-6,-1,8),np.linspace(1,6,8)],2)
    points=np.column_stack((x,y,np.zeros(32))) + translation
    measured=np.repeat([0,1,0,1],8)
    return dict(xyz=points,part=np.zeros(32,dtype=int),side=measured,membership=groups,
                incumbent_levels=level,vertex_confidence=np.ones(32),vertex_lanes=np.ones(32),
                vertex_observations=np.ones(32))


class AnatomyTests(unittest.TestCase):
    def test_geometry_embedding_and_decoding_translation_contract(self):
        a,b=(fragments(scene(v)) for v in (np.zeros(3),np.array([123.,47.,-88.])))
        edges=np.column_stack(np.triu_indices(len(a.vertices),1))
        np.testing.assert_array_equal(geometry(a,edges),geometry(b,edges))
        np.testing.assert_allclose(a.cloud,b.cloud,atol=1e-7)
        torch.manual_seed(420200)
        model=Relations(True)
        for f in (a,b):
            g=torch.from_numpy(geometry(f,edges))
            cloud=torch.from_numpy(f.cloud)
            output=model(g,cloud,torch.from_numpy(edges))
            torch.testing.assert_close(output,model(g,cloud,torch.from_numpy(edges[:,::-1].copy())))
            self.assertEqual(output.shape,(6,2))
            output.square().mean().backward()
        belongs=np.array([4.,-4.,-4.,-4.,-4.,4.])
        relation=np.column_stack((belongs,-belongs))
        first=candidate(a,relation,100.,25.,30.,3.)[0]
        second=candidate(b,relation,223.,25.,30.,3.)[0]
        np.testing.assert_array_equal(first,second)
        np.testing.assert_array_equal(first,scene(np.zeros(3))["incumbent_levels"])
        self.assertFalse(candidate(a,relation,np.nan,25.,30.,3.)[0].any())

    def test_partial_supervision_and_one_label_per_point(self):
        a=scene(np.zeros(3))
        f=fragments(a)
        truth=a["incumbent_levels"].copy()
        truth[-8:]=-1
        edges,y=labeled_pairs(f,truth)
        self.assertEqual(len(edges),1)
        self.assertEqual(y.tolist(),[[1.,0.]])
        np.testing.assert_array_equal(local(np.zeros(32),a["incumbent_levels"],a,np.nan),a["incumbent_levels"])

    def test_fixed_2mm_domain_and_geometric_side(self):
        a=dict(part=np.array([0,2]),side=np.array([1,0]))
        r=dict(xyz=np.array([[2.,0,0],[2.001,0,0],[8.,0,0]]),part=np.array([0,0,2]),
               owner=np.array([4,4,5]),side=np.array([1,1,2]))
        idx=index_for(np.array([[0.,0,0],[10.,0,0]]),r)
        self.assertEqual(idx.tolist(),[0,-1,1])
        seen,fields,correct=score(a,np.array([4,5]),idx,r)
        self.assertEqual(correct.tolist(),[True,False,True])
        self.assertFalse(fields[2][1])

    def test_clean_bank_rejects_recursive_outer_fit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            fold=dict(fit=["a","b"],validation=["v"],test=["t"])
            actor={k:dict(measured_sha256="matches",upstream_fit=["outside"]) for k in ("a","b","v","t")}
            ancestry=dict(outer_fit=["a","b"],outer_test=["t"],validation=["v"],excluded_source=[],
                          fit_ancestry_recursively_excludes_test_and_case=True,cases=actor)
            labels={k:dict(actor_sha256="matches") for k in actor}
            def manifests():
                for name,body in (("actor_manifest",dict(cases=actor)),("supervision_manifest",dict(cases=labels)),
                                  ("ancestry",ancestry)):
                    (p/(name+".json")).write_text(json.dumps(body))
            manifests()
            Bank(p,fold,fold["fit"],"outer",["v","t"],True,p)
            actor["a"]["upstream_fit"]=["t"]
            manifests()
            with self.assertRaisesRegex(ValueError,"Ancestor training"):
                Bank(p,fold,fold["fit"],"outer",["v","t"],True,p)

    def test_no_measurements_leave_fixed_denominator_unchanged(self):
        output=score_actor({"part":np.empty(0,int)},np.empty(0,int),np.array([-1,-1]),{})
        self.assertEqual(len(output[0]),2)
        self.assertTrue(all(not v.any() for v in (output[0],*output[1],output[2])))


if __name__=="__main__":
    unittest.main()
