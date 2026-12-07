"""Regression checks for supported numbering and exact actor exports."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v13_evaluate import maps, point_counts
from workflows.multi_anatomy.stage1_landmark_v13_review import numerical
from workflows.multi_anatomy.stage1_landmark_v13_rules import PROTOCOL, align, label, numbering


def cluster(key, family, position, hand="R", extent=4):
    y=15 if hand=="R" else -15
    x=np.asarray([position,y,0.])
    return {"id":key,"part":family,"median":x,"point_count":100,"chain_side":hand,
            "side":hand if family<2 else None,"weight":.85,
            "quantiles":np.vstack([x+e*np.array([1,0,0]) for e in (-extent/2,-1,0,1,extent/2)])}


class Counting(unittest.TestCase):
    def setUp(self):
        self.config=read_json(PROTOCOL)
        self.prior={"spacing":30.,"offset":[0.,0.,0.],"gap":40.,"gap_sd":8.}
        self.anchor={"valid":True,"s":0.,"interval":[0.,0.],"vertices":np.array([],int)}

    def solve(self, rows, rule="C3", anchor=None):
        return label(rows,self.anchor if anchor is None else anchor,self.prior,self.config,rule,.75)

    def test_bilateral_members_stay_separate_at_one_level(self):
        rows=[cluster(0,0,40,"L"),cluster(1,0,42),cluster(2,0,70)]
        before=self.solve(rows,"C1")
        self.assertEqual([x["level"] for x in before["clusters"]],[5,5,4])
        self.assertEqual(len(before["positions"]),2)
        self.assertEqual(set(before["positions"][0]["members"]),{0,1})

    def test_secondary_recovers_missing_primary_observation(self):
        centers=[40,70,100,130,160]
        for missing in (0,1):
            rows=[cluster(i*3+p,p,x) for i,x in enumerate(centers) for p in (0,1)
                  if i!=2 or p!=missing]
            single=self.solve(rows,("C1","C2")[missing])
            fused=self.solve(rows)
            self.assertEqual(len(single["positions"]),4)
            self.assertEqual(len(fused["positions"]),5)
            self.assertEqual(next(r["level"] for r in fused["clusters"] if r["id"]==6+(1-missing)),3)

    def test_missing_both_families_leaves_empty_slot(self):
        centers=[40,70,130,160]
        rows=[cluster(i*3+p,p,x) for i,x in enumerate(centers) for p in (0,1)]
        result=self.solve(rows)
        self.assertEqual([p["slot"] for p in result["positions"]],[0,1,3,4])
        self.assertEqual(sorted({q["level"] for q in result["clusters"]}),[1,2,4,5])

    def test_ambiguous_start_and_unreliable_sacrum_abstain(self):
        q=[{"center":55.,"slot":0},{"center":85.,"slot":1}]
        _,first,_=numbering(q,self.anchor,self.prior,"C3",.75)
        self.assertIsNone(first)
        no_anchor={**self.anchor,"valid":False}
        result=self.solve([cluster(0,0,40),cluster(1,0,70)],anchor=no_anchor)
        self.assertTrue(all(x["level"] is None for x in result["clusters"]))
        self.assertEqual(len(result["positions"]),2)

    def test_duplicate_and_long_ambiguous_cluster_do_not_add_levels(self):
        rows=[cluster(0,0,40),cluster(1,0,70),cluster(2,0,100),
              cluster(3,0,71),cluster(4,1,85,extent=60)]
        result=self.solve(rows,"C1")
        self.assertEqual(len(result["positions"]),3)
        self.assertEqual(sum(x["duplicate"] for x in result["clusters"]),1)
        self.assertTrue(result["clusters"][-1]["outlier"])

    def test_order_and_id_permutation(self):
        rows=[cluster(0,0,40),cluster(1,0,70),cluster(2,1,70),cluster(3,1,100)]
        before=[v["level"] for v in self.solve(rows)["clusters"]]
        changed=[{**r,"id":31-r["id"]} for r in rows]
        after=[v["level"] for v in self.solve(changed)["clusters"]]
        self.assertEqual(before,after)
        self.assertEqual(align([0,20,40],[2,41],5),[(0,0),(2,1)])

    def test_fixed_measured_indices_and_no_reference_inputs(self):
        rows=[cluster(0,0,40),cluster(1,1,70)]
        result=self.solve(rows)
        pred={"membership":np.array([0,0,1,-1]),"semantic":np.array([0,0,1,4])}
        data=maps(pred,result)
        xyz=np.array([[1.125,2,3],[2,3,4],[2,1,4],[4,5,6]],np.float32)
        with TemporaryDirectory() as tmp:
            saved=numerical(Path(tmp),xyz,np.arange(len(xyz)),pred,*data)
            self.assertEqual(set(saved),{"map.npz","map.csv","map.ply"})
            with np.load(Path(tmp)/"map.npz") as out:
                np.testing.assert_array_equal(out["instance"],pred["membership"])
                np.testing.assert_array_equal(out["xyz_mm"],xyz)
                self.assertNotIn("reference",out.files)

    def test_total_counts_include_abstentions(self):
        data=point_counts(np.array([5,5,3,3,1]),np.array([5,4,0,1,0]),np.ones(5,bool))
        self.assertEqual(data["qualified"],data["assigned"]+data["unknown"])
        self.assertEqual(data["assigned"],data["correct"]+data["off_by_one"]+data["off_by_more"])


if __name__=="__main__":
    unittest.main()
