"""Guard complete frame exposure and additive geometry preservation."""

from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v164_actor import graph_admission_failure
from workflows.multi_anatomy.stage1_model_a_v3 import full_batches, partition
from workflows.multi_anatomy.stage1_model_a_v3_additive import append_new_voxels, corroborated
from workflows.multi_anatomy.stage1_multilane_clouds import fuse


def cloud(xyz,lane,frame):
    n=len(xyz)
    return {"xyz_mm":np.array(xyz,dtype=np.float32),"lane":np.array(lane,dtype=np.int32),
            "frame":np.array(frame,dtype=np.int32),"pixel_row":np.ones(n,np.uint16),
            "pixel_col":np.ones(n,np.uint16),"score":np.full(n,.8,np.float32)}


class FullDataset(unittest.TestCase):
    def test_each_unique_example_reached_with_equal_anatomy_weight(self):
        records={}
        expected={}
        for sid,n,start in (("small",3,0),("large",12,100)):
            ids=np.arange(start,start+n)
            records[sid]=SimpleNamespace(images=ids[:,None,None,None],rays={"target":ids[:,None]})
            expected.update({i:sid for i in ids})
        got=[]
        grouped=Counter()
        for images,target,weight in full_batches(records,4,1):
            for ar,label,w in zip(images,target[:,0],weight,strict=True):
                self.assertEqual(int(ar.item()),label)
                got.append(label)
                grouped[expected[label]]+=float(w)
        self.assertEqual(sorted(got),sorted(expected))
        self.assertAlmostEqual(grouped["small"],grouped["large"],places=6)

    def test_transfer_never_touches_inner_or_outer_holdout(self):
        ids=list(range(28))
        base={"splits":{}}
        for i in range(4):
            held=ids[7*i:7*(i+1)]
            rest=[j for j in ids if j not in held]
            base["splits"][f"fold-{i}"]={"fit":rest[4:],"selection":rest[:2],
                                        "calibration":rest[2:4],"held":held}
        prior={"F7":{"dependency":[0,1,2,3,4,27]}}
        splits=partition(base,prior)
        self.assertIsNone(splits["fold-0"]["transfer"])
        self.assertIsNone(splits["fold-3"]["transfer"])
        for stage in ("fold-1","fold-2"):
            self.assertEqual(splits[stage]["transfer"],"F7")
            self.assertTrue(set(prior["F7"]["dependency"])<=set(splits[stage]["fit"]))
            self.assertEqual(len(splits[stage]["fit"]),17)


class Additive(unittest.TestCase):
    def test_archived_points_and_representatives_retained(self):
        original=cloud([[.1,.3,.4],[.7,.1,.1],[4.,1.,0.]],[0,1,1],[0,1,2])
        fused=fuse(original,1.5)
        proposals=cloud([[.6,.6,.6],[5.5,0.,0.],[5.6,0.,0.]],[1,1,2],[2,3,4])
        out,combined=append_new_voxels(original,fused,proposals,1.5)
        for k,v in original.items():
            np.testing.assert_array_equal(out[k][:len(v)],v)
        for k,v in fused.items():
            np.testing.assert_array_equal(combined[k][:len(v)],v)
        self.assertEqual(len(out["xyz_mm"]),5)
        self.assertEqual(len(combined["xyz_mm"]),3)

    def test_requires_two_lanes_and_independent_probe_pose(self):
        proposals=cloud([[0,0,0],[.1,0,0],[4,0,0],[4.1,0,0],[7,0,0],[7.1,0,0]],
                        [1,2,1,1,1,2],list(range(6)))
        rays={"frame":np.arange(6),"origin":np.array([[0,0,0],[6,0,0],[0,0,0],[6,0,0],[0,0,0],[1,0,0]])}
        supported=corroborated(proposals,rays,5,1.5)
        np.testing.assert_array_equal(supported["frame"],[0,1])


class GraphAdmission(unittest.TestCase):
    def test_frozen_graph_gate_rejects_invalid_incumbent_and_allows_valid_map(self):
        graph={"source":"signed graph","anchor_index":0,"labels":{1:3}}
        source={"absolute_candidates":[[{"translations":[{"passed":[0],"labels":{"1":3}}]}]]}
        solver={"incumbent":True,"incumbent_admissible":True,"decoder":"MILP"}
        self.assertIsNone(graph_admission_failure(graph,source,solver))
        invalid={**solver,"incumbent_admissible":False,"decoder":"confidence forest"}
        self.assertEqual(graph_admission_failure(graph,source,invalid),
                         "solver principal incumbent is not anatomically admissible")
        wrong={**graph,"labels":{1:4}}
        self.assertEqual(graph_admission_failure(wrong,source,solver),
                         "no common archived anchor across assigned components")
