"""Exact oracle accounting, archived tracing and conservative measured edits."""

from pathlib import Path
import unittest

import numpy as np

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v91_decoder import assign,decode
from workflows.multi_anatomy.stage1_landmark_v24 import PROTOCOL,perfect_routing
from workflows.multi_anatomy.stage1_landmark_v24_decoder import recovery,spatial_components
from workflows.multi_anatomy.stage1_landmark_v24_metrics import auc,decomposition,oracle


class RepresentationAuditTest(unittest.TestCase):
    def setUp(self):
        self.cfg = read_json(PROTOCOL)
        self.g0 = read_json(Path("experiments/multi_anatomy/stage1_model_b_v9_1/protocol.json"))

    def test_partition_and_l1_tie(self):
        membership = np.array([4,4,4,4,-1,9,9,9])
        owner = np.array([2,1,1,2,3,4,4,0])
        part = np.array([0,1,0,0,2,1,1,-1])
        q = part>=0
        pred = {"membership":membership,"semantic":np.array([0,0,0,0,3,1,1,1]),
                "probability":np.ones((8,4))/4,"xyz_mm":np.arange(24).reshape(-1,3)}
        reference = {"owner":owner,"part":part,"side":np.zeros(8,int),"qualified":q}
        trace = {"routing":np.where(membership<0,"Sacrum route","accepted"),
                 "basin_fate":np.full(8,"candidate"),"basin_id":np.zeros(8,int)}
        result,levels,mask = decomposition(pred,reference,trace,self.cfg)
        self.assertEqual((result["qualified"],result["oracle"],result["unclustered"],result["mixed"]),(7,4,1,2))
        self.assertEqual(int(levels[0]),1)
        self.assertEqual(int(mask.sum()),4)
        self.assertEqual(result["attributes"]["unclustered"]["routes"],{"Sacrum route":1})

    def test_oracle_ignores_ownership_without_qualification(self):
        member = np.array([0,0,0,-1])
        owner = np.array([1,4,4,2])
        level,hit = oracle(member,owner,np.array([True,False,False,True]))
        np.testing.assert_array_equal(level,[1,1,1,0])
        np.testing.assert_array_equal(hit,[True,False,False,False])

    def test_g0_trace_does_not_modify_outputs(self):
        a = np.c_[np.arange(32)*.4,np.zeros((32,2))]
        p = np.repeat([[.87,.03,.05,.05]],len(a),axis=0)
        p[0] = [.05,.03,.05,.87]
        p[1] = [.4,.2,.2,.2]
        e = np.pad(a/24,((0,0),(0,5)))
        baseline = decode(a,p,self.g0,1.,embedding=e)
        trace = {}
        replay = decode(a,p,self.g0,1.,embedding=e,trace=trace)
        for k in baseline:
            np.testing.assert_array_equal(baseline[k],replay[k])
        self.assertEqual(trace["routing"][0],"Sacrum route")
        self.assertEqual(trace["routing"][1],"below confidence")
        np.testing.assert_array_equal(trace["routing"]=="accepted",baseline["membership"]>=0)

    def test_trace_distance_margin_and_no_center(self):
        z = np.array([[1.,0,0],[40.,0,0],[0.,0,0]])
        trace = {}
        out = assign(z,np.array([[0.,0,0],[2.,0,0]]),np.ones((2,3)),self.g0,trace=trace)
        self.assertEqual(out.tolist(),[-1,-1,0])
        self.assertEqual(trace["assignment"].tolist(),["margin rejection","distance rejection","admitted"])
        assign(z,np.empty((0,3)),np.empty((0,3)),self.g0,trace=trace)
        self.assertTrue((trace["assignment"]=="no surviving center").all())

    def test_perfect_routing_preserves_unknown_and_low_confidence(self):
        xyz = np.c_[np.arange(32)*.4,np.zeros((32,2))]
        p = np.repeat([[.87,.03,.05,.05]],len(xyz),axis=0)
        p[1] = [.4,.35,.2,.05]
        ref = {"part":np.r_[-1,np.ones(31,dtype=int)]}
        part,member = perfect_routing({"xyz_mm":xyz,"probability":p,"embedding":np.pad(xyz/24,((0,0),(0,5)))},
                                      ref,self.g0,1.)
        self.assertEqual((part[0],part[1],member[1]),(0,1,-1))
        np.testing.assert_array_equal(p[1],[.4,.35,.2,.05])

    def test_spatial_partition_and_auc(self):
        xyz = np.array([[1.,0,0],[2.,0,0],[12.,0,0]])
        out = spatial_components(xyz,4.)
        self.assertEqual(out.tolist(),[0,0,1])
        self.assertEqual(auc(np.array([1.,2.]),np.array([2.,3.])),.875)

    def test_recovery_vetoes_conflicting_groups(self):
        xyz = np.c_[np.arange(40)*.02,np.zeros((40,2))]
        p = np.repeat([[.9,.04,.04,.02]],len(xyz),axis=0)
        m = np.r_[np.zeros(21,int),np.ones(18,int),-1]
        pred = {"xyz_mm":xyz,"embedding":np.pad(xyz/24,((0,0),(0,5))),"semantic":p.argmax(1),"probability":p}
        y,ch = recovery(pred,self.g0,1.,m,self.cfg)
        self.assertEqual(y[-1],-1)
        self.assertFalse(ch)
        m[:-1]=0
        y,ch = recovery(pred,self.g0,1.,m,self.cfg)
        self.assertEqual(y[-1],0)
        self.assertEqual(len(ch),1)
