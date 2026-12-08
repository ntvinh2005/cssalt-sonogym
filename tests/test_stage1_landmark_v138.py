import unittest
from unittest.mock import patch

import numpy as np

from workflows.multi_anatomy import stage1_landmark_v138_graph as subject


class TestTransfer(unittest.TestCase):
    def setUp(self):
        self.jh={"xyz_mm":np.zeros((4,3)),"vertex_index":np.arange(4),
                 "probability":np.eye(5)[[0,1,3,4]],"semantic":np.array([0,1,3,4]),
                 "decoder_eligible":np.array([True,True,False,False]),
                 "membership":np.array([0,1,-1,-1])}
        self.emb=np.zeros((4,16))
        self.cfg={"graph":{"node_mm":1.},"partition":{"passes":3}}

    def test_exact_upstream_parameters_and_protected_arrays(self):
        fixed={**self.jh,"membership":np.array([0,2,-1,-1]),"semantic":np.array([0,2,3,4])}
        graph={"x":np.zeros(2)}
        head={"tag":"hard"}
        affinity=np.array([.8])
        with patch.object(subject,"build_graph",return_value=graph) as build, \
             patch.object(subject,"predict",return_value=affinity) as predict, \
             patch.object(subject,"refined",return_value=(fixed,[])) as refine:
            result,_,_,_=subject.transfer(self.jh,self.emb,head,self.cfg)
        self.assertIs(build.call_args.args[0]["embedding"],self.emb)
        self.assertIs(build.call_args.args[1],self.cfg["graph"])
        predict.assert_called_once_with(graph,head)
        refine.assert_called_once_with(self.jh,graph,affinity,self.cfg["partition"],True)
        np.testing.assert_array_equal(result["semantic"],[0,2,3,4])

    def test_sacrum_and_other_remain_protected(self):
        for bad in ([0,1,2,4],[0,1,3,2]):
            with patch.object(subject,"build_graph"), patch.object(subject,"predict"), \
                 patch.object(subject,"refined",return_value=({**self.jh,"semantic":np.array(bad)},[])):
                with self.assertRaises(AssertionError):
                    subject.transfer(self.jh,self.emb,{},self.cfg)


if __name__=="__main__":
    unittest.main()
