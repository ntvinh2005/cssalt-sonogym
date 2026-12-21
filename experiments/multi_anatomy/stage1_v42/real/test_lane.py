"""Unit and alignment checks for the frozen V42 real protocol."""

import unittest

import numpy as np
import torch

from engine import categorical_loss, sim_sampling
from lane import DualWide, EXPOSURES, PROTOCOLS, QUOTAS, masked_kl, real_trace, route
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet


class LaneContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_dual_matches_archived_initialization_and_routes(self):
        torch.manual_seed(14)
        wide = WideSurfaceUNet()
        torch.manual_seed(14)
        dual = DualWide()
        x = torch.rand(3, 1, 200, 150)
        torch.testing.assert_close(wide(x), dual(x, "robot_perpendicular"), rtol=0, atol=0)
        torch.testing.assert_close(wide(x), dual(x, "handheld"), rtol=0, atol=0)
        with torch.no_grad():
            dual.handheld_none.bias.add_(5.)
        for i, protocol in enumerate(PROTOCOLS):
            torch.testing.assert_close(dual(x,torch.tensor([route(s) for s in PROTOCOLS]))[i:i+1], dual(x[i:i+1],protocol))
        with self.assertRaises(ValueError):
            dual(x,"unknown")

    def test_exposure_quotas_and_disjoint_person(self):
        scans = [{"entry":{"subject":p, "protocol":protocol},"train_indices":np.array([0,1])}
                 for p in ("fit","held") for protocol in PROTOCOLS]
        bank = (None,None,None,None,2*np.arange(7))
        a, b = (real_trace(scans,bank,["fit"],18) for _ in range(2))
        np.testing.assert_array_equal(a,b)
        self.assertEqual(len(a),EXPOSURES)
        self.assertLess(a.max(),6)
        for i,n in enumerate(QUOTAS):
            np.testing.assert_array_equal(((a.reshape(-1,16)//2)==i).sum(axis=1),n)

    def test_no_return_and_unknown_are_distinct(self):
        student = torch.randn(1,201,3,requires_grad=True)
        frozen = torch.randn_like(student)
        targets = torch.tensor([[80,-100,200]])
        masked_kl(student, frozen, targets).backward()
        self.assertTrue(torch.count_nonzero(student.grad[:,:,1]) == 0)
        self.assertTrue(torch.count_nonzero(student.grad[:,:,2]) > 0)
        torch.testing.assert_close(masked_kl(student,student,targets),torch.zeros(()),rtol=0,atol=1e-6)
        positive = torch.zeros(1,200,3,dtype=torch.bool)
        valid = torch.ones_like(positive)
        torch.testing.assert_close(categorical_loss(student,positive,valid),torch.zeros(()))

    def test_replay_pairing(self):
        synth = (None,None,np.array([0,3,17,101]))
        a, b = (sim_sampling(synth,EXPOSURES,1234) for _ in range(2))
        np.testing.assert_array_equal(a,b)
        self.assertTrue((a>=0).all() and (a<101).all())
