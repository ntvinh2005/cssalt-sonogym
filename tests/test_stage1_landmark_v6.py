"""Check measured ownership, anonymous IDs and actor-only grouping invariants."""

import unittest

import numpy as np
import torch

from workflows.multi_anatomy.stage1_landmark_v6_data import unanimous_owner
from workflows.multi_anatomy.stage1_landmark_v6_evaluate import cross_group_count
from workflows.multi_anatomy.stage1_landmark_v6_grouping import geometric, group, match_instances
from workflows.multi_anatomy.stage1_landmark_v6_model import embedding_loss, InstanceModel
from workflows.multi_anatomy.stage1_landmark_v51_model import radius_neighbors


class InstanceTests(unittest.TestCase):
    def test_qualified_raw_owners_exclude_cross_vertebra_conflict(self):
        result,conflict=unanimous_owner(np.array([27,27,28,29,0,26]),np.array([27,28,30,26]),
                                       np.array([0,0,1,1,2,3]))
        np.testing.assert_array_equal(result,[27,0,0,26])
        np.testing.assert_array_equal(conflict,[False,True,False,False])

    def test_permutation_unknown_and_separate_sacrum(self):
        gt=np.repeat([5,1,-2,-1],24)
        p=np.repeat([3,7,3,10],24)
        a=match_instances(gt,p)
        b=match_instances(np.where(gt==5,12,gt),np.where(p==3,23,p))
        self.assertEqual(a["scores"],b["scores"])
        self.assertEqual(a["unresolved_clusters"],1)
        self.assertEqual(a["sacrum_assigned_to_instance"],24)
        self.assertEqual(a["scores"]["0.5"]["matches"],2)

    def test_noise_does_not_count_as_same_cluster(self):
        gt=np.repeat([0,1],36)
        p=np.full(len(gt),-1)
        m=match_instances(gt,p)
        self.assertEqual(m["pair_recall"],0)
        self.assertEqual(m["scores"]["0.5"]["matches"],0)
        self.assertEqual(m["missed_at_050"],2)

    def test_pair_count_across_disconnected_groups(self):
        self.assertEqual(cross_group_count(np.array([5,-1,5,5,6]),[np.array([0,1]),np.array([2,3,4])]), (2,6))
        self.assertEqual(cross_group_count(np.array([-1,-1]),[np.array([0]),np.array([1])]),(0,1))

    def test_embedding_decode_links_disconnected_geometry_and_keeps_unassigned(self):
        rng=np.random.default_rng(15)
        e=np.vstack((rng.normal(0,.045,(90,3)),rng.normal(3,.06,(90,3)),rng.normal(0,.04,(30,3))))
        p,c=group(e,np.r_[np.ones(180),np.zeros(30)],.45,.55,25)
        self.assertEqual(len(np.unique(p[:180])),2)
        self.assertTrue(np.all(p[-30:]==-1))
        self.assertTrue(np.all(c[-30:]==0))

    def test_geometry_is_translation_invariant_along_public_axis(self):
        x=np.vstack((np.zeros((50,3)),np.tile([29.,4,2],(60,1))))
        np.testing.assert_array_equal(geometric(x,2,.12,30)[0],geometric(x+[10,11,-2],2,.12,30)[0])

    def test_finite_single_or_missing_instance_loss(self):
        e=torch.randn(6,16,requires_grad=True)
        cfg={"pull_margin":.35,"push_margin":1.,"regularizer":.001,"hard_pair_weight":.2}
        empty=np.empty((0,2),dtype=int)
        for groups in ([],[[np.array([0,1,2])]]):
            loss,terms=embedding_loss(e,groups,empty,empty,cfg)
            loss.backward()
            self.assertTrue(torch.isfinite(e.grad).all())
            self.assertEqual(float(terms[1]),0)

    def test_frozen_pretrained_head_and_forward_dimensions(self):
        x=np.array([[0,0,0],[0,1,0],[1,0,1],[11,3,1]],dtype=np.float32)
        radii=[4,8,16]
        table,d,_=radius_neighbors(x,radii)
        m=InstanceModel("I2",{"embedding_dim":16},radii)
        e,l,s=m(torch.tensor(x),[torch.tensor(j,dtype=torch.long) for j in table],[torch.tensor(j) for j in d])
        self.assertEqual((e.shape,l.shape,s.shape),((4,16),(4,2),(4,5)))
        e.sum().backward()
        self.assertTrue(all(p.grad is None for p in m.encoder.parameters()))
        self.assertTrue(all(p.grad is not None for p in m.embedding.parameters()))


if __name__=="__main__":
    unittest.main()
