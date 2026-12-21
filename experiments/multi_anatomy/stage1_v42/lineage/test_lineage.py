"""Unit checks for nested exclusion, pose-derived voxels and route identities."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_multilane_clouds import fuse
from workflows.multi_anatomy.stage1_landmark_v6_data import fusion_membership
from .dual import role_key
from .breakdown import failures
from .semantic import blocks, mark


class Lineage(unittest.TestCase):
    def test_four_block_exclusions(self):
        roster={"fit":[f"s{i}" for i in range(26)], "test":["T"],"validation":["V"]}
        groups=blocks(roster)
        all_fit=set(roster["fit"])
        self.assertSetEqual(set().union(*map(set,groups)),all_fit)
        for protected, block in enumerate(groups):
            for source, candidate_units in enumerate(groups):
                withheld={protected,source}
                for index, source_units in enumerate(groups):
                    if index in withheld:
                        continue
                    dependencies=set(s for i,g in enumerate(groups) if i not in withheld|{index} for s in g)
                    self.assertFalse(dependencies & set(block+candidate_units+source_units+roster["test"]))
                    self.assertTrue(dependencies)
                self.assertEqual(mark(withheld),mark(set(reversed(sorted(withheld)))))

    def test_fused_geometry_has_native_ray_metadata(self):
        actor={"xyz_mm":np.array([[0.,0.,0.],[.1,0.,0.],[1.6,0.,0.]],np.float32),
               "frame":np.array([10,11,12]), "lane":np.array([0,1,1]),
               "pixel_col":np.array([20,21,22]), "pixel_row":np.array([25,25,20]),
               "score":np.array([.7,.8,.9],np.float32)}
        result=fuse(actor,1.5)
        np.testing.assert_equal(result["frames"],[2,1])
        np.testing.assert_equal(result["lanes"],[2,1])
        at=fusion_membership(actor,result,1.5)
        np.testing.assert_equal(at,[0,0,1])
        self.assertSetEqual(set(result["frame"]),{11,12})

    def test_errors_partition_fixed_physical_denominator(self):
        xyz=np.zeros((6,3),dtype=float)
        xyz[:,0]=4*np.arange(len(xyz))
        reference=dict(xyz=xyz,part=np.zeros(6,dtype=int),side=np.zeros(6,dtype=int),
                       owner=np.ones(6,dtype=int))
        actor=dict(xyz=xyz[:5],part=np.asarray([0,1,0,0,0]),side=np.asarray([0,0,1,0,0]))
        levels=np.asarray([1,1,1,0,2])
        counts, correct=failures(actor,levels,reference)
        self.assertEqual(counts["lumbar"],6)
        self.assertEqual(sum(correct),1)
        self.assertEqual([counts[k] for k in ("missing","part","side","unnumbered","wrong_level","correct")],
                         [1,1,1,1,1,1])

    def test_join_uses_complete_role_identity(self):
        first={"fold":0,"test":"T","validation":"V","train":["A","B"]}
        changed={"fold":0,"test":"T","validation":"B","train":["A","V"]}
        reordered={"fold":8,"test":"T","validation":"V","train":["B","A"]}
        self.assertNotEqual(role_key(first),role_key(changed))
        self.assertEqual(role_key(first),role_key(reordered))


if __name__ == "__main__":
    unittest.main()
