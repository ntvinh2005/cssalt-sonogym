import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v81_data import consensus
from workflows.multi_anatomy.stage1_landmark_v81_dataset import apply_review, supervised_pairs
from workflows.multi_anatomy.stage1_landmark_v81_prepare import roles


class DatasetScalingTests(unittest.TestCase):
    def test_reserves_and_duplicate_identity_fail_closed(self):
        cfg = {"historical": {"training": ["s0010"]}, "new_training": ["s0014"],
               "historical_validation": [], "prospective_calibration": [], "independent_evaluation": []}
        self.assertEqual(roles(cfg, ["s1348"])["s0014"], "new_training")
        with self.assertRaises(ValueError):
            roles(cfg, ["s0014"])
        cfg["new_training"] = ["s0010"]
        with self.assertRaises(ValueError):
            roles(cfg, [])

    def test_boundary_candidate_needs_multilane_unanimity(self):
        raw = {"frame": np.arange(9), "lane": np.array([0, 0, 1, 0, 0, 0, 0, 1, 1])}
        mapping = np.repeat(np.arange(3),3)
        proposal = np.array([1,1,1])
        part = np.array([1,1,1,1,1,1,1,0,1])
        owner = np.full(3,27)
        side = np.zeros(3,dtype=int)
        limits = {"minimum_promotion_frames":3,"minimum_promotion_lanes":2}
        keep,frames,lanes = consensus(-np.ones(3),part,np.zeros(9),np.repeat(owner,3),raw,mapping,
                                       proposal,side,owner,limits)
        np.testing.assert_array_equal(keep,[True,False,False])
        np.testing.assert_array_equal(frames,[3,3,0])
        np.testing.assert_array_equal(lanes,[2,1,0])

    def test_review_changes_only_approved_measured_indices(self):
        old = dict(semantic=np.array([-1,2]),side=np.array([-1,2]),owner_level=np.array([27,28]),
                   proposed_part=np.array([1,-1]),proposed_side=np.array([0,-1]),unresolved_reason=np.array([7,0]),
                   r2_index=np.array([7,8]),owner_ijk=np.zeros((2,3),int),support_frames=np.array([3,0]),
                   support_lanes=np.array([2,0]),measured_index=np.arange(2))
        row={"approve":True,"reviewer":"test","reason":"qualified source evidence"}
        new, ledger=apply_review(old,{0:row})
        self.assertEqual(ledger[0]["revised"],[27,1,0])
        np.testing.assert_array_equal(new["measured_index"],old["measured_index"])
        np.testing.assert_array_equal(new["semantic"],[1,2])
        np.testing.assert_array_equal(old["semantic"],[-1,2])
        with self.assertRaises(ValueError):
            apply_review(old,{1:row})

    def test_affinity_preserves_uncertain_relationships(self):
        xyz=np.array([[i+j,0,0] for i in (0,13,27,42) for j in range(3)])
        truth=np.repeat([0,0,1,-1],3)
        groups=[{"vertices":list(range(i,i+3)),"part":1} for i in (0,3,6,9)]
        refs=[{"identity":f"L{j}_SAP_R","vertices":np.flatnonzero(truth==i),"part":1}
              for i,j in enumerate((5,4))]
        cfg={"minimum_pair_points":3,"minimum_pair_purity":.85,"pair_radius_mm":50}
        _,pairs,edges=supervised_pairs(xyz,truth,refs,groups,cfg)
        self.assertEqual(sum(p["target"]=="same" for p in pairs),1)
        self.assertEqual(sum(p["target"]=="different" for p in pairs),2)
        self.assertTrue(np.all(edges[np.any(edges[:,:2]>=9,axis=1),4]==-1))


if __name__ == "__main__":
    unittest.main()
