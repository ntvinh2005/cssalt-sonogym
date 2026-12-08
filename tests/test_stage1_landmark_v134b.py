from unittest import TestCase
from unittest.mock import patch

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v134b_data import fold_members
from workflows.multi_anatomy.stage1_landmark_v134b_priors import fit, level_counts
from workflows.multi_anatomy.stage1_landmark_v134b_review import review_page
from workflows.multi_anatomy.stage1_landmark_v134b_rules import FEATURES, fit_ranker, path_variants, reorder
from workflows.multi_anatomy.stage1_landmark_v134a_rules import h_display
from workflows.multi_anatomy.stage1_landmark_v134b_run import (
    candidate_summary, group_evidence, scores_from_counts,
)


class ExpandedNumbering(TestCase):
    def test_review_uses_frozen_method_keys(self):
        page=review_page()
        self.assertIn("Object.keys(scene.v7.views).map(key => key.split('/')[1])",page)
        self.assertIn("item.v7.views[arm+'/H0']",page)
        self.assertNotIn("item.v7.views[arm+'/B0']",page)

    def test_four_disjoint_and_stratified_folds(self):
        groups = {"D16":[f"d{i}" for i in range(16)], "D12-Graph":[f"g{i}" for i in range(12)]}
        ids = groups["D16"]+groups["D12-Graph"]
        folds = fold_members(ids,groups,1342,4)
        self.assertEqual(folds,fold_members(ids[::-1],groups,1342,4))
        self.assertCountEqual(ids,[i for fold in folds for i in fold["validation"]])
        for fold in folds:
            fit_ids,validation=map(set,(fold["fit"],fold["validation"]))
            self.assertFalse(fit_ids&validation)
            self.assertEqual(len(validation&set(groups["D16"])),4)
            self.assertEqual(len(validation&set(groups["D12-Graph"])),3)

    def test_partition_fails_before_fitting_reference_statistics(self):
        with patch("workflows.multi_anatomy.stage1_landmark_v134b_priors.overview") as overview:
            with self.assertRaisesRegex(ValueError,"declared partition"):
                fit({"train":None,"held":None},["train"],{})
            overview.assert_not_called()

    def test_monotone_alignment_inserts_or_removes_local_missing_slot(self):
        initial=((13,),(27,),(35,))
        variants=set(path_variants(initial,(0,1,3),5,2))
        self.assertIn((initial,(0,2,3)),variants)
        self.assertIn((initial,(0,1,2)),variants)
        self.assertTrue(any((13,27) in g for g,s in variants))
        self.assertTrue(any(len(g)<3 for g,s in variants))
        for groups,slots in variants:
            self.assertEqual(list(slots),sorted(set(slots)))
            self.assertLess(slots[-1],5)
            members=[cid for group in groups for cid in group]
            self.assertEqual(len(members),len(set(members)))

    def test_ranker_pairs_share_equal_anatomy_weight(self):
        rows={}
        for i in range(7):
            high=[1.]+[0.]*(len(FEATURES)-1)
            low=[0.]*len(FEATURES)
            rows[(f"d{i}","R2")]=[{"features":high,"utility":.95},
                                    {"features":low,"utility":.2}]
        fit=fit_ranker(rows,.05)
        self.assertEqual(fit["anatomies"],7)
        self.assertEqual(fit["pairs"],7)
        self.assertGreater(fit["coefficients"][0],0)
        self.assertTrue(all(k==0. for k in fit["coefficients"][1:]))
        self.assertIsNone(fit_ranker(dict(list(rows.items())[:3]),.05))

    def test_exact_cluster_accounting_and_no_reference_in_actor_candidate(self):
        actor={"membership":np.asarray([4,4,4,15,-1])}
        reference={"owner":np.asarray([1,2,2,5,5]),"part":np.zeros(5,dtype=int),
                   "lumbar":np.ones(5,dtype=bool),"truth":np.arange(5)}
        counts={str(k):v for k,v in level_counts(actor,reference).items()}
        self.assertEqual(scores_from_counts({4:2,15:5},counts),(3,4))
        self.assertEqual(scores_from_counts({4:1,15:None},counts),(1,3))
        r={"id":0,"source":"test","labels":{4:2},"score":.8,"features":[1],
           "utility":.95,"reference_id":"privileged"}
        self.assertNotIn("utility",candidate_summary(r))
        self.assertNotIn("reference_id",candidate_summary(r))

    def test_serialized_candidate_retains_display_provenance_and_integer_labels(self):
        raw={"id":0,"source":"local ordinal alignment","labels":{"13":4},"score":.1,
             "features":[.5]*len(FEATURES),"evidence":{}}
        replay=reorder([raw])[0]
        self.assertEqual(replay["labels"],{13:4})
        self.assertEqual(h_display(replay,{})["source"],raw["source"])

    def test_clean_group_counts_exclude_mixed_owners(self):
        r=group_evidence([{"members":[2,4]},{"members":[2,5]}],{"2":3,"4":3,"5":2})
        self.assertEqual(r["3"],{"qualified":2,"clean_max":2,"clean_groups_at_least_two":1})
        self.assertEqual(r["2"]["clean_max"],0)
