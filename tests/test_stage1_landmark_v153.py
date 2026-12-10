from collections import Counter
from unittest import TestCase

from test_stage1_landmark_v134a_ordinal import OLD, PRIOR, observations
from workflows.multi_anatomy.stage1_landmark_v134a_ordinal import align_tracks, independent_tracks
from workflows.multi_anatomy.stage1_landmark_v153 import absolute_starts


class AbsoluteAlignmentTests(TestCase):
    def test_absolute_states_preserve_slots_and_distinct_starts(self):
        rows = observations("TP-A",1,[0.,28.])+observations("SAP-A",11,[0.,28.])
        tracks = independent_tracks(rows,PRIOR,OLD,{})
        cfg = {"ordinal_alignment_beam":24,"ordinal_alignment_hypotheses":24}
        audit = Counter()
        states = align_tracks(rows,tracks,PRIOR,cfg,None,absolute_score=lambda _:0.,audit=audit)
        comparable = [list(absolute_starts(s))[0] for s in states if len(s["positions"])==2]
        self.assertGreater(audit["expanded"],0)
        self.assertGreater(audit["absolute_range"],0)
        self.assertTrue(any(first<5 for first,_ in comparable))
        self.assertTrue(any(first==5 for first,_ in comparable))
        for _,labels in comparable:
            self.assertTrue(set(labels.values()) <= set(range(1,6)))
            self.assertTrue(set(labels) <= {r["id"] for r in rows})

    def test_landmark_bonus_added_once_and_only_for_l5(self):
        rows = observations("TP-A",1,[0.,28.])+observations("SAP-A",11,[0.,28.])
        tracks = independent_tracks(rows,PRIOR,OLD,{})
        cfg = {"ordinal_alignment_beam":24,"ordinal_alignment_hypotheses":24}
        value = align_tracks(rows,tracks,PRIOR,cfg,None,absolute_score=lambda _:0.5)
        for h in value:
            expected = 0.5 if h["first_level"]==5 else 0.
            self.assertAlmostEqual(h["score"]-h["geometry_score"],expected)

    def test_unconditioned_admission_retains_fragment_cluster_ids(self):
        alignment = {"positions":[{"slot":0,"members":[11],"suppression":[{"id":13}]},
                                  {"slot":2,"members":[12]}]}
        self.assertEqual(list(absolute_starts(alignment)),
                         [(5,{11:5,13:5,12:3}),(4,{11:4,13:4,12:2}),(3,{11:3,13:3,12:1})])
        alignment["first_level"] = 3
        self.assertEqual(list(absolute_starts(alignment)),[(3,{11:3,13:3,12:1})])
