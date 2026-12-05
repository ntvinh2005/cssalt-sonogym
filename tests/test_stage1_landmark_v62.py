"""Check physical bins, one-to-one matching and the V6.2 hypothesis rules."""

import unittest
from dataclasses import replace

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v61_geometry import propose
from workflows.multi_anatomy.stage1_landmark_v62_audit import peak_metrics
from workflows.multi_anatomy.stage1_landmark_v62_hypotheses import (
    assign_peaks, confirm_raw, corrected_positions, generate, raw_profile, votes,
)


class HypothesisTests(unittest.TestCase):
    cfg={"region_minimum_vertices":6,"region_radius_mm":4.,"region_maximum_longitudinal_span_mm":14.,
         "profile_bin_mm":2.,"profile_peak_separation_mm":12.,"minimum_instance_vertices":6}
    pars={"smooth":5.,"prominence":.10,"search":19.,"veto":-.8,"margin":.08}
    protocol={"tp_primary_weights":{"0":1.,"1":.12,"2":.55,"4":0.},"offset_uncertainty_cap_mm":3.,
              "peak_confirm_radius_mm":8.,"maximum_refinement_mm":6.,"density_anchor_weight":.65,
              "confirmation_minimum_vertices":8,"confirmation_minimum_part_confidence":.60,
              "single_parent_minimum_vertices":16,"single_parent_minimum_part_confidence":.80}

    def cloud(self):
        z=np.linspace(-1.,1.,12)
        x=np.vstack((np.column_stack((z-6,np.zeros(12),z*.1)),
                     np.column_stack((z+6,np.full(12,14.),z*.1))))
        p=np.zeros((24,5))
        p[:12,0]=1.
        p[12:,2]=1.
        fg=np.ones(len(x),bool)
        return propose(x,p,fg,self.cfg,np.eye(3)),fg

    def test_tp_sp_votes_align_and_offsets_are_applied_once(self):
        reg,fg=self.cloud()
        prior={"offset":{"0":-6.,"2":6.}}
        np.testing.assert_allclose(corrected_positions(reg,prior["offset"]),[0,0],atol=1.e-8)
        spread=dict.fromkeys(("0","1","2","4"),0.)
        h,*_=generate(reg,fg,self.pars,self.cfg,self.protocol,prior,spread)
        np.testing.assert_allclose(h["H2"]["peaks"],[0.],atol=1.e-8)
        assignment,_,regions,_=assign_peaks(reg,h["H2"]["peaks"],fg,np.ones((2,2)),prior,self.pars,self.cfg)
        np.testing.assert_array_equal(regions,[0,0])
        self.assertEqual(np.sum(assignment>=0),24)

    def test_full_histogram_covers_raw_support_beyond_proposal_bounds(self):
        samples=np.array([-54.,-54.,63.,63.])
        old=np.arange(-10.,11.,2.)
        a,x=raw_profile(samples,old,self.pars,self.cfg,False)
        b,y=raw_profile(samples,old,self.pars,self.cfg,True)
        np.testing.assert_array_equal(a,old)
        self.assertLessEqual(b[0],samples[0])
        self.assertGreaterEqual(b[-1],samples[-1])
        self.assertAlmostEqual(y.sum(),len(samples))
        self.assertAlmostEqual(x.sum(),len(samples))

    def test_fragmented_parent_cannot_confirm_a_density_peak(self):
        reg,_=self.cloud()
        reg=replace(reg,parent=np.array([0,0]),quality=np.array([.7,.7]))
        bins=np.arange(-20.,22.,2.)
        trace=np.exp(-bins**2/9.)
        seeds,notes=confirm_raw(reg,np.array([0.,0.]),votes(reg),bins,trace,self.pars,self.cfg,self.protocol)
        self.assertEqual(len(seeds),0)
        self.assertEqual(len(notes[0]["region_ids"]),1)
        independent=replace(reg,parent=np.array([0,1]))
        seeds,notes=confirm_raw(independent,np.array([0.,0.]),votes(independent),bins,trace,self.pars,self.cfg,self.protocol)
        np.testing.assert_array_equal(seeds,[0.])
        self.assertEqual(len(notes[0]["region_ids"]),2)

    def test_peak_matches_are_unique_and_report_duplicates(self):
        m=peak_metrics(np.array([0.,1.,16.]),np.array([0.,17.,40.]),[5.,10.])
        row=m["thresholds"]["5.0"]
        self.assertEqual(row["matches"],2)
        self.assertEqual(row["missing"],1)
        self.assertEqual(row["duplicates_near_matched_reference"],1)


if __name__=="__main__":
    unittest.main()
