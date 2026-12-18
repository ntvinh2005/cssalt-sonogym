"""Ownership, geometry and preservation boundary tests for the V38 archive run."""

import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v38_evidence import constrained_local, public_regions
from workflows.multi_anatomy.stage1_landmark_v38_shape import ray_screen


class LocalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.nodes = {k: {"s_common": s, "reliability": 1.}
                      for k, s in zip(range(6), (14., 14., 33., 71., 50., 50.))}
        self.prior = {"prior": {"gap": 14., "gap_sd": 3., "spacing": 19.}}
        self.anchor = {"valid": True, "s": 0., "uncertainty_mm": 3.}
        self.cfg = {"numbering_residual_limit": 3., "numbering_margin": .5}

    def test_missing_level_and_unrelated_weak_fragment(self):
        claims, diag = constrained_local(self.nodes, [(0, 1, 0), (1, 2, -1), (2, 3, -2)],
                                         {0: 5, 1: 0, 2: 4, 3: 2, 4: 0}, self.prior, self.anchor, self.cfg)
        self.assertEqual(claims, {0: 5, 1: 5, 2: 4, 3: 2})
        self.assertEqual(diag["translated"], 1)

    def test_single_conflicting_component_does_not_block_local_repair(self):
        claims, diag = constrained_local(self.nodes, [(0, 1, 0), (4, 5, 0), (5, 4, -1)],
                                         {0: 5, 1: 0, 4: 2, 5: 2}, self.prior, self.anchor, self.cfg)
        self.assertEqual(claims, {0: 5, 1: 5})
        self.assertEqual(diag["contradictory"], 1)

    def test_retained_neighbor_veto(self):
        claims, diag = constrained_local(self.nodes, [(0, 1, 0)], {0: 5, 1: 4, 2: 4},
                                         self.prior, self.anchor, self.cfg, [(1, 2, 0)])
        self.assertEqual(claims, {})
        self.assertEqual(diag["retained_boundary_veto"], 1)

    def test_shadow_uses_only_measured_deeper_return(self):
        measured = np.array([[0., 0., 8.], [4., 0., 8.]])
        origin = np.array([[0., 0., 0.], [4., 0., 0.]])
        direction = np.array([[0., 0., 1.], [0., 0., 1.]])
        q = ray_screen(np.array([[0., 0., 2.], [4., 0., 2.]]), np.array([[0., 0., -1.], [0., 1., 0.]]),
                       [(measured, origin, direction)], {"shape_ray_lateral_mm": 1.,
                       "shape_ray_min_cosine": .4, "shape_ray_conflict_mm": 3.})
        self.assertEqual(q, (1, 1))

    def test_region_proposal_uses_no_reference_owner(self):
        raw = {"pixel_row": np.array([8, 8, 9, 50, 51, 51]), "pixel_col": np.arange(6),
               "score": np.ones(6), "xyz_mm": np.zeros((6, 3))}
        regions = public_regions(raw, np.arange(6), np.zeros(6, int), np.array([3,3,3,-1,-1,-1]), .5,
                                 {"minimum_region_hits": 3, "minimum_bound_vertices": 2, "region_max_span_columns": 18})
        self.assertEqual([r["original"] for r in regions], [3, -1])
        self.assertTrue(all("owner" not in r for r in regions))


if __name__ == "__main__":
    unittest.main()
