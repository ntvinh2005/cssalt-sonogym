import unittest
from unittest.mock import patch

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v134b_rules import Numbering
from workflows.multi_anatomy.stage1_landmark_v161_graph import stats, topology
from workflows.multi_anatomy.stage1_landmark_v161_geometry import association, descriptors, shape
from workflows.multi_anatomy.stage1_landmark_v161_surface import spatial_loss


class TaskGeometryTest(unittest.TestCase):
    def test_same_edge_budget_and_evaluator_qualification(self):
        rows = {i: {"part": i%2, "track": str(i%2), "s_common": float(i//5)*25.+i%5/3.}
                for i in range(20)}
        baseline = {"nearest_neighbors": 4, "edge_radius_spacing": 2.5}
        plan = {"graph_radius_spacing": 2.5, "minimum_longitudinal_spacing": .55, "local_quota": .4}
        old = topology(rows, 25., plan, baseline, "E0")
        new = topology(rows, 25., plan, baseline, "E2")
        self.assertEqual(len(new), len(old))
        self.assertEqual(len(new), len(set(new)))
        owners = {i: 5-i//5 for i in rows if i not in (0, 14)}
        mass = {i: 6 for i in rows}
        _, before = stats(rows, old, owners, {i: 3 for i in owners}, mass)
        _, after = stats(rows, new, owners, {i: 3 for i in owners}, mass)
        self.assertGreater(after["adjacent_level"], before["adjacent_level"])
        self.assertEqual(after["nodes"], 20)
        self.assertEqual(after["qualified_nodes"], 18)

    def test_reference_descriptors_do_not_replace_measured_support(self):
        row = {"id": 4, "point_count": 10, "weight": .8, "lanes": [1,2], "median": [0,0,0]}
        points = np.array([[10,0,0],[11,0,0],[12,0,0]])
        changed = descriptors(row, points, {"minimum_geometry_points": 3})
        self.assertEqual(changed["median"].tolist(), [11,0,0])
        self.assertEqual({k: changed[k] for k in ("id", "point_count", "weight", "lanes")},
                         {k: row[k] for k in ("id", "point_count", "weight", "lanes")})
        self.assertIs(descriptors(row, points[:1], {"minimum_geometry_points": 3}), row)
        c = {"part": 1, "qualified": 10, "identities": {"L4_SAP_R": 9, "L4_SAP_L": 1}}
        self.assertEqual(association(c, {"L4_SAP_R": {"part":1}}, 3), "L4_SAP_R")
        self.assertIsNone(association(c, {"L4_SAP_R": {"part":0}}, 3))

    def test_descriptor_rerun_applies_measured_reliability_before_track_search(self):
        geometry = {"id": 2, "reliability": .18}
        base = "workflows.multi_anatomy.stage1_landmark_v134b_rules"
        with (patch(base+".correction", return_value={}),
              patch(base+".descriptors", return_value=[geometry]),
              patch(base+".independent_tracks", return_value={}) as solve):
            original = {"rows": [{}], "anchor": {}}
            fitting = {"bias": {}, "prior": {}, "pairs": {}, "start": {}}
            n = Numbering(original, fitting, {}, {}, {}, {}, measured_reliability={2: .84})
        self.assertEqual(n.by_id[2]["reliability"], .84)
        self.assertEqual(solve.call_args.args[0][0]["reliability"], .84)

    def test_spatial_denominators_are_nested(self):
        p = np.array([[0.,0,0],[3.1,0,0],[6.1,0,0],[9.1,0,0]])
        data = {"full": p, "visible": p[:3], "incident_rays": 5, "matched_rays": 5, "lanes": {}}
        x = spatial_loss(data, p[1:], p[2:], p[2:3], 3.)
        self.assertEqual([x[k] for k in ("full_bins", "visible_bins", "model_a_visible_bins",
                                        "model_b_visible_bins", "g0_visible_bins")], [4,3,2,1,1])
        a = shape(p[:3],p,{"bin_mm":3.,"minimum_orientation_points":3,"minimum_orientation_ratio":2.})
        self.assertGreater(a["position_error_mm"],0.)
        self.assertEqual(a["orientation_error_deg"],0.)
