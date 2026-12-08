import unittest

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v131_data import PROTOCOL
from workflows.multi_anatomy.stage1_landmark_v131_rules import resolve


class JointNumbering(unittest.TestCase):
    def setUp(self):
        self.cfg = read_json(PROTOCOL)
        self.prior = {"offset": [0, 0, 0], "gap": 35., "gap_sd": 6., "spacing": 28.}
        self.anchor = {"valid": True, "s": 0., "interval": [-2., 2.], "vertices": [], "source": "S0"}

    def node(self, key, part, s, side=None, width=4.):
        return {"id": key, "part": part, "median": [s, 0, 0], "side": side,
                "point_count": 100, "weight": .95,
                "quantiles": [[s + a*width, 0, 0] for a in (-.5, -.25, 0, .25, .5)]}

    def infer(self, rows, options=None, family="TP-SAP", margin=.30):
        return resolve(rows, options or [self.anchor], self.prior, self.cfg, family, margin)

    def levels(self, result):
        return {r["id"]: r["level"] for r in result["clusters"]}

    def test_bilateral_and_duplicate_represent_one_level(self):
        rows = [self.node(1, 0, 35, "L"), self.node(2, 0, 36, "R"),
                self.node(3, 0, 35.6, "R"), self.node(4, 0, 63, "L"),
                self.node(5, 0, 91, "R")]
        r = self.infer(rows, family="TP")
        self.assertEqual(self.levels(r), {1: 5, 2: 5, 3: 5, 4: 4, 5: 3})
        self.assertEqual(len(r["positions"]), 3)
        self.assertEqual(sum(c["duplicate"] for c in r["clusters"]), 1)
        self.assertGreater(len(r["independent_hypotheses"]["TP"]), 1)

    def test_opposite_families_supply_missing_internal_positions(self):
        rows = [self.node(1, 0, 35), self.node(2, 1, 35),
                self.node(3, 0, 63), self.node(4, 1, 91),
                self.node(5, 0, 119), self.node(6, 1, 147)]
        r = self.infer(rows)
        self.assertEqual(self.levels(r), {1: 5, 2: 5, 3: 4, 4: 3, 5: 2, 6: 1})
        self.assertEqual(r["positions"][1]["families"], [0])
        self.assertEqual(r["positions"][2]["families"], [1])

    def test_missing_caudal_observation_does_not_relabel_l4_as_l5(self):
        rows = [self.node(i, 0, s, "L") for i, s in enumerate((63, 91, 119))]
        result = self.infer(rows, family="TP")
        self.assertEqual(self.levels(result), {0: 4, 1: 3, 2: 2})
        self.assertEqual(result["first_level"], 4)

    def test_ambiguous_global_shift_preserves_only_relative_sequence(self):
        rows = [self.node(i, 0, s, "L") for i, s in enumerate((63, 91, 119))]
        second = {**self.anchor, "s": 28., "interval": [26., 30.], "source": "other"}
        r = self.infer(rows, [self.anchor, second], family="TP")
        self.assertEqual(self.levels(r), {0: None, 1: None, 2: None})
        self.assertEqual([a["relative"] for a in r["clusters"]], [1, 2, 3])
        self.assertTrue(all(len(a["alternative_levels"]) >= 2 for a in r["clusters"]))

    def test_local_ambiguity_can_preserve_other_levels(self):
        rows = [self.node(1, 0, 35, "L"), self.node(2, 0, 63, "L"),
                self.node(3, 0, 91, "L"), self.node(4, 1, 76, width=65)]
        r = self.infer(rows, margin=.65)
        self.assertEqual(self.levels(r), {1: 5, 2: 4, 3: 3, 4: None})
        self.assertEqual(len(r["clusters"]), len(rows))

    def test_an_invalid_sacrum_abstains_but_retains_order(self):
        rows = [self.node(i, 0, s) for i, s in enumerate((35, 63, 91))]
        result = self.infer(rows, [{**self.anchor, "valid": False}], family="TP")
        self.assertEqual(self.levels(result), {0: None, 1: None, 2: None})
        self.assertEqual([a["relative"] for a in result["clusters"]], [1, 2, 3])

    def test_renaming_clusters_and_reordering_inputs_preserves_levels(self):
        rows = [self.node(i, k, s, side) for i, (k, s, side) in enumerate(
            ((0, 35, "L"), (0, 37, "R"), (1, 63, "R"), (0, 91, "L"), (1, 119, "L")))]
        reversed_rows = [{**r, "id": r["id"]+17} for r in reversed(rows)]
        result = self.levels(self.infer(reversed_rows))
        self.assertEqual({k-17: v for k, v in result.items()}, self.levels(self.infer(rows)))


if __name__ == "__main__":
    unittest.main()
