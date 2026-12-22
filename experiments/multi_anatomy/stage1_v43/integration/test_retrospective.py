"""Small matched-domain checks for the retrospective integration."""

from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from . import retrospective


class TestRetrospective(TestCase):
    def test_scope_uses_outer_simulator_roles_and_reuses_actual_human_slots(self):
        class Bank:
            def roster(self, fold, role):
                return {"test": [str(fold)], "fit": ["f"], "validation": ["v"]}[role]

        eligible, overlap = retrospective.scope(Bank(), ["0", "3", "f", "v"], (0, 4, 8))
        self.assertEqual(eligible, {0: ["0"], 4: [], 8: ["3"]})
        self.assertEqual(overlap[0], {"test": 1, "fit": 1, "validation": 1})

    def test_fixed_joint_difference_has_separate_recovery_and_damage(self):
        xyz = np.asarray([[0., 0., 0.], [6., 0., 0.], [12., 0., 0.]])
        ref = dict(xyz=xyz, part=np.array([0, 1, 2]), side=np.array([0, 0, 2]), owner=np.array([1, 2, 3]))
        actor = dict(xyz_mm=xyz[1:], semantic=np.array([1, 2]), side=np.array([0, 2]), level=np.array([2, 3]))
        old_seen = np.array([True, True, False])
        old_correct = np.array([True, False, False])
        with patch.object(retrospective, "native", return_value=(0, 0)):
            row = retrospective.p2_metrics(actor, {"xyz_mm": xyz[1:]}, ref, None, (old_seen, old_correct, None))
        self.assertEqual((row["joint"], row["gained"], row["damaged"], row["den"]), (2, 2, 1, 3))


if __name__ == "__main__":
    main()
