"""Check role gates and reference bookkeeping for the anatomy benchmark."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v101_reference import (
    audit_measured, build, case_role, source_summary,
)


PARTITIONS = {"fitting": ["s0011", "s0021", "s0031"], "calibration": ["s0101"], "held": ["s0111"],
              "reserved_metadata_only": ["s9911"], "D8": ["s0001"]}


class ReferenceTests(unittest.TestCase):
    def test_roles_precede_any_case_content_access(self):
        self.assertEqual(case_role(PARTITIONS, "s0111"), "held")
        for excluded in ("s0001", "s9911", "s1234"):
            with self.assertRaisesRegex(ValueError, "reserved"):
                case_role(PARTITIONS, excluded)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            case_role({**PARTITIONS, "calibration": ["s0011"]}, "s0011")

    def test_unfrozen_production_does_not_open_actor_or_reference(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            receipt(root / "partitions.json", PARTITIONS)
            with patch("workflows.multi_anatomy.stage1_landmark_v101_reference.actor_receipt") as actor:
                for case in ("s0031", "s0101", "s0111"):
                    with self.assertRaises(FileNotFoundError):
                        build(root, case)
                actor.assert_not_called()

    def test_competing_reference_does_not_promote_a_measurement(self):
        cloud = {"xyz_mm": np.zeros((3, 3))}
        mapping = np.arange(3)
        target = {"measured_index": mapping, "raw_to_fused": mapping, "owner_level": np.array([27, 25, 0]),
                  "semantic": np.array([0, 3, -1]), "conflict": np.array([0, 0, 0], dtype=bool),
                  "near_other_owner": np.array([0, 0, 1], dtype=bool)}
        audit_measured(cloud, cloud, target, mapping)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            audit_measured(cloud, cloud, {**target, "near_other_owner": np.ones(3, dtype=bool)}, mapping)
        with self.assertRaises(AssertionError):
            audit_measured(cloud, cloud, target, mapping[::-1])

    def test_other_and_unresolved_do_not_count_as_part_instances(self):
        n = 10
        order = np.arange(n)
        cloud = {"xyz_mm": np.zeros((n, 3)), "frame": order, "lane": order % 2}
        target = {"instance": np.array([0] * 8 + [-2, -1]), "owner_level": np.array([27] * 8 + [25, 0]),
                  "semantic": np.array([0] * 6 + [1, -1, 3, -1]),
                  "side": np.array([1] * 7 + [-1, -1, -1]), "raw_to_fused": order}
        truth = {"expanded_target": np.array([0] * 6 + [1, 4, 3, -1])}
        echo = {"observable_rays": {"L5": {"first_visible_rays": 320, "echo_supported_rays": 107}},
                "frames": [{"lane": int(x)} for x in cloud["lane"]]}
        result = source_summary(cloud, cloud, target, truth, {"processed_owner_counts": {"27": 150}}, echo)
        self.assertEqual(result["parts"]["TP"]["eligible_instances"], 1)
        self.assertEqual(result["parts"]["SAP"]["sparse_instances"], 1)
        self.assertEqual(result["counts"]["qualified_other"], 1)
        self.assertEqual(result["counts"]["unresolved_measured"], 1)
        self.assertEqual(result["counts"]["complete_lumbar_identity"], 7)
        self.assertEqual(result["per_level_ray_observability"]["L5"]["first_visible_rays"], 320)


if __name__ == "__main__":
    unittest.main()
