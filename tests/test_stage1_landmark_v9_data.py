"""Check point alignment, actor isolation, and anatomy-derived targets."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v81_data import emit, receipt
from workflows.multi_anatomy.stage1_landmark_v9_data import (
    difficult_relationships, load_scene,
)


class SupervisedPartTargetsTests(unittest.TestCase):
    def test_reference_membership_and_provisional_sensitivity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            actor = root/"actor"
            case = "s0010"
            xyz = np.array([[0, 0, 0], [0, 9, 0], [0, 1, 0], [0, 0, 1],
                            [0, 0, 2], [0, 0, 3], [0, 0, 4]], dtype=np.float32)
            index = np.arange(len(xyz))
            frame, lane = index, index % 2
            fused_digest = emit(actor/"A_fused.npz", xyz_mm=xyz, frame=frame, lane=lane)
            raw_digest = emit(actor/"A_raw.npz", xyz_mm=xyz, frame=frame, lane=lane)
            receipt(actor/"actor.json", {"files": {"A_raw.npz": raw_digest}})
            frozen = actor/"clusters.npz"
            probability = np.eye(4, dtype=np.float32)[[1, 1, 1, 1, 1, 3, 0]]
            frozen_digest = emit(frozen, xyz_mm=xyz, vertex_index=index, probability=probability,
                                 semantic=probability.argmax(1))
            actor_row = {"role": "training", "anatomy": case, "actor": str(actor),
                         "cloud_sha256": fused_digest, "frozen_clusters": str(frozen),
                         "frozen_clusters_sha256": frozen_digest, "measured_vertices": len(xyz)}
            receipt(root/"actor_manifest.json", {"sessions": {case: actor_row}})
            public = load_scene(root, case)
            np.testing.assert_array_equal(public["xyz"], xyz)
            self.assertNotIn("instance_target", public)
            self.assertFalse((root/"dataset.json").exists())

            ref_row = {}
            for key, label in (("expanded_reference", 1), ("v81_reference", -1)):
                path = root/f"{key}.npz"
                ref_row[key] = str(path)
                ref_row[key+"_sha256"] = emit(
                    path, measured_index=index, owner_level=[27, 27, 28, 27, 27, 26, 0],
                    instance=[0, 0, 1, 0, 0, -2, -1], semantic=[1, 1, 1, 1, label, 3, -1],
                    side=[0, 0, 0, 1, 0, -1, -1], raw_to_fused=index,
                )
            receipt(root/"dataset.json", {"sessions": {case: ref_row}})
            full = load_scene(root, case, targets=True)
            previous = load_scene(root, case, targets=True, include_provisional=False)
            target = full["instance_target"]
            self.assertEqual(target[0], target[1])
            self.assertNotEqual(target[0], target[2])
            self.assertNotEqual(target[0], target[3])
            self.assertEqual(target[0], target[4])
            self.assertEqual(previous["instance_target"][4], -1)
            self.assertEqual(target[5], -1)
            self.assertEqual(full["semantic_target"][5], 3)
            self.assertEqual(full["semantic_target"][6], -1)
            self.assertTrue(np.all(~full["instance_valid"][5:]))
            np.testing.assert_array_equal(full["xyz"], previous["xyz"])
            np.testing.assert_array_equal(full["vertex_index"], previous["vertex_index"])

    def test_difficult_pairs_are_anatomical_and_ignore_unknown_context(self):
        xyz = np.stack(([0., 9., 1., 4.], np.zeros(4), np.zeros(4)), axis=1)
        assignment = np.array([0, 0, 1, -1])
        rows = [{"part": 1, "vertices": np.array([0, 1])}, {"part": 1, "vertices": np.array([2])}]
        data = difficult_relationships(xyz, assignment, rows, part=1)
        self.assertEqual(data["disconnected"][0]["qualified_component_sizes"], [1, 1])
        self.assertEqual(data["nearby_different_point_pairs"], 1)
        np.testing.assert_array_equal(data["nearby_different_identity_pairs"][0]["instances"], [0, 1])

    def test_sessions_outside_protocol_fail_before_access(self):
        with self.assertRaisesRegex(ValueError, "outside the V9 protocol"):
            load_scene(Path("/unused"), "reserved_fixture", targets=True)


if __name__ == "__main__":
    unittest.main()
