from pathlib import Path
import tempfile
import unittest

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v8_review import export_map
from workflows.multi_anatomy.stage1_landmark_v9_review import verify_map
from workflows.multi_anatomy.stage1_landmark_v92_review import (
    SEMANTIC_NAMES, display_semantic, verify_foreground,
)


class ForegroundReviewTest(unittest.TestCase):
    def test_unknown_and_other_have_distinct_visible_codes(self):
        np.testing.assert_array_equal(display_semantic([0, 2, 4, -1, 3]), [0, 2, 4, 5, 3])
        with self.assertRaisesRegex(ValueError, "five semantic labels"):
            display_semantic([-1, 8])

    def test_revised_map_rejects_non_target_clustering_or_mask_mismatch(self):
        xyz = np.array([[1.123456789, 2, 3], [4, 5, 6], [7, 8, 9]])
        index = np.arange(3)
        original = np.ones(3, dtype=bool)
        data = {"xyz_mm": xyz, "vertex_index": index, "semantic": [1, 4, -1],
                "membership": [0, -1, -1], "decoder_eligible": [True, False, False],
                "removed": [False, True, True]}
        part, removed = verify_foreground(data, original, xyz, index)
        np.testing.assert_array_equal(part, [1, 4, 5])
        np.testing.assert_array_equal(removed, [False, True, True])
        data["membership"] = [0, -1, 2]
        with self.assertRaisesRegex(ValueError, "Only eligible"):
            verify_foreground(data, original, xyz, index)

    def test_numeric_exports_keep_all_rows_and_explicit_other_unknown(self):
        xyz = np.array([[1.123456789, 2, 3], [4, 5, 6], [7, 8, 9]])
        semantic = np.array([3, 4, 5])
        with tempfile.TemporaryDirectory() as saved:
            target = Path(saved)
            arr = {"semantic": semantic, "cluster": np.full(3, -1), "side": np.full(3, -1),
                   "source_component": np.full(3, -1)}
            export_map(target, "scene", xyz, arr, [], "S2-UNKNOWN", "cloud", "prediction",
                       semantic_names=SEMANTIC_NAMES)
            path = target / "maps" / "scene"
            verify_map(path, xyz, np.arange(3), arr["cluster"])
            with np.load(path / "cluster_map.npz", allow_pickle=False) as record:
                self.assertEqual(record["status"].tolist(), ["sacrum", "other", "unknown"])
            self.assertIn(",Other,-1,OTHER,", (path / "cluster_map.csv").read_text())
            self.assertIn(",UNKNOWN,-1,UNKNOWN,", (path / "cluster_map.csv").read_text())


if __name__ == "__main__":
    unittest.main()
