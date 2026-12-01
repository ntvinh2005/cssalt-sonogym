import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workflows.mbb_direct_sonographic.prepare import digest
from workflows.mbb_direct_target_learning.annotation_gate import geometry_metrics, sealed_annotation


class AnnotationGateTest(unittest.TestCase):
    def test_grid_agreement_and_disagreement_are_separate(self):
        patch = np.array([[4., 1., 0.], [4., 2., 0.], [4., 3., 0.]])
        far = patch + (0, 0, 6)
        grid = np.concatenate((patch, far))
        weights = np.ones(len(grid))
        same = geometry_metrics(patch, patch, grid, weights, 1.5, 1.5)
        different = geometry_metrics(patch, far, grid, weights, 1.5, 1.5)
        self.assertEqual(same["common_face_dice"], 1.)
        self.assertEqual(same["centroid_separation_mm"], 0.)
        self.assertEqual(different["common_face_dice"], 0.)
        self.assertEqual(different["directed_p95_mm"], [6., 6.])
        self.assertTrue(different["both_on_l5_surface"])

    def test_seal_rejects_relabeling_after_the_fact(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            metadata = folder / "metadata.json"
            metadata.write_text(json.dumps({"coordinate_system": "scanner_RAS_mm"}))
            (folder / "rationale.md").write_text("Unresolved")
            (folder / "review.png").write_bytes(b"example")
            np.savez(folder / "annotation.npz", annotation_core=np.empty((0, 3)),
                     annotation_uncertainty_region=np.empty((0, 3)))
            paths = list(folder.iterdir())
            (folder / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in paths))
            _, core, _, _ = sealed_annotation(folder, {"coordinate_system": "scanner_RAS_mm"})
            self.assertEqual(core.shape, (0, 3))
            metadata.write_text(json.dumps({"coordinate_system": "scanner_RAS_mm", "status": "changed"}))
            with self.assertRaises(ValueError):
                sealed_annotation(folder, {"coordinate_system": "scanner_RAS_mm"})


if __name__ == "__main__":
    unittest.main()
