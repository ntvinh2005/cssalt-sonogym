import unittest

import numpy as np
from scipy.spatial import cKDTree

from workflows.mbb_direct_target_learning.label_pilot import fitted_plane, project_surface, target_evidence, visibility


class TargetPilotTests(unittest.TestCase):
    def test_physical_plane_uses_row_and_column_and_rejects_off_plane_points(self):
        row, col = np.indices((24, 32))
        affine = np.diag([1.5, 1.5, 1.5, 1.])
        native = np.stack([5 + col / 3, 7 + row / 3, np.full_like(col, 20)], axis=-1)
        fit, physical, _, error = fitted_plane(native, affine, (70, 70, 70), .5)
        on_plane = physical[9, 19]
        off_plane = on_plane + [0., 0., 2.]
        out_of_view = on_plane + [25., 0., 0.]
        pixel, section, in_view = project_surface(np.stack([on_plane, off_plane, out_of_view]), fit, row.shape, .75, .5)
        self.assertEqual(np.argwhere(pixel).tolist(), [[9, 19]])
        self.assertEqual((section, in_view), (2, 1))
        self.assertLess(error, 1e-8)

    def test_echo_behind_first_hit_does_not_create_supported_target(self):
        row, col = np.indices((40, 4))
        physical = np.stack([col * .5, row * .5, np.zeros_like(row)], axis=-1)
        geometry = row == 20
        tree = cKDTree(physical[geometry])
        raw = np.where(row >= 20, 27, 0).astype(np.uint8)
        raw[12, 0] = 28
        first = ((row == 20) & (col > 0)) | ((row == 12) & (col == 0))
        image = .02 + np.exp(-.5 * ((row - 20) / 1.2)**2)
        echo = {"pixel_mm": .5, "minimum_relative_echo": .05, "minimum_proximal_contrast": .02,
                "minimum_distal_contrast": .05}
        config = {"core_sampling_tolerance_mm": 1.5, "min_visible_columns": 3, "min_visible_core_fraction": .75}
        hits, supported, occluders, _ = target_evidence(image, raw, geometry, physical, tree, first, echo, config)
        self.assertEqual(np.argwhere(hits).tolist(), [[20, 1], [20, 2], [20, 3]])
        np.testing.assert_array_equal(supported, hits)
        self.assertEqual(np.argwhere(occluders).tolist(), [[12, 0]])
        self.assertEqual(visibility(4, geometry, supported, occluders, config), "TARGET_VISIBLE")
        supported[:, 1] = False
        self.assertEqual(visibility(4, geometry, supported, occluders, config), "VISIBILITY_UNCERTAIN")
        self.assertEqual(visibility(0, np.zeros_like(geometry), supported & False, occluders & False, config),
                         "TARGET_OUT_OF_PLANE")


if __name__ == "__main__":
    unittest.main()
