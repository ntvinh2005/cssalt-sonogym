import unittest

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from workflows.mbb_target_guided.evaluate import assign_groups, readiness
from workflows.mbb_target_guided.survey import orientation_group, plane_evidence


class TargetGuidedTest(unittest.TestCase):
    def test_occlusion_and_first_hit_use_the_same_ray(self):
        shape = (18, 3)
        row, col = np.indices(shape)
        geometry = row == 10
        grid = np.stack([col * .5, row * .5, np.zeros(shape)], axis=-1)
        labels = np.zeros(shape, dtype=np.uint8)
        labels[10, :2] = 27
        labels[2, 2] = 28
        first = labels > 0
        tree = cKDTree(grid[geometry])
        hit, blocked, sources = plane_evidence(grid, geometry, labels, first, tree, 1.5)
        self.assertEqual((hit, blocked, sources), (2, 1, [28]))

    def test_orientation_groups_ignore_normal_sign(self):
        groups = []
        self.assertEqual(orientation_group([0., 1., 0.], groups, 15), 0)
        self.assertEqual(orientation_group([0., -1., 0.], groups, 15), 0)
        self.assertEqual(orientation_group([1., 0., 0.], groups, 15), 1)

    def test_fresh_images_and_pose_diversity_are_separate(self):
        config = {"ranking": {"orientation_min_separation_deg": 15.},
                  "gate": {"min_positive_images": 15, "min_positive_pose_groups": 10,
                           "min_orientation_neighborhoods": 3, "min_direct_images": 5,
                           "min_direct_pose_groups": 3}}
        echo = {"min_view_translation_mm": 2., "min_view_rotation_deg": 1.}
        unique_but_same_pose = [{"frame_sha256": str(i), "actor_base_to_ee_position_m": [0., 0., 0.],
                                 "actor_base_to_ee_rotation_columns": np.eye(3).tolist(), "eligible_for_gate": True,
                                 "visibility": "TARGET_VISIBLE"} for i in range(15)]
        _, _, count, diversity, status = readiness(unique_but_same_pose, echo, config)
        self.assertEqual((count, diversity, status), (True, False, "POSITIVE_COUNT_PASS_DIVERSITY_FAIL"))
        for i, row in enumerate(unique_but_same_pose):
            row["actor_base_to_ee_position_m"] = [i * .003, 0., 0.]
            row["actor_base_to_ee_rotation_columns"] = Rotation.from_euler("z", 20. * (i % 3), degrees=True).as_matrix()
        self.assertEqual(len(set(v[0] for v in assign_groups(unique_but_same_pose, range(15), echo, 15.).values())), 15)
        measured, _, count, diversity, status = readiness(unique_but_same_pose, echo, config)
        self.assertEqual(measured["orientation_neighborhoods"], 3)
        self.assertEqual((count, diversity, status), (True, True, "TARGETED_DATASET_PILOT_PASS"))
        unique_but_same_pose[-1]["eligible_for_gate"] = False
        self.assertFalse(readiness(unique_but_same_pose, echo, config)[2])


if __name__ == "__main__":
    unittest.main()
