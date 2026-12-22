"""Actor geometry, deterministic coverage and fixed-score regression checks."""

import unittest

import numpy as np

from .score import cover, decode, evidence, exclusive_sap, measured_frame, number_groups, paired, surface_outcomes, tally


def sample():
    # A calibrated identity-frame phantom with three observed vertebrae and
    # a gap corresponding to one unseen ordinal position.
    x = np.repeat(np.arange(-30., 1., 2.), 4)
    y = np.tile([-3., -1., 1., 3.], len(x)//4)
    anchor = np.column_stack((x, y, np.zeros(len(x))))
    points = [anchor]
    parts = [np.full(len(anchor), 3)]
    vectors = [np.tile(np.eye(8)[0], (len(anchor), 1))]
    for j, center in enumerate((16., 44., 100.), 1):
        x = np.repeat(center + np.arange(-5., 6., 2.), 6)
        y = np.tile([-12., -4., -1., 1., 4., 12.], len(x)//6)
        points.append(np.column_stack((x, y, np.zeros(len(x)))))
        parts.append(np.tile([0, 1, 2, 2, 1, 0], len(x)//6))
        vectors.append(np.tile(np.eye(8)[j], (len(x), 1)))
    xyz = np.concatenate(points)
    part = np.concatenate(parts)
    n = len(xyz)
    raw = dict(xyz_mm=xyz, part_probability=np.eye(5)[part], score=np.full(n, .8),
               lane=np.arange(n) % 2, frame=np.arange(n), relation=np.concatenate(vectors),
               anchor=np.column_stack((np.where(part == 3, .9, .1), np.full(n, .8))))
    pose = {"origin": np.zeros((2, 3)), "basis": np.repeat(np.eye(3)[None], 2, axis=0)}
    return raw, pose


class ScoringChecks(unittest.TestCase):
    def test_actor_exact_coverage(self):
        class FakeBank:
            def frame_count(self, _):
                return 34

            def context_indices(self, _, center, local, overview):
                start = min(center, 34 - local - overview)
                return np.arange(start, start + local + overview)

        emitted = []
        for window, take, frame in cover(FakeBank(), "case"):
            self.assertEqual(len(window), 16)
            np.testing.assert_array_equal(window[take], frame)
            emitted.extend(frame.tolist())
        self.assertEqual(sorted(emitted), list(range(34)))

    def test_transform_equivariance(self):
        raw, pose = sample()
        origin, basis = measured_frame(pose)
        initial = (raw["xyz_mm"] - origin) @ basis
        turn = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        shift = np.array([13., 61., -41.])
        converted = dict(origin=pose["origin"] @ turn.T + shift, basis=turn @ pose["basis"])
        origin, basis = measured_frame(converted)
        np.testing.assert_allclose(initial, (raw["xyz_mm"] @ turn.T + shift - origin) @ basis, atol=1e-9)

    def test_anchor_and_missing_slot(self):
        raw, pose = sample()
        output = decode(raw, pose)
        xyz, levels, part, side = (output[k] for k in ("xyz", "levels", "part", "side"))
        self.assertTrue(output["anchor_valid"])
        for center, level in ((16., 5), (44., 4), (100., 2)):
            ids = np.abs(xyz[:, 0] - center) <= 5.
            self.assertEqual(set(levels[ids]), {level})
        sap = part == 1
        np.testing.assert_array_equal(side[sap], (xyz[sap, 1] > 0).astype(np.int8))
        self.assertFalse(np.any(number_groups(xyz, part, output["group"], np.empty(0, int),
                                              output["anchor"][:, 1], output["score"])))

    def test_sap_exclusivity_and_abstention(self):
        xyz = np.column_stack((np.arange(10), np.zeros((10, 2))))
        part = np.ones(10, dtype=np.int8)
        side = np.zeros(10, dtype=np.int8)
        self.assertTrue(np.all(exclusive_sap(xyz, part, side, np.arange(10) // 5) == -1))
        shared = np.r_[np.zeros(8, dtype=int), 1, 1]
        self.assertTrue(np.all(exclusive_sap(xyz, part, side, shared) == 0))

    def test_exact_tolerance_and_count_accounting(self):
        data = {"xyz": np.array([[0., 0., 0.], [10., 0., 0.], [20., 0., 0.], [30., 0., 0.]]),
                "part": np.array([0, 1, 2, 3]), "side": np.array([0, 1, -1, -1])}
        ref = {"xyz": np.array([[2., 0., 0.], [10., 2.00001, 0.], [20., 0., 0.], [30., 0., 0.]]),
               "part": np.array([0, 1, 2, 3]), "side": np.array([0, 1, 2, -1]),
               "owner": np.array([5, 4, 4, 0])}
        old = evidence(data, np.array([5, 4, 0, 0]), ref)
        result, _, matched = tally({**data, "side": np.array([1, 1, -1, -1])},
                                   np.array([5, 4, 4, 0]), ref, old)
        self.assertEqual(matched.tolist(), [False, False, True, True])
        lumbar = result["lumbar"]
        self.assertEqual((lumbar["missing"], lumbar["side_error"], lumbar["joint"]), (1, 1, 1))
        self.assertEqual((lumbar["gained"], lumbar["damaged"]), (1, 1))
        self.assertEqual(result["full"]["joint"], 2)
        np.testing.assert_allclose(paired([.1, .2])["loo_range"], [.1, .2])

    def test_directional_surface_recovery_and_damage(self):
        target = np.full((2, 8), -100)
        target[0, [0, 3, 7]] = [10, 200, 20]
        target[1, :] = 200
        value = np.full((*target.shape, 3), 255, dtype=np.uint8)
        value[0, 0] = [10, 0, 1]
        value[0, 7, 1:] = [20, 2]
        value[0, 3, 1:] = [2, 3]
        value[0, 1, 1:] = [10, 2]
        value[1, 1, 1:] = [10, 2]
        counts = surface_outcomes(target, value)
        self.assertEqual(counts["positive_frames"], 1)
        self.assertEqual(counts["context_accepted_unknown"], 1)
        self.assertEqual(counts["context_accepted_none"], 1)
        self.assertEqual(counts["references_recovered_with_lower_rank_1mm"], 1)
        self.assertEqual(counts["references_lost_1mm"], 1)
        self.assertEqual(counts["lower_rank_false_accepted_1mm"], 1)

    def test_empty_actor_explicit_abstention(self):
        raw, pose = sample()
        result = decode({k: values[:0] for k, values in raw.items()}, pose)
        self.assertFalse(result["anchor_valid"])
        self.assertEqual(result["levels"].shape, (0,))


if __name__ == "__main__":
    unittest.main()

