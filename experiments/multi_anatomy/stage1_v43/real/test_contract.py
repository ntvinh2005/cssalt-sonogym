"""Regression checks for real physical and calibration contracts."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from engine import THRESHOLDS, TraceGeometry, categorical_loss
from .cohort import rebase
from .report import physical_reference_hits
from .sweep import Events, events, select
from .train import real_trace


class RealContract(unittest.TestCase):
    def test_registered_rebase_uses_real_raster_axes(self):
        rng = np.random.default_rng(12)
        center = np.array([34.327, .0, .0])
        relative = np.array([[2., 0., -3., .1, .2, -.1]])
        origin, basis, group = rebase(relative, center)
        self.assertEqual(group.tolist(), [0, 1])
        rotation = Rotation.from_rotvec(relative[0, 3:])
        offsets = rng.uniform([-30, 0], [30, 55], size=(15, 2))
        vectors = np.column_stack((offsets, np.zeros(15))) + center
        expected = rotation.apply(vectors) + relative[0, :3]
        observed = origin[1] + offsets[:, :1] * basis[1, :, 0] + offsets[:, 1:] * basis[1, :, 2]
        np.testing.assert_allclose(observed, expected, atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(basis), 1, atol=1e-5)

    def test_duplicate_pose_cannot_add_independent_view(self):
        offsets = np.array([[.1, .2, 0., 0., 0., .0001], [0., 0., 0., 0., 0., 0.],
                            [4., 0., 0., 0., 0., 0.]])
        _, _, group = rebase(offsets, np.zeros(3))
        self.assertEqual(group.tolist(), [0, 0, 0, 1])

    def test_exact_events_equal_frozen_directional_grid(self):
        raster = SimpleNamespace(offset=np.array([.5, -.25]), spacing=np.array([.2, .35]),
                                 scale=.5, valid=np.ones((200, 150), dtype=bool))
        raster.valid[:, 0] = False
        points = np.asarray([[10., 5.], [11., 6.], [8., 41.], [18., 14.], [19., 15.]])
        offsets = np.array([0, 2, 3, 5])
        trace = TraceGeometry(raster, points, offsets, "cpu")
        generator = torch.Generator().manual_seed(23)
        indices = np.array([0, 2])
        depth = torch.randint(5, 48, (len(indices), 150), generator=generator)
        mass = torch.rand((len(indices), 150), generator=generator)
        none = torch.rand((len(indices), 150), generator=generator)
        e = events(trace, indices, depth, mass, none)
        np.testing.assert_array_equal(e.counts(THRESHOLDS), trace.evaluate(indices, depth, mass, none))
        for cutoff in THRESHOLDS:
            recovered = physical_reference_hits(trace, indices, (depth, mass, none), cutoff)
            self.assertEqual(recovered.sum(), e.counts(cutoff)[2])

    def test_exact_search_can_select_above_legacy_grid(self):
        t = Events(np.array([.91, .95], dtype=np.float32), np.array([.95], dtype=np.float32),
                   np.array([.95], dtype=np.float32), 1)
        exact = select([("handheld", t)])
        legacy = select([("handheld", t)], exact=False)
        self.assertAlmostEqual(exact[0], .95, places=5)
        self.assertEqual(exact[1], 1.)
        self.assertAlmostEqual(legacy[1], 2. / 3.)
        self.assertEqual(exact[2], ["handheld"])

    def test_training_schedule_excludes_all_held_modalities(self):
        protocols = ("robot_perpendicular", "handheld", "robot_other")
        scans = [dict(entry=dict(subject=f"p{i}", protocol=protocol), train_indices=np.arange(5))
                 for i in range(9) for protocol in protocols]
        fitting = {f"p{i}" for i in range(7)}
        schedule = real_trace(scans, fitting, 10, 4, 43)
        self.assertEqual(schedule, real_trace(scans, fitting, 10, 4, 43))
        roles = [scans[i]["entry"] for batch in schedule for i, _ in batch]
        self.assertFalse({row["subject"] for row in roles} - fitting)
        self.assertEqual([sum(row["protocol"] == p for row in roles) for p in protocols], [15, 15, 10])

    def test_unmarked_rays_produce_zero_gradient(self):
        logits = torch.randn(1, 201, 4, requires_grad=True)
        positive = torch.zeros(1, 200, 4, dtype=torch.bool)
        positive[0, [4, 5, 18], 0] = True
        valid = torch.ones_like(positive)
        categorical_loss(logits, positive, valid).backward()
        self.assertEqual(torch.count_nonzero(logits.grad[..., 1:]).item(), 0)
        self.assertGreater(torch.linalg.vector_norm(logits.grad[..., 0]).item(), 0.)


if __name__ == "__main__":
    unittest.main()
