"""Focused checks of calibrated voxel input and actor-only graph decoding."""
import unittest

import numpy as np
import torch

from .cache import CHANNELS, compound, grid_index
from .evaluate import decode
from .model import VolumetricInstances


class VolumetricTests(unittest.TestCase):
    def test_physical_compounding_preserves_depth_and_presence(self):
        image = np.zeros((1, 1, 200, 150), np.float32)
        image[0, 0, 4, 78] = .76
        shape = np.array([8, 8, 8])
        pose = {"origin": np.zeros((1, 3)), "basis": np.eye(3)[None], "lane": np.array([0])}
        world = np.array([[1.5, 0, 2.]])
        raw = {"xyz_mm": world, "score": np.array([.8], np.float32)}
        layer, _ = compound(image, pose, raw, np.array([0]), np.array([0]), np.zeros(3), shape)
        index, valid = grid_index(world, np.zeros(3), shape)
        self.assertTrue(valid[0])
        self.assertEqual(index.tolist(), [[1, 0, 1]])
        self.assertAlmostEqual(float(layer[1, 1, 0, 1]), .76, places=3)
        self.assertEqual(layer[4, 1, 0, 1], 1.)
        self.assertAlmostEqual(float(layer[5, 1, 0, 1]), .8, places=3)
        self.assertEqual(layer[6, 1, 0, 1], 0.)
        self.assertEqual(layer[4, 1, 3, 1], 0.)

    def test_three_dimensional_model_and_symmetric_pair(self):
        image = torch.rand((1, len(CHANNELS), 16, 16, 16))
        xyz = torch.tensor([[5., 6., 7.], [6., 6., 7.]])
        for architecture in ("unet3d", "residual3d"):
            model = VolumetricInstances(architecture, len(CHANNELS))
            fg, bnd, embedding, values = model(image, xyz, torch.ones((2, 3)))
            self.assertEqual(embedding.shape, (2, 8))
            self.assertTrue(torch.isfinite(fg).all())
            self.assertTrue(torch.isfinite(bnd).all())
            pairs = torch.tensor([[0, 1], [1, 0]])
            affinity = model.pair_logits(values, xyz * 1.5, pairs)
            torch.testing.assert_close(affinity[0], affinity[1])

    def test_one_group_per_return_numbered_only_with_measured_anchor(self):
        xyz = np.zeros((24, 3))
        xyz[12:, 0] = 30
        frames = np.array([[a, a + 1] for a in range(23) if a != 11])
        actor = {"xyz": xyz, "part": np.zeros(24, int), "anchor_uncertainty_mm": np.array(5.),
                 "anchor_xyz_world": np.array([56., 0., 0.]), "anchor_valid": np.array(True)}
        pred = {"foreground": np.ones(24), "boundary": np.zeros(24), "pairs": frames,
                "affinity": np.ones(len(frames)), "embedding": np.ones((24, 1))}
        prior = {"part_offset": [0., 0., 0.], "max_x_span": 15., "gap": 26., "spacing": 30.}
        decoded = decode(actor, pred, prior)
        np.testing.assert_array_equal(decoded["level"], np.repeat([4, 5], 12))
        actor["anchor_valid"] = np.array(False)
        abstained = decode(actor, pred, prior)
        np.testing.assert_array_equal(abstained["instance"], decoded["instance"])
        self.assertFalse(abstained["level"].any())


if __name__ == "__main__":
    unittest.main()
