"""Regression checks for the matched joint and separate representation comparison."""
import unittest

import numpy as np
import torch

from run_stage1_confirmation import read_json
from workflows.multi_anatomy.stage1_landmark_v51_model import semantic_loss
from workflows.multi_anatomy.stage1_landmark_v9_model import instance_loss, supervision
from workflows.multi_anatomy.stage1_landmark_v91_decoder import decode
from workflows.multi_anatomy.stage1_landmark_v11_data import PROTOCOL, V9, V91, targets, validate_split
from workflows.multi_anatomy.stage1_landmark_v11_model import JointAnatomicalModel, centered, geometry, shared_grad
from workflows.multi_anatomy.stage1_landmark_v11_run import decoded, density_receipt


class V11Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.plan = read_json(PROTOCOL)
        cls.cfg = read_json(V9)
        cls.xyz = np.vstack([np.random.default_rng(c).normal((0, 0, c*10), 1.1, (12, 3))
                             for c in range(3)]).astype(np.float32)
        cls.semantics = np.r_[np.zeros(24, dtype=int), np.full(12, -1, dtype=int)]
        cls.identity = np.repeat([4, 30, -1], 12)
        cls.split = {**cls.plan, "decoder": read_json(V91), "decoder_factor": 1.}

    def tensors(self, ids):
        return [tuple(v if isinstance(v, int) else torch.from_numpy(v) for v in row)
                for row in supervision(self.xyz, ids, self.semantics, 12, 61)]

    def test_fixed_anatomy_split(self):
        train, test = tuple(self.plan["training"]), tuple(self.plan["internal_test"])
        validate_split(train, test, {"D12": train, "D16": train + test})
        with self.assertRaises(ValueError):
            validate_split(tuple(reversed(train)), test, {"D12": train, "D16": train + test})
        with self.assertRaises(PermissionError):
            targets(None, None, {"case": test[0]}, self.plan)

    def test_unknown_loss_masks(self):
        logits = torch.randn(len(self.xyz), 4, requires_grad=True)
        xyz = torch.randn(len(self.xyz), 8, requires_grad=True)
        loss, _ = instance_loss(xyz, self.tensors(self.identity), self.cfg)
        (loss + semantic_loss(logits, torch.from_numpy(self.semantics))).backward()
        self.assertEqual(float(logits.grad[24:].abs().sum()), 0.)
        self.assertEqual(float(xyz.grad[24:].abs().sum()), 0.)
        self.assertGreater(float(logits.grad[:24].abs().sum()), 0.)
        self.assertGreater(float(xyz.grad[:24].abs().sum()), 0.)

    def test_instance_permutation_preserves_loss(self):
        rng = np.random.default_rng(32)
        values = torch.from_numpy(rng.normal(0, .7, (36, 8)).astype(np.float32))
        remap = np.repeat([95, 1, -1], 12)
        a = instance_loss(values, self.tensors(self.identity), self.cfg)
        b = instance_loss(values, self.tensors(remap), self.cfg)
        for p, q in zip(a, b):
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_instance_loss_reaches_shared_and_semantic_parameters(self):
        torch.manual_seed(61)
        model = JointAnatomicalModel()
        logits, embedding = model(geometry(self.xyz, "cpu"), torch.from_numpy(centered(self.xyz, self.cfg)))
        loss, _ = instance_loss(embedding, self.tensors(self.identity), self.cfg)
        self.assertGreater(shared_grad(loss, model), 0.)
        gradient = torch.autograd.grad(loss, model.r2.out.weight)[0]
        self.assertGreater(float(gradient.abs().sum()), 0.)
        self.assertEqual(logits.shape, (len(self.xyz), 4))

    def test_geometry_is_exact_and_decoder_uses_only_public_inputs(self):
        public = {"xyz": self.xyz, "vertex_index": np.arange(len(self.xyz))}
        embedding = np.pad(centered(self.xyz, self.cfg), ((0, 0), (0, 5)))
        probability = np.repeat([[.95, .015, .015, .02]], len(self.xyz), axis=0)
        expected = decode(self.xyz, probability, self.split["decoder"], 1., embedding=embedding)
        result = decoded(public, self.split, probability, embedding)
        for key, value in expected.items():
            np.testing.assert_array_equal(result[key], value)
        np.testing.assert_array_equal(result["xyz_mm"], self.xyz)
        np.testing.assert_array_equal(result["vertex_index"], public["vertex_index"])
        self.assertNotIn("reference", result)
        density = density_receipt(result, self.split)
        np.testing.assert_array_equal(
            np.bincount(density["vertex_density_peak"]), result["center_support"]
        )


if __name__ == "__main__":
    unittest.main()
