"""Regression checks for corrected Sacrum associations and semantic weighting."""

import unittest

import torch

from ..hybrid.losses import simulation_losses as stock_losses
from .losses_anchor import simulation_losses as anchor_losses
from .losses_balanced import simulation_losses as balanced_losses


def fixture(target):
    target = torch.tensor([target])
    _, width = target.shape
    logits = torch.zeros(1, width, 1, 5, requires_grad=True)
    anchor = torch.zeros(1, width, 1, 2, requires_grad=True)
    probability = torch.full((1, 21, width), 1. / 21.)
    row = target[..., None].clamp(0, 19)
    xyz = torch.zeros(1, width, 1, 3)
    xyz[0, :, 0, 0] = torch.arange(width) * 4.
    same = torch.zeros(1, width, 1, 8)
    same[..., 0] = 1.
    live = torch.ones_like(row, dtype=torch.bool)
    output = dict(probability=probability, base_probability=probability, context=True, part=logits,
                  anchor=anchor, row=row, same=same, xyz=xyz, live=live, axial_spacing=.5,
                  axial_origin=0., validity=torch.zeros_like(row, dtype=torch.float32),
                  refined_row=row.float())
    return output, target


class Repairs(unittest.TestCase):
    def test_true_sacrum_adjacency_updates_l5(self):
        output, target = fixture([5, 5, 5, 5, 20, -100])
        part = torch.tensor([[3, 0, 0, 0, -1, -1]])
        owner = torch.tensor([[0, 1, 5, 4, 0, 0]])
        before = stock_losses(output, target, part, owner)
        after = anchor_losses(output, target, part, owner)
        original, = torch.autograd.grad(before["anchor"], output["anchor"])
        repaired, = torch.autograd.grad(after["anchor"], output["anchor"])
        self.assertLess(original[0, 1, 0, 1].item(), 0)  # L1 erroneously attractive.
        self.assertGreater(original[0, 2, 0, 1].item(), 0)
        self.assertGreater(repaired[0, 1, 0, 1].item(), 0)
        self.assertLess(repaired[0, 2, 0, 1].item(), 0)  # L5 is attractive.
        torch.testing.assert_close(original[..., 0], repaired[..., 0], atol=0, rtol=0)
        for key in ("surface", "part", "relation", "validity", "depth"):
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)

    def test_part_classes_equal_with_unequal_counts(self):
        output, target = fixture([5, 5, 20, 20, 20, -100, 5])
        part = torch.tensor([[0, 2, -1, -1, -1, -1, -1]])
        owners = torch.tensor([[5, 5, 0, 0, 0, 0, 0]])
        balanced = balanced_losses(output, target, part, owners)
        anchor = anchor_losses(output, target, part, owners)
        grad, = torch.autograd.grad(balanced["part"], output["part"])
        # One TP and one SP example each equal the sum of all three BG gradients.
        torch.testing.assert_close(grad[0, 0, 0, 0], grad[0, 1, 0, 2])
        torch.testing.assert_close(grad[0, 0, 0, 0], grad[0, 2:5, 0, 4].sum())
        self.assertEqual(grad[0, 5:].abs().sum().item(), 0)
        for key in ("surface", "relation", "anchor", "validity", "depth"):
            torch.testing.assert_close(balanced[key], anchor[key], atol=0, rtol=0)

    def test_no_qualified_semantic_gradients(self):
        output, target = fixture([-100, 5])
        unknown = torch.full_like(target, -1)
        cost = balanced_losses(output, target, unknown, torch.zeros_like(target))["part"]
        gradient, = torch.autograd.grad(cost, output["part"])
        self.assertEqual(cost.item(), 0)
        self.assertEqual(gradient.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
