"""Correct the Sacrum-adjacent supervision while preserving all other stock losses."""

import torch

from ..hybrid.losses import simulation_losses as stock_losses


def simulation_losses(output, target, part, owner):
    """Translate canonical L1–L5 into the stock loss's cranial-from-Sacrum ranks.

    The preparation reference stores canonical lumbar levels, so the true
    first cranial group is L5. Reversing 1..5 maps L5 to rank 1 and preserves
    the differences and equality used for all anonymous relation targets.
    """
    lumbar = (owner >= 1) & (owner <= 5)
    order_from_sacrum = torch.where(lumbar, 6 - owner, owner)
    return stock_losses(output, target, part, order_from_sacrum)
