"""Compact BCDU-Net adaptation for the published lumbar segmentation comparison."""

import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, channels):
    return nn.Sequential(nn.Conv2d(inputs, channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(channels), nn.ReLU(),
                         nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(channels), nn.ReLU())


class PairGate(nn.Module):
    """Bidirectional convolutional LSTM over the two co-located skip maps."""

    def __init__(self, channels):
        super().__init__()
        self.forward_cell = nn.Conv2d(2 * channels, 4 * channels, 3, padding=1)
        self.backward_cell = nn.Conv2d(2 * channels, 4 * channels, 3, padding=1)

    @staticmethod
    def sweep(cell, first, second):
        memory = hidden = torch.zeros_like(first)
        for value in (first, second):
            i, f, o, g = cell(torch.cat((value, hidden), dim=1)).chunk(4, dim=1)
            memory = f.sigmoid() * memory + i.sigmoid() * g.tanh()
            hidden = o.sigmoid() * memory.tanh()
        return hidden

    def forward(self, skip, decoder):
        return torch.cat((self.sweep(self.forward_cell, skip, decoder),
                          self.sweep(self.backward_cell, decoder, skip)), dim=1)


class UpsampleFuse(nn.Module):
    def __init__(self, inputs, channels):
        super().__init__()
        self.conversion = nn.Conv2d(inputs, channels, 1)
        self.gate = PairGate(channels)
        self.refine = block(2 * channels, channels)

    def forward(self, encoded, skip):
        aligned = F.interpolate(self.conversion(encoded), size=skip.shape[-2:], mode="nearest")
        return self.refine(self.gate(skip, aligned))


class LumbarBCDU(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(1, 12)
        self.second = block(12, 24)
        self.third = block(24, 36)
        self.dense_one = block(36, 48)
        self.dense_two = block(84, 48)
        self.dense_three = block(132, 48)
        self.up3 = UpsampleFuse(48, 36)
        self.up2 = UpsampleFuse(36, 24)
        self.up1 = UpsampleFuse(24, 12)
        self.predict = nn.Conv2d(12, 1, 1)

    def forward(self, x):
        first = self.first(x)
        second = self.second(F.max_pool2d(first, 2))
        third = self.third(F.max_pool2d(second, 2))
        bottom = F.max_pool2d(third, 2)
        a = self.dense_one(bottom)
        b = self.dense_two(torch.cat((bottom, a), dim=1))
        c = self.dense_three(torch.cat((bottom, a, b), dim=1))
        return self.predict(self.up1(self.up2(self.up3(c, third), second), first))
