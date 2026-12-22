"""Exact directional surface calibration and matched bootstrap utilities."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from engine import THRESHOLDS, ratios


@dataclass(frozen=True)
class Events:
    prediction: np.ndarray
    precise: np.ndarray
    found: np.ndarray
    reference: int

    def counts(self, threshold):
        threshold = np.asarray(threshold, dtype=np.float32)
        columns = [len(v) - np.searchsorted(v, threshold, side="left")
                   for v in (self.prediction, self.precise, self.found)]
        return np.stack((*columns, np.full_like(columns[0], self.reference)), axis=-1)


def events(trace, indices, depth, mass, none):
    """Collect transitions from the exact physical matches used by TraceGeometry."""
    ids = torch.as_tensor(indices, device=depth.device, dtype=torch.long)
    cols = torch.arange(150, device=depth.device)
    depth = depth.to(torch.long)
    on_lattice = (depth >= 0) & (depth < 200)
    accepted = on_lattice & trace.valid[depth.clamp(0, 199), cols] & (mass > none)
    confidence = torch.full((trace.ref_frames, 150), -1., device=depth.device)
    confidence[ids] = torch.where(accepted, mass.float(), -1.)
    depths = torch.full_like(confidence, -1, dtype=torch.int16)
    depths[ids] = depth.to(torch.int16)
    addressed = depths.flatten()[trace.ray]
    matches = (addressed >= trace.lower) & (addressed <= trace.upper)
    ref_mass = torch.where(matches, confidence.flatten()[trace.ray], -1.).amax(dim=1)
    precise = torch.zeros_like(confidence, dtype=torch.uint8).flatten()
    precise.scatter_reduce_(0, trace.ray.flatten(), matches.flatten().to(torch.uint8), reduce="amax")
    evaluated = np.zeros(trace.ref_frames, dtype=bool)
    evaluated[indices] = True
    ref_support = np.repeat(evaluated, trace.counts)
    masses = confidence[ids].flatten()
    hits = precise.reshape(-1, 150)[ids].flatten().bool()
    return Events(*(np.sort(v[v >= 0].cpu().numpy()) for v in (masses, masses[hits], ref_mass[ref_support])),
                  int(trace.counts[indices].sum()))


def concatenate(items):
    return Events(*(np.sort(np.concatenate([getattr(e, name) for e in items]))
                    for name in ("prediction", "precise", "found")),
                  sum(e.reference for e in items))


def select(tables, exact=True):
    """Equal mean over available protocols, with ties closest to .45 then lower."""
    per_protocol = defaultdict(list)
    for protocol, table in tables:
        if table.reference:
            per_protocol[protocol].append(table)
    if not per_protocol:
        raise ValueError("Calibration has no qualified references")
    groups = {k: concatenate(v) for k, v in per_protocol.items()}
    cutoffs = np.asarray(THRESHOLDS, dtype=np.float32)
    if exact:
        changed = np.concatenate([a.prediction for a in groups.values()])
        cutoffs = np.unique(np.concatenate((cutoffs, changed, np.array([0., 1.], np.float32))))
    values = np.mean([ratios(t.counts(cutoffs))[:, 2] for t in groups.values()], axis=0)
    tied = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-12))
    selected = min(tied, key=lambda i: (abs(float(cutoffs[i]) - .45), float(cutoffs[i])))
    return float(cutoffs[selected]), float(values[selected]), sorted(groups), len(cutoffs)
