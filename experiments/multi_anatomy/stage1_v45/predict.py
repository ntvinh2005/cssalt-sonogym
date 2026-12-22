"""Label-free measured-cloud inference. Only observations, weights and fitting priors are read."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from .model import MaskNet
from .data import features
from .evaluate import infer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--arm", choices=["B", "C"], required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with np.load(args.observations, allow_pickle=False) as z:
        obs = {
            k: z[k]
            for k in [
                "xyz",
                "vertex",
                "vertex_confidence",
                "vertex_lanes",
                "vertex_observations",
            ]
        }
    torch.set_num_threads(1)
    net = MaskNet(args.arm == "C").cuda().eval()
    net.load_state_dict(torch.load(args.checkpoint, weights_only=True))
    actor, levels = infer(net, obs, features(obs), json.loads(args.prior.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **actor, levels=levels)


if __name__ == "__main__":
    main()
