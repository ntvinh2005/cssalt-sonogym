"""Export anonymized fit accounting and checkpoint fingerprints."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, verified


def read(path):
    return json.loads(path.read_text())


def summarize(records, output):
    grouped = defaultdict(list)
    for arm, row in records:
        grouped[arm].append(row)
    for arm, rows in grouped.items():
        output[arm] = {
            "fits": len(rows),
            "optimizer_updates": sum(row["updates"] for row in rows),
            "frame_exposures": sum(row["frames"] for row in rows),
            "max_gpu_bytes": max(row["peak"] for row in rows),
            "fitting_seconds": sum(row["seconds"] for row in rows),
            "selected_epoch_range": [min(row["epoch"] for row in rows), max(row["epoch"] for row in rows)],
        }


def export(study, simulation_root=None, include_real=True):
    aggregate, hashes = {}, {}
    sim, real = [], []
    if simulation_root is None:
        simulation_root = study/"simulation"
    for card in sorted(simulation_root.glob("seed-*/*/*/completed.json")):
        done = read(card)
        root = card.parent
        selected = root/"selected.pt"
        verified(selected, done["selected_sha256"])
        runtime = read(root/"runtime.json")
        curve = read(root/"curve.json")
        arm = runtime["arm"]
        key = f"simulator-{arm}-{runtime['seed']}-fold{runtime['fold']}"
        hashes[key] = dict(checkpoint=done["selected_sha256"], receipt=digest(card))
        epochs = curve["epochs"]
        if done["updates"] != epochs[-1]["updates"] or len(epochs) != done["epochs"]:
            raise ValueError("Checkpoint and training curve disagree")
        sim.append((arm, dict(updates=done["updates"], frames=sum(row["frames"] for row in epochs),
                              peak=max(row["peak_bytes"] for row in epochs), seconds=done["seconds"],
                              epoch=curve["selection_epoch"])))
    real_cards = (study/"real"/"fits").glob("*/*/fit.json") if include_real else ()
    for card in sorted(real_cards):
        fit = read(card)
        verified(card.with_name("best.pt"), fit["checkpoint_sha256"])
        arm = fit["arm"]
        key = f"real-{arm}-{fit['seed']}-fold{fit['roles']['fold']}"
        hashes[key] = dict(checkpoint=fit["checkpoint_sha256"], receipt=digest(card))
        real.append((arm, dict(updates=fit["updates"], frames=fit["real_centers"],
                               peak=fit["peak_allocated_bytes"], seconds=fit["seconds"],
                               epoch=fit["selected_epoch"])))
    summarize(sim, aggregate)
    summarize(real, aggregate)
    return dict(arms=aggregate, sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--simulation-root", type=Path)
    parser.add_argument("--without-real", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = export(args.study, args.simulation_root, not args.without_real)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
