"""Export B2 aggregate receipts and private measured geometry illustrations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write

SCHEDULER = {"cache": 56205257, "unet3d": 56206171, "residual3d": 56206172, "scoring": 56206345}


def export(source, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "scheduler_job_id": SCHEDULER,
        "input_sha256": {name: digest(source / "cache" / name) for name in
                         ("actor_manifest.json", "supervision_manifest.json", "folds.json")},
        "arms": {},
    }
    for net in ("unet3d", "residual3d"):
        fit_root = source / net
        fits = [json.loads((fit_root / f"fold-{fold}" / "receipt.json").read_text()) for fold in range(5)]
        kept = ("seed", "checkpoint_sha256", "best_epoch", "epochs", "updates", "selected_updates", "lr", "weight_decay",
                "parameter_count", "seconds", "device", "torch", "source_hashes", "smoke")
        model = [{"fold": r["fold"]["fold"], **{key: r[key] for key in kept}} for r in fits]
        for row, record in zip(model, fits, strict=True):
            row.update({f"number_{partition}": len(record["fold"][partition]) for partition in ("fit", "validation", "test")})
        summary["arms"][net] = {
            "fits": model, "scores": json.loads((fit_root / "scored" / "summary.json").read_text()),
            "fixed_scores_sha256": digest(fit_root / "scored" / "per_anatomy.csv"),
        }
    write(output / "aggregate_receipt.json", summary)


def figures(source, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    palette = plt.get_cmap("tab10")
    for model in ("unet3d", "residual3d"):
        root = source / model / "scored"
        with (root / "per_anatomy.csv").open(newline="") as fh:
            entries = [row for row in csv.DictReader(fh) if row["arm"] == "3D_instances"]
        ranked = sorted(entries, key=lambda r: int(r["lumbar_joint"]) - int(r["v34_lumbar"]))
        for label, entry in zip(("least_affected", "median", "largest_loss"), (ranked[-1], ranked[len(ranked)//2], ranked[0]), strict=True):
            cid = entry["case"]
            actor = arrays(source / "cache" / "actor" / f"{cid}.npz")
            observed = actor["volume"][4] > 0
            prediction = arrays(root / "maps" / f"{cid}.npz")
            xyz = actor["xyz"]
            fig = plt.figure(figsize=(14, 8), layout="constrained")
            panel = fig.add_subplot(221)
            extent = [actor["origin_mm"][0], actor["origin_mm"][0] + 1.5*actor["volume"].shape[1],
                      actor["origin_mm"][1], actor["origin_mm"][1] + 1.5*actor["volume"].shape[2]]
            panel.imshow(actor["volume"][1].max(axis=-1).T, cmap="gray", extent=extent, origin="lower", aspect="equal")
            panel.set(title="Coronal maximum of measured compound", xlabel="Longitudinal x (mm)", ylabel="Lateral y (mm)")
            panel = fig.add_subplot(222)
            selected = np.isin(actor["part"], [0, 1, 2])
            panel.scatter(xyz[selected, 0], xyz[selected, 1], s=1.5, c=actor["incumbent_levels"][selected], cmap="tab10")
            panel.set(title="V34 numbered measured vertices", xlabel="Longitudinal x (mm)", ylabel="Lateral y (mm)", aspect="equal")
            for index, angle in ((223, 155), (224, -130)):
                panel = fig.add_subplot(index, projection="3d")
                groups = prediction["instance"]
                panel.scatter(*xyz[selected & (groups < 0)].T, s=.5, color="0.72")
                admitted = groups >= 0
                panel.scatter(*xyz[admitted].T, s=1.8, color=palette(groups[admitted] % 10))
                panel.set(xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)", title="Learned anonymous measured groups")
                panel.view_init(elev=21, azim=angle)
                panel.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1))
            fig.suptitle(f"{model} {label.replace('_', ' ')}  |  {observed.sum():,} observed compound voxels")
            fig.savefig(output / f"{model}_{label}.png", dpi=140)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "public", "private"):
        parser.add_argument("--" + key, required=True, type=Path)
    options = parser.parse_args()
    export(options.source, options.public)
    figures(options.source, options.private)
