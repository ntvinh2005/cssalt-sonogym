"""Assemble public B5 aggregate receipts and private registered heatmap illustrations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write
from workflows.multi_anatomy.v36_surface import A3
from .observations import ROLE_NAMES, actor_views, targets


def pair_bootstrap(rows, left, right):
    a = {x["case"]: x for x in rows if x["arm"] == left}
    b = {x["case"]: x for x in rows if x["arm"] == right}
    assert set(a) == set(b) and len(a) == 44
    d = np.array([int(a[x]["lumbar_joint"]) - int(b[x]["lumbar_joint"]) for x in a])
    n = np.array([int(r["lumbar_den"]) for r in a.values()])
    rng = np.random.default_rng(41088)
    i = rng.integers(len(n), size=(10000, len(n)))
    gains = 100 * d[i].sum(axis=1) / n[i].sum(axis=1)
    return {"delta_bins": int(d.sum()), "ci95_pp": np.quantile(gains, [.025, .975]).tolist(),
            "improved": int((d > 0).sum()), "deteriorated": int((d < 0).sum())}


def publish(source, cache, public, private, historical):
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    output = json.loads((source / "scored" / "summary.json").read_text())
    with (source / "scored" / "fixed_per_anatomy.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    output["paired_consistency_minus_joint"] = pair_bootstrap(rows, "B5.4_consistency_joint", "B5.3_joint")
    output["paired_consistency_minus_legacy"] = pair_bootstrap(rows, "B5.4_consistency_joint", "B5.0_V40_C2R_coronal")
    output["fit_checkpoint_receipts"] = []
    counts = {}
    for root in sorted((source / "fit").glob("consistency-*")):
        for path in sorted(root.glob("fold-*/receipt.json")):
            fit = json.loads(path.read_text())
            keep = ("seed", "weight", "epochs", "best_epoch", "checkpoint_sha256", "updates", "selected_updates", "lr",
                    "weight_decay", "B5_components_parameters", "seconds_training", "smoke", "inner_validation_loss", "source_hashes")
            output["fit_checkpoint_receipts"].append({"fold": fit["fold"]["fold"], **{k: fit[k] for k in keep},
                       **{f"n_{k}": len(fit["fold"][k]) for k in ("fit", "validation", "test")}})
        counts[root.name] = 0
        for path in (root / "held").glob("*.npz"):
            with np.load(path, allow_pickle=False) as pred:
                counts[root.name] += len(pred["planes"])
    output.update({"held_sections": counts, "scheduler_jobs": {"fit": 56206582, "score": 56206921},
                   "fixed_scores_sha256": digest(source / "scored" / "fixed_per_anatomy.csv"),
                   "manifest_sha256": {key: digest(cache / key) for key in ("actor_manifest.json", "supervision_manifest.json", "folds.json")}})
    write(public / "aggregate_receipt.json", output)
    figures(source, cache, private, historical, rows)


def figures(source, cache, out, historical, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    actors = json.loads((cache / "actor_manifest.json").read_text())["cases"]
    chosen = sorted([row for row in rows if row["arm"] == "B5.4_consistency_joint"],
                    key=lambda x: int(x["lumbar_joint"]) - int(x["v34_lumbar"]))
    for name, item in zip(("largest_loss", "median_outcome", "largest_gain"), (chosen[0], chosen[len(chosen)//2], chosen[-1]), strict=True):
        case = item["case"]
        actor, coronal, transverse, planes = actor_views(cache / "actor" / f"{case}.npz", actors[case]["actor_sha256"])
        label = arrays(cache / "supervision" / f"{case}.npz")
        truth = targets(actor, label, coronal, transverse, planes)
        pred = arrays(source / "fit" / "consistency-0.10" / "held" / f"{case}.npz")
        frame = np.load(historical / A3 / "supervision" / case / "images.npy", mmap_mode="r")
        candidates = [(len(row), i) for i, row in enumerate(truth["landmark_points"])]
        _, idx = max(candidates)
        fig, panels = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
        panels[0, 0].imshow(frame[len(frame)//2, 0], cmap="gray", origin="upper")
        panels[0, 0].set_title("Acquired simulation B-mode")
        panels[0, 1].imshow(coronal[1].T, cmap="gray", origin="lower")
        panels[0, 1].imshow(pred["coronal"].T, cmap="inferno", origin="lower", alpha=.42, vmin=.3)
        panels[0, 1].set_title("Coronal projection and center heatmap")
        panels[0, 2].imshow(transverse[idx, 1].T, cmap="gray", origin="lower")
        panels[0, 2].set_title("Compounded transverse slab")
        for role, panel in enumerate(panels[1]):
            panel.imshow(transverse[idx, 1].T, cmap="gray", origin="lower")
            panel.imshow(pred["transverse"][idx, role].T, cmap="inferno", origin="lower", alpha=.50, vmin=.35)
            landmarks = truth["landmark_points"][idx]
            measured = landmarks[landmarks[:, 0] == role]
            panel.scatter(measured[:, 1], measured[:, 2], marker="+", color="cyan", s=40)
            panel.set_title(ROLE_NAMES[role] + " probability and qualified reference")
        for panel in panels.flat:
            panel.set_xticks([])
            panel.set_yticks([])
        fig.suptitle(name.replace("_", " ").capitalize() + " | held simulation anatomy")
        fig.savefig(out / f"{name}.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "cache", "public", "private", "historical"):
        parser.add_argument("--" + key, required=True, type=Path)
    options = parser.parse_args()
    publish(options.source, options.cache, options.public, options.private, options.historical)
