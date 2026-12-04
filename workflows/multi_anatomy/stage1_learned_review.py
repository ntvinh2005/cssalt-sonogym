"""Build comparable offline reconstruction views and a per-image prediction gallery."""

import argparse
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json
from .stage1_learned_labels import PROTOCOL
from .stage1_learned_surface import classify
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_review import cameras, encode


PALETTE = {
    "R2_raw": ([.30,.75,.55], "R2 Oracle echo-supported, raw"),
    "R2_fused": ([.29,.83,.62], "R2 Oracle echo-supported, fused"),
    "R3_raw": ([.67,.50,.93], "R3 strongest echo, raw"),
    "R3_fused": ([.58,.51,.94], "R3 strongest echo, fused"),
    "R4_raw": ([.32,.75,.98], "R4 learned, raw"),
    "R4_fused": ([.35,.76,1.], "R4 learned, fused"),
    "ct_reference_surface": ([.66,.68,.71], "Offline CT reference"),
}


def point_viewer(source, study, review, cases):
    viewer = {}
    for case in cases:
        original = source / "clouds" / case
        metrics = read_json(original / "evaluator/metrics.json")
        home = np.array(metrics["home_robot_base_mm"])
        camera = cameras(np.array(metrics["native_to_base_rotation"]))
        layers = {}
        fig, axes = plt.subplots(4, 3, figsize=(10, 11))
        for name, (color, label) in PALETTE.items():
            folder = (study / "actor" / case if name.startswith("R4") else original / "actor"
                      if name.startswith("R3") else original / "evaluator")
            cloud = read_cloud(folder / f"{name}.npz")
            points = (cloud["xyz_mm"]-home)
            xyz_encoded = np.rint(points*10)
            if len(points) and np.abs(xyz_encoded).max() > 32767:
                raise ValueError("point exceeds viewer encoding")
            layer = {"xyz": encode(xyz_encoded, "<i2"), "count": len(points), "name": label, "color": color,
                     "alpha": .32 if name == "ct_reference_surface" else .92, "size": 2.2}
            for key in ("lane", "level"):
                if key in cloud:
                    layer[key] = encode(cloud[key], "u1")
            if name.startswith("R4"):
                layer["confidence"] = encode(np.rint(np.clip(cloud["score"], 0, 1)*255), "u1")
            error = (study / "evaluation" / case if name.startswith(("R3", "R4")) else original / "evaluator")
            error = error / f"{name}_surface_error_mm.npy"
            if error.is_file():
                d = np.load(error)
                if len(d) != len(points):
                    raise ValueError("error colors are out of sync with points")
                layer["error"] = encode(np.rint(np.clip(d*10, 0, 65535)), "<u2")
            layers[name] = layer
            comparison = ["R2_fused", "R3_fused", "R4_fused", "ct_reference_surface"]
            if name in comparison:
                i = comparison.index(name)
                for j, (view, rot) in enumerate(camera.items()):
                    view_points = points @ rot.T
                    ax = axes[i, j]
                    ax.scatter(view_points[:,0], view_points[:,1], s=.6, color=color, alpha=.75)
                    ax.set(xlim=(-100, 100), ylim=(-115, 115), aspect="equal")
                    if i == 0:
                        ax.set_title(view.capitalize())
                    if j == 0:
                        ax.set_ylabel(label + "\n(mm)")
        viewer[case] = {"cameras": {k: v.tolist() for k, v in camera.items()}, "layers": layers}
        fig.suptitle(f"{case} | Matched frames and physical scale")
        fig.tight_layout()
        fig.savefig(review / f"{case}_surface_views.png", dpi=140)
        plt.close(fig)
    template = Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    (review / "reconstruction.html").write_text(template.replace("__DATA__", json.dumps(viewer, separators=(",", ":"))))


def gallery(source, study, review, case, cfg, *, arm="R4", n_uniform=5, n_extreme=3):
    data_dir, actor = study / "data", study / "actor" / case
    output = review / "gallery" / case
    output.mkdir(parents=True, exist_ok=True)
    with np.load(data_dir / f"{case}.npz", allow_pickle=False) as src:
        images, target, reference, frames, lanes = (src[k] for k in ("images", "target", "reference_row", "frame", "lane"))
    with np.load(actor / "columns.npz", allow_pickle=False) as pred:
        row, score, none = pred["row"], pred["confidence"], pred["none"]
    probability = np.load(actor / "probabilities.npy", mmap_mode="r")
    threshold = read_json(actor / "actor.json")["threshold"]
    pos, neg, accept, error = classify(target, row, score, none, threshold, cfg)
    match = accept & pos & (error <= cfg["matching_mm"])
    wrong = accept & (neg | (pos & ~match))
    miss = pos & ~match
    uncertainty = ~(pos | neg)
    r3 = read_cloud(source / "clouds" / case / "actor/R3_raw.npz")
    examples = {int(i): "Evenly spaced raster example" for i in np.linspace(0, len(images)-1, n_uniform, dtype=int)}
    for mask, name in [(match, "Most matched columns"), (wrong, "Most false detections"),
                       (miss, "Most missed echoes"), (uncertainty, "Most ignored columns")]:
        for i in np.argsort(-mask.sum(axis=1), kind="stable")[:n_extreme]:
            if mask[i].any() and i not in examples:
                examples[int(i)] = name
    gallery_rows = []
    x = np.arange(target.shape[-1])*cfg["spacing_mm"]
    for i, reason in sorted(examples.items()):
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 4.5), sharey=True)
        image = images[i]
        low, high = np.quantile(image, [.05, .98])
        for ax in axes:
            ax.imshow(image, cmap="gray", vmin=low, vmax=high, extent=(-.25, 74.75, 99.75, -.25), aspect="equal")
            ax.set_xlabel("Lateral image axis (mm)")
        axes[0].set_ylabel("Depth (mm)")
        axes[0].set_title("B-mode and R3")
        take = r3["frame"] == frames[i]
        axes[0].scatter(x[r3["pixel_col"][take]], r3["pixel_row"][take]*cfg["spacing_mm"], s=2, c="#dba6ff")
        axes[1].set_title("Offline supervision")
        for j in np.flatnonzero(uncertainty[i]):
            axes[1].axvspan(x[j]-.25, x[j]+.25, color="#ffd875", alpha=.16, lw=0)
        axes[1].scatter(x[pos[i]], reference[i,pos[i]]*cfg["spacing_mm"], s=4, c="#7d7aff", label="Interface")
        axes[1].scatter(x[pos[i]], target[i,pos[i]]*cfg["spacing_mm"], s=2, c="#5fe8ff", label="Qualified echo")
        axes[1].legend(loc="upper right", fontsize=6, title="Gold columns are ignored", title_fontsize=6)
        axes[2].set_title(f"{arm} depth probability")
        depth = probability[i,:-1].astype(float)
        axes[2].imshow(depth, cmap="inferno", vmin=0, vmax=.5, alpha=np.clip(depth*6, 0, .85),
                       extent=(-.25, 74.75, 99.75, -.25), aspect="equal")
        axes[3].set_title(f"{arm} scored detections")
        for mask, values, color, label in [(match, row, "#62eea5", "Matched"),
                                           (wrong, row, "#f76f7d", "False detection"),
                                           (miss, target, "#f6cc52", "Missed echo"),
                                           (accept & uncertainty, row, "#ffffff", "Accepted, ignored")]:
            axes[3].scatter(x[mask[i]], values[i,mask[i]]*cfg["spacing_mm"], s=3.5, c=color, label=label)
        axes[3].legend(loc="upper right", fontsize=6)
        fig.suptitle(f"{case} | Frame {frames[i]} | Lane {lanes[i]} | {reason}")
        fig.tight_layout()
        fn = output / f"frame_{frames[i]:04}.png"
        fig.savefig(fn, dpi=135)
        plt.close(fig)
        gallery_rows.append({"case": case, "frame": int(frames[i]), "lane": int(lanes[i]), "selection": reason,
                             "image": str(fn.relative_to(review)), "ignored": int(uncertainty[i].sum()),
                             "matched": int(match[i].sum()), "false_detections": int(wrong[i].sum()),
                             "missed": int(miss[i].sum())})
    return gallery_rows


def curves(study, review, fold, case):
    model = study / "folds" / fold
    calibration = read_json(model / "calibration.json")
    metrics = read_json(study / "evaluation" / case / "metrics.json")
    comparison = metrics["R3_R4_geometry"]
    losses = read_json(model / "history.json")
    receipt = read_json(model / "frozen.json")
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    axes[0].plot([r["epoch"] for r in losses], [r["fit_loss"] for r in losses], label="Fit")
    axes[0].plot([r["epoch"] for r in losses], [r["selection_loss"] for r in losses], label="Selection")
    axes[0].axvline(receipt["selected_epoch"], ls="--", color="#555", label="Selected epoch")
    axes[0].set(xlabel="Epoch", ylabel="Masked categorical cross-entropy")
    axes[0].legend(fontsize=7)
    for name, records in [("Calibration lanes", calibration),
                          ("Held out, descriptive", metrics["R4_held_out_pr_curve_descriptive_only"])]:
        summary = [r for r in records if r["precision"] is not None]
        axes[1].plot([a["recall"] for a in summary], [a["precision"] for a in summary], label=name)
        p = next(r for r in records if abs(r["threshold"]-receipt["threshold"]) < 1e-8)
        if p["precision"] is not None:
            axes[1].scatter(p["recall"], p["precision"], s=18)
    axes[1].legend(fontsize=7)
    axes[1].set(xlim=(0,1.02), ylim=(0,1.02), xlabel="Echo-matched recall", ylabel="Echo-matched precision")
    sweep = [r for r in metrics["R4_held_out_geometry_tradeoff_descriptive_only"] if r["outlier_fraction"] is not None]
    axes[2].plot([r["coverage_echo_supported"]["fraction"] for r in sweep],
                 [r["outlier_fraction"] for r in sweep], marker=".", label="R4 threshold sweep")
    for arm in ("R3", "R4"):
        r = comparison[f"{arm}_fused"]
        if r["outlier_fraction"] is not None:
            axes[2].scatter(r["coverage_echo_supported"]["fraction"], r["outlier_fraction"], label=f"{arm}, operating point")
    axes[2].set(xlim=(0,1.02), ylim=(0,1.02), xlabel="Fixed R2 coverage at 2 mm", ylabel="Fused outliers beyond 5 mm")
    axes[2].legend(fontsize=7)
    for kind, scores in metrics["confidence_histogram"].items():
        for field, style in [("depth_mass", "-"), ("none", "--")]:
            counts = np.asarray(scores[field])
            axes[3].plot(np.linspace(.025, .975, 20), counts/max(1, counts.sum()), style, label=f"{kind} {field}")
    axes[3].set(xlabel="Probability mass", ylabel="Fraction of columns in state")
    axes[3].legend(fontsize=6)
    fig.suptitle(f"{fold} | {case} held out | frozen threshold {receipt['threshold']:.2f}")
    fig.tight_layout()
    fig.savefig(review / f"{case}_curves.png", dpi=145)
    plt.close(fig)


def review(source, study):
    cfg = read_json(PROTOCOL)
    evaluated = {fold: case for fold, case in cfg["folds"].items()
                 if (study / "evaluation" / case / "metrics.json").exists()}
    if not evaluated:
        raise ValueError("no held-out fold available for visual review")
    directory = study / "review"
    directory.mkdir(exist_ok=True)
    point_viewer(source, study, directory, evaluated.values())
    items = []
    for fold, case in evaluated.items():
        validate_seal(study / "actor" / case / "actor.json")
        items.extend(gallery(source, study, directory, case, cfg))
        curves(study, directory, fold, case)
    write_json(directory / "gallery_manifest.json", items)
    gallery_html = []
    for case in evaluated.values():
        gallery_html.append(f"<h2>{case}</h2><p><a href='{case}_curves.png'>Training and evaluation curves</a></p>")
        for item in [item for item in items if item["case"] == case]:
            src = html.escape(item["image"], quote=True)
            gallery_html.append(
                f"<figure><a href='{src}'><img loading='lazy' src='{src}' alt='Frame {item['frame']} ultrasound panels'></a>"
                f"<figcaption>Frame {item['frame']} · lane {item['lane']} · {html.escape(item['selection'])} · "
                f"{item['matched']} matched · {item['false_detections']} false detections · {item['missed']} missed · "
                f"{item['ignored']} ignored columns</figcaption></figure>")
    (directory / "gallery.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        "<title>Phase 1 prediction gallery</title><style>body{font:16px system-ui;max-width:1160px;margin:auto;padding:24px}"
        "figure{margin:0 0 25px}img{width:100%;height:auto}figcaption{color:#404750}</style>"
        "<h1>Held-out bone surface predictions</h1><p><a href='reconstruction.html'>Interactive 3D reconstruction</a></p>"
        "<p>Ground truth and error markers are offline evaluation overlays. Click an image to inspect it at full resolution.</p>"
        + "".join(gallery_html) + "</html>")
    print(f"Built {len(items)} gallery examples and an interactive viewer for {len(evaluated)} cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    review(args.source, args.study)
