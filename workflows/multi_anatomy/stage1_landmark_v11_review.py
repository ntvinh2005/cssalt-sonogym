"""Export the measured comparison and render WebGL only when its gate passes."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v8_evaluation import PARTS
from .stage1_landmark_v8_review import export_map, palette
from .stage1_landmark_v9_review import (
    build_view, embedding_colors, evaluation_layers, load_geometry, save_viewer, verify_map, viewer_template,
)
from .stage1_landmark_v11_data import ARMS, actor, sources, targets
from .stage1_landmark_v11_evaluate import output, verified_frozen_predictions
from .stage1_multilane_review import cameras, encode


def training_curves(out, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for arm in ARMS[1:]:
        train = sealed(out / "checkpoints" / arm / "training.json")
        histories = train["history"]
        for index, (ax, mode) in enumerate(zip(axes, ("semantic", "instance")), 1):
            curve = histories.get(mode, histories.get("joint"))
            if curve is not None:
                ax.plot(np.arange(1, len(curve) + 1), np.asarray(curve)[:, index], label=arm)
            ax.set(xlabel="Epoch", ylabel="Mean loss per scene", title=mode.capitalize())
            ax.legend()
    fig.savefig(folder / "training_curves.png", dpi=165)
    plt.close(fig)


def comparison(folder, sid, xyz, camera, truth, refs, arrays, scores, *, arms=ARMS):
    projected = xyz @ camera[:2].T
    ref_part = np.full(len(xyz), -1, dtype=np.int8)
    if truth is not None:
        known = truth >= 0
        ref_part[known] = np.asarray([r["part"] for r in refs])[truth[known]]
    labels = (("Qualified reference",) if truth is not None else ()) + tuple(arms)
    fig, axes = plt.subplots(3, len(labels), figsize=(13, 9), layout="constrained")
    for part, row in enumerate(axes):
        for col, (label, ax) in enumerate(zip(labels, row)):
            is_reference = label == "Qualified reference"
            selected = ref_part == part if is_reference else arrays[label]["semantic"] == part
            groups = truth if is_reference else arrays[label]["cluster"]
            rgb = palette(groups, np.full(len(xyz), -1, dtype=np.int8))
            ax.scatter(*projected.T, s=.55, c="#c8cfd6", linewidths=0, rasterized=True)
            ax.scatter(*projected[selected].T, s=2.4, c=rgb[selected], linewidths=0, rasterized=True)
            if not is_reference and scores is not None:
                r = scores[label]["groups"][PARTS[part]]
                ax.set_xlabel(f"{r['matched_50']}/{r['reference']} strict · {r['matched_75']}/{r['reference']} at 75%")
            if col == 0:
                ax.set_ylabel(PARTS[part])
            if part == 0:
                ax.set_title(label)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{sid} · Anatomical instances on measured posterior surfaces")
    fig.savefig(folder / f"{sid}_comparison.png", dpi=135)
    plt.close(fig)


def review(data, out):
    split = sealed(out / "split.json")
    frozen = verified_frozen_predictions(out, split)
    evaluation = sealed(out / "evaluation.json")
    check(out / "prediction_freeze.json", evaluation["prediction_freeze_sha256"])
    selected = evaluation["selected"]
    required = evaluation["gate"]["visualization"]
    actor_scenes, evaluator_scenes, receipts = {}, {}, {}
    bundle = sources(data)
    folder = out / "review"
    folder.mkdir(exist_ok=True)
    training_curves(out, folder)
    matrix = cameras(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    for case in split["internal_test"]:
        row, scene = actor(data, bundle, case)
        ref = targets(data, bundle, scene, split, frozen)
        scores = evaluation["sessions"][case]["scores"]
        fused, visit = load_geometry(row)
        xyz = scene["xyz"]
        np.testing.assert_array_equal(fused["xyz_mm"], xyz)
        origin = xyz.mean(axis=0, dtype=np.float64)
        shifted = np.rint((xyz - origin) * 10)
        if np.abs(shifted).max() > 32767:
            raise ValueError("Viewer coordinate range exceeded")
        maps, views, enriched, hashes = {}, {}, {}, {}
        predictions = {a: output(out, frozen, a, case) for a in ARMS}
        baseline = predictions["B0"]["membership"]
        for arm, result in predictions.items():
            groups, values, view = build_view(result["membership"], result["semantic"], result["probability"],
                                               np.full(len(xyz), -1, np.int8), xyz, origin, visit, baseline)
            maps[arm] = values
            fields = {k: v for k, v in result.items() if k not in ("xyz_mm", "vertex_index", "semantic")}
            export_map(folder / arm, case, xyz,
                       {**values, **fields, "source_component": baseline}, groups, arm,
                       row["cloud_sha256"], frozen["predictions"][arm][case])
            target = folder / arm / "maps" / case
            verify_map(target, xyz, scene["vertex_index"], values["cluster"])
            hashes[arm] = {path.name: file_sha256(path) for path in sorted(target.iterdir())}
            if required:
                view["arrays"]["embedding"] = encode(embedding_colors(result["embedding"]), "u1")
                views[arm] = view
                enriched[arm], _ = evaluation_layers(view, scores[arm], ref["truth"], values["cluster"])
        comparison(folder, case, xyz - origin, matrix["posterior"], ref["truth"], ref["references"], maps, scores)
        receipts[case] = {"vertices": len(xyz), "exact_xyz_and_vertex_index": True, "exports": hashes}
        if not required:
            continue
        visits = membership(visit)
        geometry = {"session_label": case, "cameras": {k: v.tolist() for k, v in matrix.items()}, "landmarks": [],
                    "pointSources": np.column_stack([fused[k] for k in ("frame", "lane", "pixel_row", "pixel_col")]).tolist(),
                    "layers": {"A_fused": {"xyz": encode(shifted, "<i2"), "count": len(xyz), "alpha": 1.,
                              "color": [.71, .75, .79], "size": 3, "name": "Measured fused surface",
                              "lane": encode(fused["lane"], "u1"), "observations": encode(fused["observations"], "<u2")}},
                    "v5": {"predictions": {}, "cloud_sha256": row["cloud_sha256"]}}
        info = {"clustering": True, "method": selected, "baseline_arm": "B0",
                "frames": visits["frame"], "lanes": visits["lane"]}
        actor_scenes[case] = {**geometry, "v7": {**info, "views": views}}
        evaluator_scenes[case] = {**geometry, "v7": {**info, "views": enriched,
            "offline": {"identity": encode(np.maximum(ref["truth"] + 1, 0), "<u2"),
                        "identities": [item["identity"] for item in ref["references"]]}}}
    html = {}
    if required:
        template = (viewer_template().replace("V9 measured anatomical part instances", "V11 measured anatomical instances")
                    .replace("Overlapping C0 components ", "Overlapping frozen G0 instances "))
        html = {p.name: file_sha256(p) for p in (save_viewer(folder, template, actor_scenes, True),
                                                   save_viewer(folder, template, evaluator_scenes))}
    receipt(folder / "review_manifest.json", {"selected": selected, "interactive_required": required,
                                             "sessions": receipts, "html_sha256": html})
