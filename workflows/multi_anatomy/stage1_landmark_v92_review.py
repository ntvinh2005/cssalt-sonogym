"""Render sealed foreground comparisons and export the original measured rows."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256

from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v8_review import NAMES, SEMANTIC, export_map, palette
from .stage1_landmark_v9_evaluate import COHORTS, load_reference
from .stage1_landmark_v9_review import build_view, load_geometry, verify_map
from .stage1_landmark_v91_review import center_rows, evidence_layers, review_template
from .stage1_multilane_review import cameras, encode

PREFIX = "semantic_foreground"
ARMS = ("S0", "S1", "S2", "S2-UNKNOWN")
SELECTED = "S2-UNKNOWN"
SEMANTIC_NAMES = (*NAMES, "Other", "UNKNOWN")
OTHER, UNKNOWN = 4, 5
CONTEXT = np.array([.82, .84, .87])
COLORS = np.vstack((SEMANTIC, [.64, .61, .57], [.40, .43, .46]))
REPRESENTATIVE = {"s0010", "s1365", "s0629", "s1371", "s1336"}


def display_semantic(target):
    target = np.asarray(target)
    if target.ndim != 1 or not np.isin(target, [-1, 0, 1, 2, 3, 4]).all():
        raise ValueError("Expected five semantic labels and UNKNOWN = -1")
    return np.where(target == -1, UNKNOWN, target).astype(np.uint8)


def verify_foreground(data, original, xyz, index):
    np.testing.assert_array_equal(data["xyz_mm"], xyz)
    np.testing.assert_array_equal(data["vertex_index"], index)
    semantic = display_semantic(data["semantic"])
    eligible = np.asarray(data["decoder_eligible"], dtype=bool)
    assigned = np.asarray(data["membership"]) >= 0
    if any(x.shape != index.shape for x in (eligible, assigned, semantic)):
        raise ValueError("Foreground fields do not align with the measured rows")
    if np.any(eligible & (semantic >= 3)) or np.any(assigned & ~eligible):
        raise ValueError("Only eligible TP, SAP and SP may enter a cluster")
    removed = np.asarray(data["removed"], dtype=bool)
    np.testing.assert_array_equal(removed, original & ~eligible)
    return semantic, removed


def comparison(path, case, xyz, camera, record, labels, truth, refs, centers):
    projected = xyz @ camera[:2].T
    reference_part = np.full(len(truth), -1)
    known = truth >= 0
    reference_part[known] = np.asarray([r["part"] for r in refs], dtype=int)[truth[known]]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2), layout="constrained")
    revised = labels[SELECTED]
    for row, part in enumerate((1, 2)):
        old = labels["S0"]["semantic"] == part
        new = revised["semantic"] == part
        removed = old & revised["removed"]
        verified_other = removed & (record["expanded_target"] == OTHER)
        for j, (ax, highlighted, color) in enumerate(zip(
                axes[row],
                (reference_part == part, old, removed, new, old | new),
                (palette(truth, np.full(len(truth), -1)), palette(labels["S0"]["cluster"], labels["S0"]["semantic"]),
                 np.where(verified_other[:, None], [[.64, .34, .10]], [[.70, .64, .49]]),
                 palette(revised["cluster"], revised["semantic"]), COLORS[revised["semantic"]]))):
            ax.scatter(*projected.T, c=[CONTEXT], s=.42, linewidths=0, rasterized=True)
            ax.scatter(*projected[highlighted].T, c=color[highlighted], s=3, linewidths=0, rasterized=True)
            if j in (1, 3):
                for accepted in (False, True):
                    pts = np.array([q["view_mm"] for q in centers["S0" if j == 1 else SELECTED]
                                    if q["part"] == part and q["accepted"] == accepted])
                    if len(pts):
                        ax.scatter(*(pts @ camera[:2].T).T, s=15, marker="D" if accepted else "o",
                                   facecolors="#0c9c93" if accepted else "none",
                                   edgecolors="#116964" if accepted else "#a55338", linewidths=.7)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(NAMES[part])
            if j == 2:
                ax.set_xlabel(f"{int(removed.sum())} removed · {int(verified_other.sum())} qualified Other", fontsize=8)
    for ax, label in zip(axes[0], ("Qualified instances", "Original D1-M1", "Removed target points",
                                  "Revised D1-M1", "Revised semantic labels")):
        ax.set_title(label, fontsize=10)
    fig.suptitle(f"{case} · SAP and SP foreground replay · brown indicates qualified Other in the removal panel")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def html_files(output, actor, evaluator):
    html = review_template()
    script = (Path(__file__).with_name("stage1_landmark_v92_viewer.js")).read_text()
    html = (html.replace("V9.1 anatomical instance center discovery", "V9.2 semantic foreground")
            .replace("Mean frozen class probability", "Mean class probability")
            .replace("Frozen R2 semantic classes", "Semantic labels for selected foreground")
            .replace("Clustering method</label>", "Foreground for D1-M1</label>")
            .replace("showUnknown||a.current[i]||k===3", "showUnknown||a.current[i]||k>=3")
            .replace("window.addEventListener('resize',draw);rebuild();",
                     script + "\nwindow.addEventListener('resize',draw);rebuild();"))
    result = []
    for scenes, suffix in ((actor, "_actor"), (evaluator, "")):
        target = output / f"{PREFIX}{suffix}.html"
        payload = json.dumps(scenes, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        rendered = html.replace("__DATA__", payload)
        if suffix:
            rendered = rendered.replace('<option value="evaluator">Offline evaluator</option>', "")
        target.write_text(rendered)
        result.append(target)
    return result


def load_prediction(run, hashes, arm, case):
    artifact = run / "predictions" / arm / f"{case}.npz"
    check(artifact, hashes[arm][case])
    with np.load(artifact, allow_pickle=False) as file:
        return dict(file)


def render(release, run, output, cases=None):
    source = sealed(release / "actor_manifest.json")["sessions"]
    locked = sealed(run / "freeze.json")
    evaluation = sealed(run / "evaluation.json")
    check(release / "dataset.json", locked["dataset_sha256"])
    check(release / "dataset.json", evaluation["dataset_sha256"])
    check(run / "selection.json", locked["selection_sha256"])
    check(run / "freeze.json", evaluation["actor_freeze_sha256"])
    authorized = set().union(*COHORTS.values())
    use_cases = sorted(cases if cases is not None else authorized)
    if set(use_cases) - authorized:
        raise ValueError("Viewer includes an unauthorized session")
    development = COHORTS["fitting"] | COHORTS["calibration"]
    reference_rows = {}
    for phase in {"development" if case in development else "held" for case in use_cases}:
        manifest = sealed(run / f"{phase}_reference_manifest.json")
        check(release / "dataset.json", manifest["dataset_sha256"])
        reference_rows.update(manifest["sessions"])
    output.mkdir(parents=True, exist_ok=True)
    matrix = cameras(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    actor, evaluator, receipts = {}, {}, {}
    for case in use_cases:
        row, scores = source[case], evaluation["sessions"][case]["scores"]
        fused, visits = load_geometry(row)
        xyz = fused["xyz_mm"]
        index = np.arange(len(xyz))
        origin = xyz.mean(axis=0, dtype=np.float64)
        shifted = np.rint((xyz - origin) * 10.)
        if np.abs(shifted).max() > 32767:
            raise ValueError("Viewer coordinate range exceeded")
        side = np.full(len(xyz), -1, dtype=np.int8)
        frozen = Path(row["frozen_clusters"])
        check(frozen, row["frozen_clusters_sha256"])
        with np.load(frozen, allow_pickle=False) as baseline:
            np.testing.assert_array_equal(baseline["xyz_mm"], xyz)
            np.testing.assert_array_equal(baseline["vertex_index"], index)
            components = baseline["C0__membership"]
        all_predictions = {arm: load_prediction(run, locked["predictions"], arm, case) for arm in ARMS}
        original = np.asarray(all_predictions["S0"]["decoder_eligible"], dtype=bool)
        records, views = {}, {}
        for arm, arrays in all_predictions.items():
            semantic, removed = verify_foreground(arrays, original, xyz, index)
            groups, record, view = build_view(arrays["membership"], semantic, arrays["probability"],
                                              side, xyz, origin, visits, components)
            view["centers"] = center_rows(arrays, groups, origin)
            view["arrays"]["removed"] = encode(removed, "u1")
            view["unresolved"] = int(np.sum((semantic < 3) & (record["cluster"] < 0)))
            records[arm], views[arm] = {**record, "removed": removed}, view
            if arm == SELECTED:
                saved = {**records[arm], "source_component": components,
                         "semantic_probability": arrays["probability"], "source_membership": arrays["membership"],
                         "decoder_eligible": arrays["decoder_eligible"],
                         "center_cluster": np.asarray([q["cluster"] for q in view["centers"]], dtype=int)}
                saved.update({k: arrays[k] for k in arrays if k.startswith("center")})
                saved.update({k: arrays[k] for k in ("confidence", "decoder_probability", "rejection", "part_changed")
                              if k in arrays})
                for compared in ARMS:
                    saved["semantic_" + compared] = display_semantic(all_predictions[compared]["semantic"])
                    saved["membership_" + compared] = all_predictions[compared]["membership"]
                export_map(output, case, xyz, saved, groups, arm, row["cloud_sha256"],
                           locked["predictions"][arm][case], semantic_names=SEMANTIC_NAMES)
                verify_map(output / "maps" / case, xyz, index, record["cluster"])
        visit = membership(visits)
        geometry = {
            "session_label": case, "cameras": {k: v.tolist() for k, v in matrix.items()}, "landmarks": [],
            "pointSources": np.column_stack([fused[k] for k in ("frame", "lane", "pixel_row", "pixel_col")]).tolist(),
            "layers": {"A_fused": {"xyz": encode(shifted, "<i2"), "count": len(xyz), "alpha": 1.,
                                   "color": [.71, .75, .79], "size": 3, "name": "Measured fused surface",
                                   "lane": encode(fused["lane"], "u1"),
                                   "observations": encode(fused["observations"], "<u2")}},
            "v5": {"predictions": {}, "cloud_sha256": row["cloud_sha256"]},
        }
        atlas = {"clustering": True, "instanceCenters": True, "foregroundCorrection": True, "method": SELECTED,
                 "frames": visit["frame"], "lanes": visit["lane"]}
        actor[case] = {**geometry, "v7": {**atlas, "views": views}}
        truth, refs, _ = load_reference(release, case)
        reference_path = run / "references" / f"{case}.npz"
        check(reference_path, reference_rows[case]["sha256"])
        with np.load(reference_path, allow_pickle=False) as file:
            reference = dict(file)
        np.testing.assert_array_equal(reference["xyz_mm"], xyz)
        np.testing.assert_array_equal(reference["vertex_index"], index)
        for field in ("common_target", "expanded_target"):
            if reference[field].shape != index.shape:
                raise ValueError("Semantic reference does not align with the measured rows")
        overlay = {arm: evidence_layers(view, scores[arm], truth, records[arm]["cluster"])[0]
                   for arm, view in views.items()}
        offline = {"identity": encode(np.maximum(truth + 1, 0), "<u2"),
                   "identities": [r["identity"] for r in refs],
                   "common_semantic": encode(display_semantic(reference["common_target"]), "u1"),
                   "expanded_semantic": encode(display_semantic(reference["expanded_target"]), "u1")}
        evaluator[case] = {**geometry, "v7": {**atlas, "views": overlay, "offline": offline}}
        if case in REPRESENTATIVE:
            comparison(output / f"{case}_sap_sp_foreground.png", case, xyz-origin, matrix["posterior"], reference,
                       records, truth, refs, {arm: view["centers"] for arm, view in views.items()})
        receipts[case] = {"vertices": len(xyz), "xyz_and_indices_verified_formats": ["NPZ", "CSV", "PLY"],
                          "cloud_sha256": row["cloud_sha256"],
                          "prediction_sha256": {arm: locked["predictions"][arm][case] for arm in ARMS}}
        print(f"{case} {len(xyz)} measured vertices exported and verified", flush=True)
    paths = html_files(output, actor, evaluator)
    freeze(output / "review_manifest.json", {
        "arm": SELECTED, "sessions": receipts, "html_sha256": {p.name: file_sha256(p) for p in paths},
        "actor_freeze_sha256": file_sha256(run / "freeze.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    render(args.release, args.run, args.save_dir or args.run / "review", args.cases)
