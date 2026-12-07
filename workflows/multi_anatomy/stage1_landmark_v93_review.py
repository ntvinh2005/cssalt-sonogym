"""Review sealed foreground filtering and verify exact measured cluster exports."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256

from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v8_review import NAMES, export_map, palette
from .stage1_landmark_v9_evaluate import COHORTS, load_reference
from .stage1_landmark_v9_review import build_view, load_geometry, verify_map
from .stage1_landmark_v91_review import center_rows, evidence_layers, review_template
from .stage1_landmark_v92_review import (
    CONTEXT, OTHER, SEMANTIC_NAMES, display_semantic,
    load_prediction, verify_foreground,
)
from .stage1_multilane_review import cameras, encode

PREFIX = "conservative_foreground"
ARMS = ("G0", "S2", "G1", "G2")
REPRESENTATIVE = {"s0010", "s0014", "s1365", "s0629", "s1371", "s1336", "s1082_recovery"}


def encode_score(values, index):
    if values.shape != index.shape or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Other probabilities must align with every measured vertex and be in [0, 1]")
    return encode(np.rint(65535. * values), "<u2")


def verify_arm(arm, arrays, baseline, xyz, index):
    original = np.asarray(baseline["decoder_eligible"], dtype=bool)
    part, removed = verify_foreground(arrays, original, xyz, index)
    displayed = display_semantic(arrays["display_semantic"])
    eligible = np.asarray(arrays["decoder_eligible"], dtype=bool)
    original_labels = baseline["semantic"]
    np.testing.assert_array_equal(arrays["original_semantic"], original_labels)
    np.testing.assert_array_equal(displayed[eligible], part[eligible])
    if arm != "S2":
        if np.any(eligible & ~original):
            raise ValueError("Conservative filtering admitted previously ineligible points")
        np.testing.assert_array_equal(part[eligible], original_labels[eligible])
        np.testing.assert_array_equal(arrays["decoder_probability"][eligible],
                                      baseline["decoder_probability"][eligible])
        if np.any(displayed[removed] < OTHER):
            raise ValueError("A conservative veto must display as Other or UNKNOWN")
    return displayed, eligible, removed


def comparison(path, case, xyz, camera, records, selected, truth, refs, reference, scores):
    coords = xyz @ camera[:2].T
    reference_part = np.full(len(xyz), -1, dtype=int)
    labelled = truth >= 0
    reference_part[labelled] = np.asarray([r["part"] for r in refs], dtype=int)[truth[labelled]]
    before, after = records["G0"], records[selected]
    expanded = reference["expanded_target"]
    fig, axes = plt.subplots(3, 4, figsize=(13, 9.1), layout="constrained")
    for c, row in enumerate(axes):
        excluded = (before["original_semantic"] == c) & after["removed"]
        verified_other = excluded & (expanded == OTHER)
        removed_target = excluded & np.isin(expanded, [0, 1, 2])
        removal_colors = np.tile([.62, .57, .52], (len(xyz), 1))
        removal_colors[verified_other] = [.25, .57, .71]
        removal_colors[removed_target] = [.77, .22, .18]
        for j, (ax, shown, rgb) in enumerate(zip(row, (
                reference_part == c, before["semantic"] == c, after["semantic"] == c, excluded,
        ), (
                palette(truth, np.full(len(xyz), -1)), palette(before["cluster"], before["semantic"]),
                palette(after["cluster"], after["semantic"]), removal_colors,
        ))):
            ax.scatter(*coords.T, c=[CONTEXT], s=.52, linewidths=0, rasterized=True)
            ax.scatter(*coords[shown].T, c=rgb[shown], s=3.2, linewidths=0, rasterized=True)
            if j in (1, 2):
                record = before if j == 1 else after
                candidates = [p["view_mm"] for p in record["centers"] if p["part"] == c and p["accepted"]]
                if candidates:
                    points = np.asarray(candidates) @ camera[:2].T
                    ax.scatter(*points.T, marker="D", s=13, facecolors="none",
                               edgecolors="#087b72", linewidths=.8)
                insufficient = scores["G0" if j == 1 else selected]["groups"][NAMES[c]]["unsupported"]
                ax.set_xlabel(f"{len(candidates)} centers · {insufficient} with sparse references", fontsize=8)
            if j == 0:
                ax.set_ylabel(NAMES[c])
            if j == 3:
                ax.set_xlabel(f"{excluded.sum()} rejected · {verified_other.sum()} Other · "
                              f"{removed_target.sum()} qualified target", fontsize=8)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, title in zip(axes[0], ("Qualified instances", "G0 · original D1-M1",
                                  f"{selected} · filtered D1-M1", "Points removed from original stream")):
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"{case} · measured anatomy · removal panel shows qualified Other in blue "
                 "and qualified target anatomy in red", fontsize=12)
    fig.savefig(path, dpi=142)
    plt.close(fig)


def html_files(output, actor, evaluator):
    html = review_template()
    script = Path(__file__).with_name("stage1_landmark_v93_viewer.js").read_text()
    html = (html.replace("V9.1 anatomical instance center discovery", "V9.3 conservative foreground filtering")
            .replace("Mean frozen class probability", "Mean target class probability")
            .replace("Frozen R2 semantic classes", "Displayed anatomy and UNKNOWN")
            .replace("Clustering method</label>", "Foreground for D1-M1</label>")
            .replace("showUnknown||a.current[i]||k===3", "showUnknown||a.current[i]||k>=3")
            .replace("window.addEventListener('resize',draw);rebuild();",
                     script + "\nwindow.addEventListener('resize',draw);rebuild();"))
    result = []
    for suffix, scenes in (("_actor", actor), ("", evaluator)):
        target = output / f"{PREFIX}{suffix}.html"
        payload = json.dumps(scenes, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        rendered = html.replace("__DATA__", payload)
        if suffix:
            rendered = rendered.replace('<option value="evaluator">Offline evaluator</option>', "")
        target.write_text(rendered)
        result.append(target)
    return result


def render(release, v92_run, run, output, cases=None, comparison_arm=None):
    source = sealed(release / "actor_manifest.json")["sessions"]
    locked = sealed(run / "freeze.json")
    evaluation = sealed(run / "evaluation.json")
    for receipt in (locked, evaluation):
        check(release / "dataset.json", receipt["dataset_sha256"])
    check(run / "selection.json", locked["selection_sha256"])
    check(run / "freeze.json", evaluation["actor_freeze_sha256"])
    selected = locked["selected"]
    arms = tuple(arm for arm in ARMS if arm in locked["predictions"])
    if not {"G0", "G1", "S2"} <= set(arms) or selected not in arms:
        raise ValueError("The actor freeze is missing a comparison or the selected arm")
    comparison_arm = comparison_arm or (selected if selected != "G0" else "G1")
    if comparison_arm not in {"G1", "G2"} or comparison_arm not in arms:
        raise ValueError("The visual comparison requires a frozen G1 or G2 arm")
    authorized = set().union(*COHORTS.values())
    requested = set(cases) if cases is not None else authorized
    if not requested or requested - authorized:
        raise ValueError("Viewer includes no sessions or an unauthorized session")
    development = COHORTS["fitting"] | COHORTS["calibration"]
    reference_rows = {}
    for phase in {"development" if case in development else "held" for case in requested}:
        manifest = sealed(v92_run / f"{phase}_reference_manifest.json")
        check(release / "dataset.json", manifest["dataset_sha256"])
        reference_rows.update(manifest["sessions"])
    output.mkdir(parents=True, exist_ok=True)
    matrix = cameras(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    actor, evaluator, receipts = {}, {}, {}
    for case in sorted(requested):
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
        predictions = {arm: load_prediction(run, locked["predictions"], arm, case) for arm in arms}
        r2 = predictions["G0"]
        score_keys = ["other_score_s2"]
        if "G2" in arms:
            score_keys.append("other_score_binary")
        scores_for_view = {key: encode_score(r2[key], index) for key in score_keys}
        records, views = {}, {}
        for arm, arrays in predictions.items():
            displayed, eligible, removed = verify_arm(arm, arrays, r2, xyz, index)
            for key in score_keys:
                np.testing.assert_array_equal(r2[key], arrays[key])
            groups, record, view = build_view(
                arrays["membership"], displayed, arrays["probability"], side, xyz, origin, visits, components,
            )
            view["centers"] = center_rows(arrays, groups, origin)
            view["arrays"]["removed"] = encode(removed, "u1")
            view["arrays"]["eligible"] = encode(eligible, "u1")
            records[arm] = {
                **record, "removed": removed, "centers": view["centers"],
                "original_semantic": arrays["original_semantic"],
            }
            views[arm] = view
            if arm == selected:
                saved = {**record, "source_component": components, "decoder_eligible": eligible,
                         "removed": removed, "original_semantic": r2["semantic"],
                         "semantic_probability": arrays["probability"], "source_membership": arrays["membership"],
                         "center_cluster": np.asarray([q["cluster"] for q in view["centers"]], dtype=int)}
                saved.update({key: arrays[key] for key in arrays if key.startswith("center")})
                saved.update({key: r2[key] for key in score_keys})
                for compared, candidate in predictions.items():
                    for key in ("membership", "decoder_eligible", "removed", "display_semantic"):
                        saved[f"{key}_{compared}"] = candidate[key]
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
        atlas = {
            "clustering": True, "instanceCenters": True, "method": selected,
            "conservativeForeground": {
                "comparison": comparison_arm, "original_part": encode(r2["semantic"], "u1"), **scores_for_view,
            },
            "frames": visit["frame"], "lanes": visit["lane"],
        }
        actor[case] = {**geometry, "v7": {**atlas, "views": views}}
        truth, refs, _ = load_reference(release, case)
        reference_path = v92_run / "references" / f"{case}.npz"
        check(reference_path, reference_rows[case]["sha256"])
        with np.load(reference_path, allow_pickle=False) as file:
            reference = dict(file)
        np.testing.assert_array_equal(reference["xyz_mm"], xyz)
        np.testing.assert_array_equal(reference["vertex_index"], index)
        overlay = {arm: evidence_layers(view, scores[arm], truth, records[arm]["cluster"])[0]
                   for arm, view in views.items()}
        offline = {"identity": encode(np.maximum(truth + 1, 0), "<u2"),
                   "identities": [r["identity"] for r in refs],
                   "expanded_semantic": encode(display_semantic(reference["expanded_target"]), "u1")}
        evaluator[case] = {**geometry, "v7": {**atlas, "views": overlay, "offline": offline}}
        if case in REPRESENTATIVE:
            comparison(output / f"{case}_foreground_comparison.png", case, xyz-origin, matrix["posterior"],
                       records, comparison_arm, truth, refs, reference, scores)
        receipts[case] = {
            "vertices": len(xyz), "xyz_and_indices_verified_formats": ["NPZ", "CSV", "PLY"],
            "cloud_sha256": row["cloud_sha256"],
            "anonymous_clusters_sha256": file_sha256(output / "maps" / case / "anonymous_clusters.json"),
            "prediction_sha256": {arm: locked["predictions"][arm][case] for arm in arms},
        }
        print(f"{case} {len(xyz)} measured vertices exported and verified", flush=True)
    vertices = sum(row["vertices"] for row in receipts.values())
    if requested == authorized and vertices != 159902:
        raise ValueError(f"Expected 159,902 measured vertices across the authorized sessions, received {vertices:,}")
    paths = html_files(output, actor, evaluator)
    freeze(output / "review_manifest.json", {
        "selected_arm": selected, "illustrated_filter": comparison_arm, "sessions": receipts,
        "vertices": vertices,
        "html_sha256": {path.name: file_sha256(path) for path in paths},
        "figure_sha256": {path.name: file_sha256(path) for path in sorted(output.glob("*_foreground_comparison.png"))},
        "actor_freeze_sha256": file_sha256(run / "freeze.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("v92_run", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--comparison", choices=("G1", "G2"))
    args = parser.parse_args()
    render(args.release, args.v92_run, args.run, args.save_dir or args.run / "review", args.cases, args.comparison)
