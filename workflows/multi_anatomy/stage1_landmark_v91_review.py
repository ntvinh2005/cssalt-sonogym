"""Export exact measured rows and compare anonymous part cluster decoders."""

import argparse
from collections import defaultdict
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
from .stage1_landmark_v9_review import (
    build_view, embedding_colors, evaluation_layers, load_geometry, verify_map, viewer_template,
)
from .stage1_multilane_review import cameras, encode

PREFIX = "anatomical_instance_centers"
BASELINES = ("C0", "C1", "M1", "XYZ")
REPRESENTATIVE = {"s0010", "s1365", "s0629", "s1371", "s1336"}


def center_rows(data, clusters, origin):
    xyz, part, accepted, instance = (
        data[key] for key in ("centers_xyz_mm", "center_part", "center_accepted", "center_instance_id")
    )
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or any(x.shape != (len(xyz),) for x in (part, accepted, instance))
            or np.any(~np.isin(part, [0, 1, 2])) or np.any(~np.isin(accepted, [0, 1]))):
        raise ValueError("Malformed actor center arrays")
    canonical = {q["instance_id"]: (q["id"], q["part"]) for q in clusters}
    if (set(instance[accepted.astype(bool)]) != canonical.keys()
            or np.any(instance[~accepted.astype(bool)] != -1)
            or len(np.unique(instance[accepted.astype(bool)])) != np.sum(accepted)):
        raise ValueError("Accepted centers must correspond one-to-one with anonymous clusters")
    support = data.get("center_support", np.zeros(len(xyz), dtype=int))
    status = data.get("center_status", np.where(accepted, "accepted", "unaccepted"))
    if support.shape != part.shape or status.shape != part.shape:
        raise ValueError("Center evidence must align with candidate centers")
    rows = []
    for p, c, a, k, n, reason in zip(xyz, part, accepted, instance, support, status):
        group, cluster_part = canonical[k] if a else (-1, c)
        if cluster_part != c:
            raise ValueError("Center and cluster must use the same part")
        rows.append({"view_mm": (p - origin).tolist(), "part": int(c),
                     "accepted": bool(a), "cluster": group, "basin_points": int(n), "status": str(reason)})
    return rows


def representative_votes(votes, semantic, origin):
    if votes.shape != (len(semantic), 3) or not np.isfinite(votes).all():
        raise ValueError("Vote coordinates must align with original measured rows")
    rows = []
    for c in range(3):
        points = np.flatnonzero(semantic == c)
        chosen = points[np.linspace(0, len(points) - 1, min(64, len(points)), dtype=int)]
        rows.extend([int(i), *(votes[i] - origin).tolist()] for i in chosen)
    return rows


def duplicate_clusters(score):
    eligible = {r["identity"]: r["matched_cluster"] for r in score["references"] if r["eligible"]}
    repeated = defaultdict(list)
    for q in score["clusters"]:
        if q["dominant"] in eligible and not q["unresolved"]:
            repeated[q["part"], q["dominant"]].append(q)
    duplicates = []
    for (_, identity), rows in repeated.items():
        if len(rows) < 2:
            continue
        keep = max(rows, key=lambda q: (q["cluster"] == eligible[identity], q["coverage"],
                                       q["purity"], q["qualified"], -q["cluster"]))
        duplicates.extend(q["cluster"] for q in rows if q is not keep)
    return duplicates


def evidence_layers(view, score, truth, ids):
    enriched, error = evaluation_layers(view, score, truth, ids)
    duplicates = duplicate_clusters(score)
    enriched["offline"]["duplicate"] = encode(np.where(np.isin(ids, duplicates), ids + 1, 0), "<u2")
    return enriched, error


def comparison_figure(path, case, xyz, camera, truth, references, records, centers, selected):
    projected = xyz @ camera[:2].T
    arms = ("C1", "M1", "XYZ", selected)
    semantic = records[selected]["semantic"]
    reference_part = np.full(len(xyz), -1, dtype=int)
    labelled = truth >= 0
    reference_part[labelled] = np.asarray([r["part"] for r in references], dtype=int)[truth[labelled]]
    fig, axes = plt.subplots(2, 5, figsize=(15, 6.2), layout="constrained")
    for r, part in enumerate((1, 2)):
        for j, ax in enumerate(axes[r]):
            if j == 0:
                colors = palette(truth, np.full(len(xyz), -1, dtype=int))
            else:
                colors = palette(records[arms[j - 1]]["cluster"], semantic)
            at = (reference_part if j == 0 else semantic) == part
            ax.scatter(*projected.T, c="#d3d8dc", s=.5, linewidths=0, rasterized=True)
            ax.scatter(*projected[at].T, c=colors[at], s=3., linewidths=0, rasterized=True)
            if j == 4:
                for status in (False, True):
                    p = np.array([q["view_mm"] for q in centers
                                  if q["part"] == part and q["accepted"] == status])
                    if len(p):
                        ax.scatter(*(p @ camera[:2].T).T, marker="D" if status else "o", s=17 if status else 11,
                                   facecolors="#09a497" if status else "none",
                                   edgecolors="#12554e" if status else "#ae542e", linewidths=.7)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(NAMES[part])
    for ax, title in zip(axes[0], ("Qualified references", *arms)):
        ax.set_title(title)
    fig.suptitle(f"{case} · measured SAP and SP instances · filled diamonds are accepted centers")
    fig.savefig(path, dpi=145)
    plt.close(fig)


def review_template():
    html = viewer_template()
    insert = (Path(__file__).parent / "stage1_landmark_v91_viewer.js").read_text()
    return (html.replace("V9 measured anatomical part instances", "V9.1 anatomical instance center discovery")
            .replace('Label anatomical instances</label>',
                     'Label anatomical instances</label>'
                     '<div id="atlasCenterControls" hidden>'
                     '<label><input id="atlasAcceptedCenters" type="checkbox" checked>Accepted centers</label>'
                     '<label><input id="atlasCandidateCenters" type="checkbox" checked>Unaccepted candidates</label>'
                     '<label id="atlasVotesToggle"><input id="atlasVotes" type="checkbox">Predicted center vote vectors</label>'
                     '</div>')
            .replace("window.addEventListener('resize',draw);rebuild();",
                     insert + "\nwindow.addEventListener('resize',draw);rebuild();"))


def html_files(output, actor, evaluator):
    template = review_template()
    paths = []
    for scenes, suffix in ((actor, "_actor"), (evaluator, "")):
        target = output / f"{PREFIX}{suffix}.html"
        data = json.dumps(scenes, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        html = template
        if suffix:
            html = html.replace('<option value="evaluator">Offline evaluator</option>', "")
        target.write_text(html.replace("__DATA__", data))
        paths.append(target)
    return paths


def render(release, previous, run, output, cases=None):
    source = sealed(release / "actor_manifest.json")["sessions"]
    locked = sealed(run / "freeze.json")
    prior = sealed(previous / "freeze.json")
    evaluation = sealed(run / "evaluation.json")
    check(release / "dataset.json", locked["dataset_sha256"])
    check(release / "dataset.json", prior["dataset_sha256"])
    check(release / "dataset.json", evaluation["dataset_sha256"])
    check(run / "selection.json", locked["selection_sha256"])
    if "v9_freeze_sha256" in locked:
        check(previous / "freeze.json", locked["v9_freeze_sha256"])
    selected = sealed(run / "selection.json")["selected"]
    if evaluation["selected"] != selected or locked["selected"] != selected:
        raise ValueError("Actor and evaluator selections differ")
    check(run / "freeze.json", evaluation["actor_freeze_sha256"])
    arms = tuple(locked["predictions"])
    if selected not in arms:
        raise ValueError("Selected center arm missing from seal")
    authorized = set().union(*COHORTS.values())
    use_cases = sorted(cases if cases is not None else authorized)
    if set(use_cases) - authorized:
        raise ValueError("Viewer includes an unauthorized session")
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
        baseline = Path(row["frozen_clusters"])
        check(baseline, row["frozen_clusters_sha256"])
        side = np.full(len(xyz), -1, dtype=np.int8)
        records, views, hashes = {}, {}, {}
        with np.load(baseline, allow_pickle=False) as old:
            np.testing.assert_array_equal(old["xyz_mm"], xyz)
            np.testing.assert_array_equal(old["vertex_index"], index)
            semantic, probability, components = old["semantic"], old["probability"], old["C0__membership"]
            for arm in ("C0", "C1"):
                _, records[arm], views[arm] = build_view(
                    old[f"{arm}__membership"], semantic, probability, side, xyz, origin, visits, components,
                )
        for arm in (*BASELINES[2:], *arms):
            artifact_dir, seal = (previous, prior) if arm in BASELINES else (run, locked)
            artifact = artifact_dir / "predictions" / arm / f"{case}.npz"
            hashes[arm] = seal["predictions"][arm][case]
            check(artifact, hashes[arm])
            with np.load(artifact, allow_pickle=False) as data:
                for key, expected in (("xyz_mm", xyz), ("vertex_index", index),
                                      ("semantic", semantic), ("probability", probability)):
                    np.testing.assert_array_equal(data[key], expected)
                labels = data["membership"]
                clusters, records[arm], views[arm] = build_view(
                    labels, semantic, probability, side, xyz, origin, visits, components,
                )
                if arm == "M1":
                    views[arm]["arrays"]["embedding"] = encode(embedding_colors(data["embedding"]), "u1")
                if arm in arms:
                    views[arm]["centers"] = center_rows(data, clusters, origin)
                    if "votes_xyz_mm" in data:
                        views[arm]["votes"] = representative_votes(data["votes_xyz_mm"], semantic, origin)
                if arm == selected:
                    exported = {**records[arm], "source_component": components,
                                "semantic_probability": probability, "source_membership": labels}
                    exported.update({k: data[k] for k in ("centers_xyz_mm", "center_part", "center_accepted",
                                                         "center_instance_id", "center_support", "center_status",
                                                         "votes_xyz_mm") if k in data})
                    exported["center_cluster"] = np.asarray([q["cluster"] for q in views[arm]["centers"]], dtype=int)
                    export_map(output, case, xyz, exported, clusters, arm, row["cloud_sha256"], hashes[arm])
                    verify_map(output / "maps" / case, xyz, index, records[arm]["cluster"])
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
        atlas = {"clustering": True, "instanceCenters": True, "method": selected,
                 "frames": visit["frame"], "lanes": visit["lane"]}
        actor[case] = {**geometry, "v7": {**atlas, "views": views}}
        truth, refs, _ = load_reference(release, case)
        comparison = {}
        for arm, view in views.items():
            comparison[arm], _ = evidence_layers(view, scores[arm], truth, records[arm]["cluster"])
        offline = {"identity": encode(np.maximum(truth + 1, 0), "<u2"),
                   "identities": [r["identity"] for r in refs]}
        evaluator[case] = {**geometry, "v7": {**atlas, "views": comparison, "offline": offline}}
        if case in REPRESENTATIVE:
            comparison_figure(output / f"{case}_sap_sp.png", case, xyz - origin, matrix["posterior"],
                              truth, refs, records, views[selected]["centers"], selected)
        receipts[case] = {"vertices": len(xyz), "xyz_and_indices_verified_formats": ["NPZ", "CSV", "PLY"],
                          "cloud_sha256": row["cloud_sha256"], "prediction_sha256": hashes}
        print(f"{case} {len(xyz)} measured vertices exported and verified", flush=True)
    paths = html_files(output, actor, evaluator)
    freeze(output / "review_manifest.json", {
        "arm": selected, "sessions": receipts, "html_sha256": {p.name: file_sha256(p) for p in paths},
        "actor_freeze_sha256": file_sha256(run / "freeze.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    render(args.release, args.previous, args.run, args.save_dir or args.run / "review", args.cases)
