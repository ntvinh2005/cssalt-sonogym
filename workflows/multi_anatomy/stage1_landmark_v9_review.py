"""Render anonymous part instances on their original measured surfaces."""

import argparse
import csv
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256

from .stage1_landmark_v6_data import check, fusion_membership, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v8_review import (
    NAMES, PLY, SEMANTIC, actor_view, evaluator_view, export_map, identify, palette,
)
from .stage1_landmark_v9_evaluate import COHORTS, groups_from_membership, load_reference
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_review import cameras, encode


PREFIX = "anatomical_part_instances"
REPRESENTATIVE = {"s0010", "s1365", "s0629", "s1371", "s1336"}


def embedding_colors(embedding):
    x = embedding.astype(np.float64) - embedding.mean(axis=0, dtype=np.float64)
    _, _, basis = np.linalg.svd(x, full_matrices=False)
    first = basis[:3]
    sign = np.sign(first[np.arange(len(first)), np.argmax(np.abs(first), axis=1)])
    projection = x @ (first * sign[:, None]).T
    lo, hi = np.percentile(projection, [2, 98], axis=0)
    normalized = np.full((len(projection), 3), .5)
    scale = hi - lo
    normalized[:, :len(first)] = np.clip(
        np.divide(projection - lo, scale, out=np.full_like(projection, .5), where=scale > 1e-8), 0, 1,
    )
    return np.rint(normalized * 255).astype(np.uint8)


def load_geometry(row):
    cloud_dir = Path(row["actor"])
    source_cloud = cloud_dir / "A_fused.npz"
    check(source_cloud, row["cloud_sha256"])
    fused = read_cloud(source_cloud)
    raw_path = cloud_dir / "A_raw.npz"
    check(raw_path, sealed(cloud_dir / "actor.json")["files"]["A_raw.npz"])
    raw = read_cloud(raw_path)
    if "raw_to_fused_path" in row:
        mapping_path = Path(row["raw_to_fused_path"])
        check(mapping_path, row["raw_to_fused_sha256"])
        with np.load(mapping_path, allow_pickle=False) as data:
            mapping = data["raw_to_fused"]
            np.testing.assert_array_equal(data["vertex_index"], np.arange(len(fused["xyz_mm"])))
    else:
        mapping = fusion_membership(raw, fused, 1.5)
    return fused, {"map": mapping, "frame": raw["frame"], "lane": raw["lane"]}


def build_view(labels, part, probability, side, xyz, origin, source, baseline):
    clusters = groups_from_membership(labels, part, side)
    canonical = np.full(len(xyz), -1, dtype=np.int32)
    for i, cluster in enumerate(clusters):
        indices = np.asarray(cluster["vertices"], dtype=int)
        canonical[indices] = i
        cluster["vertices"] = indices.tolist()
        cluster["sources"] = np.unique(baseline[indices][baseline[indices] >= 0]).tolist()
        cluster["events"] = []
        cluster["alternatives"] = []
    rows = identify(clusters, xyz, probability, origin, source)
    for c, name in enumerate(NAMES[:3]):
        for index, row in enumerate((q for q in rows if q["part"] == c), 1):
            row["identity"] = f"{name}_{index:03d}"
    arrays = {"semantic": part, "side": side, "cluster": canonical}
    return rows, arrays, actor_view(rows, arrays, baseline)


def verify_map(path, xyz, index, cluster):
    # Verify the preserved measured coordinates and indices in each numerical export.
    with np.load(path / "cluster_map.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["vertex_index"], index)
        np.testing.assert_array_equal(data["xyz_mm"], xyz)
        np.testing.assert_array_equal(data["cluster"], cluster)
    with (path / "cluster_map.csv").open(newline="") as fp:
        rows = list(csv.reader(fp))[1:]
    np.testing.assert_array_equal([int(row[0]) for row in rows], index)
    np.testing.assert_array_equal([[float(x) for x in row[1:4]] for row in rows], xyz)
    np.testing.assert_array_equal([int(row[5]) for row in rows], cluster)
    with (path / "cluster_map.ply").open("rb") as fp:
        for line in fp:
            if line == b"end_header\n":
                break
        vertices = np.fromfile(fp, dtype=PLY)
    np.testing.assert_array_equal(vertices["vertex_index"], index)
    np.testing.assert_array_equal(np.column_stack([vertices[k] for k in ("x", "y", "z")]), xyz)
    np.testing.assert_array_equal(vertices["cluster"], cluster)


def evaluation_layers(view, score, truth, cluster):
    if [q["instance_id"] for q in view["regions"]] != [q["instance_id"] for q in score["clusters"]]:
        raise ValueError("The scored instance IDs differ from the displayed instances")
    representation, errors = evaluator_view(view, score, truth, cluster)
    merged = [q["cluster"] for q in score["clusters"] if q["merged"]]
    fragmented = {
        r["cluster"] for q in score["references"] if len(q["fragments"]) > 1 for r in q["fragments"]
    }
    missed = [i for i, q in enumerate(score["references"]) if q["eligible"] and q["matched_cluster"] is None]
    for field, points in (
        ("merged", np.where(np.isin(cluster, merged), cluster + 1, 0)),
        ("fragmented", np.where(np.isin(cluster, list(fragmented)), cluster + 1, 0)),
        ("missed", np.where(np.isin(truth, missed), truth + 1, 0)),
    ):
        representation["offline"][field] = encode(points, "<u2")
    return representation, errors


def plot_comparison(output, case, xyz, camera_matrices, truth, baseline, baseline_part,
                    learned, learned_part, embedding_rgb, errors, arm):
    fig, axes = plt.subplots(2, 6, figsize=(17, 6.5), layout="constrained")
    error_palette = np.asarray([[.72, .74, .77], [.21, .65, .44], [.92, .32, .28], [.98, .68, .19]])
    colors = (
        SEMANTIC[baseline_part],
        palette(truth, np.where(truth == -2, 3, -1)),
        palette(baseline, baseline_part),
        palette(learned, learned_part),
        embedding_rgb / 255.,
        error_palette[errors],
    )
    for row, camera in enumerate(("posterior", "oblique")):
        projected = xyz @ camera_matrices[camera][:2].T
        for col, rgb in enumerate(colors):
            ax = axes[row, col]
            ax.scatter(*projected.T, c=rgb, s=1.3, linewidths=0, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            if col == 0:
                ax.set_ylabel(camera.title())
    titles = ("Frozen R2-61", "Qualified instances", "Frozen V8 C1", f"{arm} instances",
              "Embedding PCA · RGB", "Matched / wrong / unresolved")
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=10)
    fig.suptitle(f"{case} · individual anatomical structures on measured points", fontsize=14)
    fig.savefig(output / f"{case}_before_after.png", dpi=145)
    plt.close(fig)


def viewer_template():
    here = Path(__file__).parent
    html = (here / "stage1_multilane_viewer.html").read_text()
    script = (here / "stage1_landmark_v8_viewer.js").read_text()
    script = script.replace("parts[q.part]+' · '+sides[q.side+1],", "parts[q.part],")
    script = script.replace("Source components ", "Overlapping C0 components ")
    script += "\n" + (here / "stage1_landmark_v9_viewer.js").read_text()
    html = html.replace("/* V7_VIEWER_EXTENSION */", script)
    html = html.replace("Phase 1 ultrasound surfaces", "V9 measured anatomical part instances")
    html = html.replace("<body>", '<body class="anatomicalMap">')
    html = html.replace("drag to rotate · scroll to zoom", "drag to rotate · Shift-drag to pan · scroll to zoom")
    html = html.replace('<label for="atlasLevel">Level filter</label><select id="atlasLevel"></select>',
                        '<label for="atlasMethod">Clustering method</label><select id="atlasMethod"></select>')
    html = html.replace('<label for="atlasSide">Side filter</label><select id="atlasSide"></select>',
                        '<select id="atlasSide" hidden aria-hidden="true"></select>')
    html = html.replace('<label><input id="atlasEvidence" type="checkbox"> Counting sequences and sacral edge</label>', '')
    html = html.replace("Sequence analysis", "Measured instances")
    html = html.replace("Label measured regions", "Label anatomical instances")
    html = html.replace("Measured region</label>", "Anatomical instance</label>")
    html = re.sub(r'<small>Oracle clouds.*?</small>',
                  '<small>Numerical exports preserve original measured coordinates.</small>', html)
    return html.replace('<fieldset id="semanticControls" hidden>', '<fieldset id="semanticControls" style="display:none">')


def save_viewer(output, template, scenes, actor_only=False):
    suffix = "_actor" if actor_only else ""
    target = output / f"{PREFIX}{suffix}.html"
    block = json.dumps(scenes, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = template.replace("__DATA__", block)
    if actor_only:
        html = html.replace('<option value="evaluator">Offline evaluator</option>', "")
    target.write_text(html)
    return target


def render(release, run, selected, output, cases=None):
    output.mkdir(parents=True, exist_ok=True)
    manifest = sealed(release / "actor_manifest.json")["sessions"]
    evaluation = sealed(run / "evaluation.json")
    if "selected" in evaluation and evaluation["selected"] != selected:
        raise ValueError("The requested arm differs from the sealed selection")
    if "dataset_sha256" in evaluation:
        check(release / "dataset.json", evaluation["dataset_sha256"])
    scores = evaluation["sessions"]
    actor, evaluator, receipts = {}, {}, {}
    matrix = cameras(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    authorized = set().union(*COHORTS.values())
    for case in cases or sorted(authorized):
        if case not in authorized:
            raise ValueError(f"Review cohort is not authorized for {case}")
        row = manifest[case]
        if row["role"] not in {"training", "new_training", "calibration", "historical_validation", "evaluation"}:
            raise ValueError(f"Review cohort is not authorized for {case}")
        fused, source = load_geometry(row)
        xyz = fused["xyz_mm"]
        vertex_index = np.arange(len(xyz))
        origin = xyz.mean(axis=0, dtype=np.float64)
        shifted = np.rint((xyz - origin) * 10)
        if np.abs(shifted).max() > 32767:
            raise ValueError(f"Viewer coordinate range exceeded for {case}")
        frozen = Path(row["frozen_clusters"])
        learned = run / "predictions" / selected / f"{case}.npz"
        check(frozen, row["frozen_clusters_sha256"])
        with np.load(frozen, allow_pickle=False) as z, \
             np.load(learned, allow_pickle=False) as q:
            for coords in (z["xyz_mm"], q["xyz_mm"]):
                np.testing.assert_array_equal(coords, xyz)
            for index in (z["vertex_index"], q["vertex_index"]):
                np.testing.assert_array_equal(index, vertex_index)
            initial = z["C0__membership"]
            embeds = embedding_colors(q["embedding"])
            cases_by_arm = {
                arm: (z[arm + "__membership"], z["semantic"], z["probability"], z[arm + "__side"])
                for arm in ("C0", "C1")
            }
            cases_by_arm[selected] = (q["membership"], q["semantic"], q["probability"],
                                      np.full(len(xyz), -1, dtype=np.int8))
            records, views = {}, {}
            for arm, (labels, part, probability, side) in cases_by_arm.items():
                groups, arrays, views[arm] = build_view(labels, part, probability, side, xyz, origin, source, initial)
                records[arm] = arrays
                if arm == selected:
                    views[arm]["arrays"]["embedding"] = encode(embeds, "u1")
                    arr = {**arrays, "source_component": initial, "semantic_probability": probability,
                           "embedding": q["embedding"], "source_membership": labels}
                    export_map(output, case, xyz, arr, groups, arm, row["cloud_sha256"], file_sha256(learned))
                    verify_map(output / "maps" / case, xyz, vertex_index, arrays["cluster"])
        visit = membership(source)
        geometry = {
            "session_label": case, "cameras": {k: v.tolist() for k, v in matrix.items()}, "landmarks": [],
            "pointSources": np.column_stack([fused[k] for k in ("frame", "lane", "pixel_row", "pixel_col")]).tolist(),
            "layers": {"A_fused": {
                "xyz": encode(shifted, "<i2"), "count": len(xyz), "alpha": 1., "color": [.71, .75, .79], "size": 3,
                "name": "Measured fused surface", "lane": encode(fused["lane"], "u1"),
                "observations": encode(fused["observations"], "<u2"),
            }},
            "v5": {"predictions": {}, "cloud_sha256": row["cloud_sha256"]},
        }
        atlas = {"clustering": True, "method": selected, "frames": visit["frame"], "lanes": visit["lane"]}
        actor[case] = {**geometry, "v7": {**atlas, "views": views}}

        truth, refs, _ = load_reference(release, case)
        eval_views = {}
        for arm, view in views.items():
            eval_views[arm], error = evaluation_layers(
                view, scores[case]["scores"][arm], truth, records[arm]["cluster"],
            )
            if arm == selected and case in REPRESENTATIVE:
                base = records["C1"]
                plot_comparison(output, case, xyz - origin, matrix, truth, base["cluster"], base["semantic"],
                                records[arm]["cluster"], records[arm]["semantic"], embeds, error, arm)
        offline = {"identity": encode(np.maximum(truth + 1, 0), "<u2"),
                   "identities": [ref["identity"] for ref in refs]}
        evaluator[case] = {**geometry, "v7": {**atlas, "views": eval_views, "offline": offline}}
        receipts[case] = {"vertices": len(xyz), "xyz_and_indices_verified_formats": ["NPZ", "CSV", "PLY"],
                          "cloud_sha256": row["cloud_sha256"], "predictions_sha256": file_sha256(learned)}
        print(f"{case} {len(xyz)} vertices exported and verified", flush=True)
    template = viewer_template()
    exported = (save_viewer(output, template, actor, True), save_viewer(output, template, evaluator))
    freeze(output / "review_manifest.json", {
        "arm": selected, "sessions": receipts, "html_sha256": {p.name: file_sha256(p) for p in exported},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("selected")
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    render(args.release, args.run, args.selected, args.save_dir or args.run / "review", args.cases)
