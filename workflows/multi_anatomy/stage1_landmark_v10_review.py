"""Review the frozen graph experiment on its original measured vertices."""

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
from .stage1_landmark_v9_review import build_view, load_geometry, verify_map, viewer_template
from .stage1_landmark_v91_review import evidence_layers
from .stage1_landmark_v92_review import CONTEXT, SEMANTIC_NAMES, display_semantic, load_prediction
from .stage1_landmark_v93_review import encode_score
from .stage1_multilane_review import cameras, encode

PREFIX = "anatomical_graph"
ARMS = ("A0", "A1", "A2", "A3", "A4")
OPERATIONS = ("merge", "split", "reassign", "discover")
OPERATION_COLORS = ((.17, .55, .83), (.70, .34, .72), (.94, .57, .17), (.23, .71, .49))


def verify_arm(data, baseline, xyz, index):
    for key, expected in (("xyz_mm", xyz), ("vertex_index", index), ("semantic", baseline["semantic"]),
                          ("probability", baseline["probability"]),
                          ("decoder_eligible", baseline["decoder_eligible"])):
        np.testing.assert_array_equal(data[key], expected)
    part = np.asarray(data["semantic"])
    labels = np.asarray(data["membership"])
    eligible = np.asarray(data["decoder_eligible"], dtype=bool)
    if labels.shape != index.shape or np.any((labels >= 0) & (~eligible | (part >= 3))):
        raise ValueError("An instance contains a point outside the frozen target stream")
    shown = data.get("display_semantic", np.where((part < 3) & ~eligible, -1, part))
    shown = display_semantic(np.asarray(shown))
    np.testing.assert_array_equal(shown[eligible], part[eligible])
    if np.any((labels >= 0) & (shown >= 3)):
        raise ValueError("An instance contains a point displayed as non-target")
    return shown


def graph_payload(graph, baseline, index, origin, feature_names):
    xyz = graph["xyz_mm"]
    np.testing.assert_array_equal(xyz, baseline["xyz_mm"])
    np.testing.assert_array_equal(graph["vertex_index"], index)
    node = graph["vertex_node"]
    part = graph["node_part"]
    edge = graph["edge"]
    features = graph["features"]
    local = graph["edge_local"]
    centers = graph["node_xyz"]
    eligible = np.asarray(baseline["decoder_eligible"], dtype=bool)
    np.testing.assert_array_equal(node >= 0, eligible)
    if (centers.shape != (len(part), 3) or not np.isfinite(centers).all() or
            len(part) > 65534 or np.any(node < -1) or np.any(node >= len(part)) or
            edge.ndim != 2 or edge.shape[1] != 2 or np.any(edge < 0) or np.any(edge >= len(part)) or
            local.shape != (len(edge),) or not np.isin(local, (0, 1)).all() or
            np.any(~np.isin(part, (0, 1, 2))) or np.any(part[edge[:, 0]] != part[edge[:, 1]]) or
            features.shape != (len(edge), len(feature_names)) or not np.isfinite(features).all()):
        raise ValueError("Malformed measured graph")
    np.testing.assert_array_equal(part[node[eligible]], baseline["semantic"][eligible])
    np.testing.assert_array_equal(graph["node_g0"][node[eligible]], baseline["membership"][eligible])
    np.testing.assert_array_equal(np.bincount(node[eligible], minlength=len(part)), graph["node_size"])
    if len(edge):
        lo, hi = features.min(axis=0), features.max(axis=0)
    else:
        lo = hi = np.zeros(len(feature_names))
    scale = (hi.astype(float) - lo.astype(float)) / 65535.
    codes = np.zeros_like(features, dtype=np.float64)
    np.divide(features.astype(float) - lo, scale, out=codes, where=scale > 0)
    shown_centers = np.rint((centers - origin) * 10.)
    if np.max(np.abs(shown_centers), initial=0) > 32767:
        raise ValueError("Graph node coordinates exceed the display range")
    return {
        "vertex_node": encode(node + 1, "<u2"),
        "node_xyz": encode(shown_centers, "<i2"),
        "node_part": encode(part, "u1"),
        "node_size": encode(graph["node_size"], "<u2"),
        "node_g0": encode(graph["node_g0"] + 1, "<u2"),
        "edge": encode(edge, "<u2"),
        "edge_local": encode(local, "u1"),
        "features": encode(np.rint(codes), "<u2"),
        "feature_names": list(feature_names),
        "feature_min": lo.tolist(),
        "feature_step": scale.tolist(),
        "r2": encode(baseline["semantic"], "u1"),
        "s2_other": encode_score(baseline["other_score_s2"], index),
        "nodes": len(part),
        "edges": len(edge),
    }


def operation_masks(actions, node):
    """Encode nodes touched by each accepted operation, including intermediate moves."""
    mask = np.zeros(np.max(node, initial=-1) + 1, dtype=np.uint8)
    counts = dict.fromkeys(OPERATIONS, 0)
    for action in actions:
        kind = action["kind"]
        affected = np.asarray(action["nodes"], dtype=int)
        if (kind not in counts or not len(affected) or
                np.any((affected < 0) | (affected >= len(mask)))):
            raise ValueError("An accepted operation has invalid measured nodes")
        mask[affected] |= 1 << OPERATIONS.index(kind)
        counts[kind] += 1
    points = np.zeros(len(node), dtype=np.uint8)
    points[node >= 0] = mask[node[node >= 0]]
    return mask, points, counts


def comparison(path, case, xyz, camera, records, selected, truth, refs, errors, scores, baseline_arm="A0"):
    xy = xyz @ camera[:2].T
    part_ref = np.full(len(xyz), -1, dtype=int)
    qualified = truth >= 0
    part_ref[qualified] = np.asarray([r["part"] for r in refs])[truth[qualified]]
    before, after = records[baseline_arm], records[selected]
    part = before["semantic"]
    rgb_changes = np.tile([.56, .59, .63], (len(xyz), 1))
    for k, color in enumerate(OPERATION_COLORS):
        rgb_changes[(after["operation_mask"] & (1 << k)) > 0] = color
    operation_points = after["operation_mask"] > 0
    error_palette = np.asarray([[.70, .72, .75], [.21, .65, .44], [.92, .32, .28], [.95, .64, .15]])
    settings = (
        (part_ref, palette(truth, np.full(len(xyz), -1)), "Qualified instances"),
        (part, palette(before["cluster"], part), f"{baseline_arm} · frozen G0"),
        (part, palette(after["cluster"], part), f"{selected} · refined"),
        (np.where(operation_points, part, -1), rgb_changes, "Accepted operations"),
        (part_ref, error_palette[errors], f"{selected} · reference errors"),
    )
    fig, axes = plt.subplots(3, len(settings), figsize=(15, 9.1), layout="constrained")
    for c, row in enumerate(axes):
        for column, (axis, (labels, rgb, title)) in enumerate(zip(row, settings)):
            chosen = labels == c
            axis.scatter(*xy.T, c=[CONTEXT], s=.5, linewidths=0, rasterized=True)
            axis.scatter(*xy[chosen].T, c=rgb[chosen], s=3., linewidths=0, rasterized=True)
            if column in (1, 2):
                stats = scores[baseline_arm if column == 1 else selected]["groups"][NAMES[c]]
                axis.set_xlabel(f'{stats["matched_50"]}/{stats["reference"]} strict · '
                                f'{stats["matched_75"]}/{stats["reference"]} at 75% coverage', fontsize=8)
            if c == 0:
                axis.set_title(title, fontsize=10)
            if column == 0:
                axis.set_ylabel(NAMES[c])
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle(f"{case} · TP, SAP and SP graph refinement on measured surfaces", fontsize=13)
    fig.supxlabel("Operations · blue merge · purple split · orange reassign · green discover   |   "
                  "Errors · green matched · red other cluster · amber unresolved", fontsize=9)
    fig.savefig(path, dpi=142)
    plt.close(fig)


def html_files(output, actor, evaluator, title="V10 anatomical graph refinement"):
    for scene in actor.values():
        atlas = scene["v7"]
        if ("offline" in atlas or "CT_ref" in scene.get("layers", {}) or any(
                "offline" in view or any("reference" in row for row in view["regions"])
                for view in atlas["views"].values())):
            raise ValueError("Reference evidence in the actor review payload")
    script = Path(__file__).with_name("stage1_landmark_v10_viewer.js").read_text()
    template = (viewer_template()
                .replace("V9 measured anatomical part instances", title)
                .replace("Overlapping C0 components ", "Overlapping G0 instances ")
                .replace("q.sources.map(i=>'C'+(i+1))", "q.sources.map(i=>String(i))")
                .replace("showUnknown||a.current[i]||k===3", "showUnknown||a.current[i]||k>=3")
                .replace("window.addEventListener('resize',draw);rebuild();",
                         script + "\nwindow.addEventListener('resize',draw);rebuild();"))
    paths = []
    for suffix, scenes in (("_actor", actor), ("", evaluator)):
        target = output / f"{PREFIX}{suffix}.html"
        payload = json.dumps(scenes, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        html = template.replace("__DATA__", payload)
        if suffix:
            html = html.replace('<option value="evaluator">Offline evaluator</option>', "")
        target.write_text(html)
        paths.append(target)
    return paths


def representative_cases(requested, evaluation, arm):
    def change(case):
        rows = evaluation["sessions"][case]["scores"]
        return sum(rows[arm]["groups"][part]["matched_50"] - rows["A0"]["groups"][part]["matched_50"]
                   for part in NAMES[:3])

    return ({"s0014", "s1365", "s0629", "s1371", "s1336"} & requested) | {
        max(sorted(requested), key=change), min(sorted(requested), key=change),
    }


def render_session(output, case, row, graph, predictions, operation_logs, truth, refs, scores, selected, illustrated,
                   graph_digest, prediction_digests, action_digests, matrix, *, baseline_arm="A0",
                   draw_comparison=False, other=None):
    from .stage1_landmark_v10_graph import FEATURE_NAMES

    fused, visits = load_geometry(row)
    xyz = fused["xyz_mm"]
    index = np.arange(len(xyz))
    shifted_origin = xyz.mean(axis=0, dtype=np.float64)
    shifted = np.rint((xyz - shifted_origin) * 10.)
    if np.abs(shifted).max() > 32767:
        raise ValueError("Measured coordinates exceed the display range")
    side = np.full(len(xyz), -1, dtype=np.int8)
    baseline = predictions[baseline_arm]
    packed_graph = graph_payload(graph, baseline, index, shifted_origin, FEATURE_NAMES)
    initial = baseline["membership"]
    records, views, all_groups, affinity, masks = {}, {}, {}, {}, {}
    for arm, data in predictions.items():
        shown = verify_arm(data, baseline, xyz, index)
        groups, record, view = build_view(data["membership"], shown, data["probability"], side,
                                          xyz, shifted_origin, visits, initial)
        all_groups[arm], records[arm], views[arm] = groups, record, view
        actions = operation_logs.get(arm, [])
        if arm != baseline_arm:
            affinity[arm] = encode_score(data["edge_probability"], np.arange(len(graph["edge"])))
        node_mask, point_mask, counts = operation_masks(actions, graph["vertex_node"])
        masks[arm] = node_mask
        record["operation_mask"] = point_mask
        view["action_counts"] = counts
        view["operation_mask"] = encode(node_mask, "u1")
    chosen = records[selected]
    saved = {**chosen, "source_component": initial, "decoder_eligible": baseline["decoder_eligible"],
             "original_semantic": baseline["semantic"], "semantic_probability": baseline["probability"],
             "source_membership": predictions[selected]["membership"],
             "other_score_s2": baseline["other_score_s2"], "feature_names": np.asarray(FEATURE_NAMES)}
    for key in ("vertex_node", "node_xyz", "node_part", "node_g0", "node_size",
                "edge", "edge_local", "edge_distance", "features"):
        saved[key] = graph[key]
    for arm, data in predictions.items():
        saved[f"membership_{arm}"] = data["membership"]
        saved[f"node_operations_{arm}"] = masks[arm]
        if arm != baseline_arm:
            saved[f"edge_probability_{arm}"] = data["edge_probability"]
    export_map(output, case, xyz, saved, all_groups[selected], selected, row["cloud_sha256"],
               prediction_digests[selected], semantic_names=SEMANTIC_NAMES)
    verify_map(output / "maps" / case, xyz, index, chosen["cluster"])
    visits_by_vertex = membership(visits)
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
        "clustering": True, "method": selected,
        "graph": {**packed_graph, "illustrated": illustrated, "probability": affinity,
                  "baseline_arm": baseline_arm, "review_arms": list(predictions)},
        "frames": visits_by_vertex["frame"], "lanes": visits_by_vertex["lane"],
    }
    actor = {**geometry, "v7": {**atlas, "views": views}}
    enriched, errors = {}, {}
    for arm, view in views.items():
        enriched[arm], errors[arm] = evidence_layers(view, scores[arm], truth, records[arm]["cluster"])
    offline = {"identity": encode(np.maximum(truth + 1, 0), "<u2"),
               "identities": [r["identity"] for r in refs]}
    if other is not None:
        offline["expanded_semantic"] = encode(display_semantic(other), "u1")
    evaluator = {**geometry, "v7": {**atlas, "views": enriched, "offline": offline}}
    if draw_comparison:
        comparison(output / f"{case}_graph_comparison.png", case, xyz - shifted_origin, matrix["posterior"],
                   records, illustrated, truth, refs, errors[illustrated], scores, baseline_arm)
    audit = {
        "vertices": len(xyz), "xyz_and_indices_verified_formats": ["NPZ", "CSV", "PLY"],
        "cloud_sha256": row["cloud_sha256"], "graph_sha256": graph_digest,
        "nodes": len(graph["node_part"]), "edges": len(graph["edge"]),
        "anonymous_clusters_sha256": file_sha256(output / "maps" / case / "anonymous_clusters.json"),
        "prediction_sha256": prediction_digests,
        "action_sha256": action_digests,
    }
    return actor, evaluator, audit


def render(release, run, output, cases=None):
    source = sealed(release / "actor_manifest.json")["sessions"]
    locked = sealed(run / "freeze.json")
    selection = sealed(run / "selection.json")
    evaluation = sealed(run / "evaluation.json")
    for receipt in (locked, evaluation):
        check(release / "dataset.json", receipt["dataset_sha256"])
    check(run / "selection.json", locked["selection_sha256"])
    check(run / "freeze.json", evaluation["actor_freeze_sha256"])
    selected, illustrated = selection["selected"], selection["diagnostic_arm"]
    if (selected != locked["selected"] or selected not in ARMS or illustrated not in ARMS[1:] or
            not set(ARMS) <= locked["predictions"].keys()):
        raise ValueError("Selection and actor comparison seal disagree")
    authorized = set().union(*COHORTS.values())
    requested = authorized if cases is None else set(cases)
    if not requested or requested - authorized:
        raise ValueError("Viewer includes no sessions or an unauthorized session")
    exemplars = representative_cases(requested, evaluation, illustrated)
    output.mkdir(parents=True, exist_ok=True)
    matrix = cameras(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    actor, evaluator, receipts = {}, {}, {}
    for case in sorted(requested):
        row, scores = source[case], evaluation["sessions"][case]["scores"]
        path = run / "graph" / f"{case}.npz"
        check(path, locked["graphs"][case])
        with np.load(path, allow_pickle=False) as data:
            graph = dict(data)
        predictions = {arm: load_prediction(run, locked["predictions"], arm, case) for arm in ARMS}
        logs, action_digests = {}, {}
        for arm in ARMS[1:]:
            path = run / "actions" / arm / f"{case}.json"
            action_digests[arm] = locked["actions"][arm][case]
            check(path, action_digests[arm])
            logs[arm] = sealed(path)["operations"]
        truth, refs, _ = load_reference(release, case)
        actor[case], evaluator[case], receipts[case] = render_session(
            output, case, row, graph, predictions, logs, truth, refs, scores, selected, illustrated,
            locked["graphs"][case], {arm: locked["predictions"][arm][case] for arm in ARMS},
            action_digests, matrix, draw_comparison=case in exemplars)
        print(f"{case} {len(xyz)} measured vertices exported and verified", flush=True)
    vertices = sum(row["vertices"] for row in receipts.values())
    if requested == authorized and vertices != 159902:
        raise ValueError(f"Expected 159,902 measured vertices, got {vertices:,}")
    paths = html_files(output, actor, evaluator)
    freeze(output / "review_manifest.json", {
        "selected_arm": selected, "illustrated_arm": illustrated, "sessions": receipts, "vertices": vertices,
        "html_sha256": {p.name: file_sha256(p) for p in paths},
        "figure_sha256": {p.name: file_sha256(p) for p in sorted(output.glob("*_graph_comparison.png"))},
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
