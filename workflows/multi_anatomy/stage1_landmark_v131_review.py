"""Review sealed V13.1 numbering on the original measured vertices."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v7_study import json_value
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v9_review import PREFIX, build_view, evaluation_layers, load_geometry, save_viewer, viewer_template
from .stage1_landmark_v101_review import index
from .stage1_landmark_v13_data import ARMS, reference_data, scenes
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v13_review import NAMES, numerical
from .stage1_multilane_review import cameras, encode


RULES = ("B0", "B1", "B2", "B3")
FAMILIES = ("TP", "SAP", "TP-SAP", "TP-SAP-SP")
ROLE_CASES = {"calibration": 4, "retrospective": 12}


def template(version="V13.1", extension=""):
    html = viewer_template().replace("V9 measured anatomical part instances", f"{version} measured vertebral labels")
    html = html.replace("const parts=['TP','SAP','SP','Sacrum'];", "const parts=['TP','SAP','SP','Sacrum','Other'];")
    html = html.replace("[.68,.40,.89]]", "[.68,.40,.89],[.58,.61,.64]]")
    html = html.replace("Anonymous anatomical clusters", "Original anatomical instances")
    html = html.replace("label.textContent=q.identity;", "label.textContent=q.levelLabel||q.identity;")
    html = html.replace("Float32Array.from(decode(l.xyz,Int16Array),v=>v/10)",
                        "Float32Array.from(decode(l.xyz,Float32Array),(v,i)=>v-l.origin[i%3])")
    script = Path(__file__).with_name("stage1_landmark_v131_viewer.js").read_text()
    needle = "window.addEventListener('resize',draw);rebuild();"
    if html.count(needle) != 1:
        raise ValueError("The viewer initialization contract has changed")
    return html.replace(needle, script + "\n" + extension + needle)


def anchor_metadata(anchor, origin):
    if not anchor:
        return None
    edge = anchor.get("s")
    interval = anchor.get("interval")
    if edge is None and interval is None:
        points = []
    else:
        values = [edge, *(interval or ())]
        points = [anchor_marker(s, anchor, origin) if s is not None else None for s in values]
    return {"valid": anchor.get("valid", False), "edge": edge, "interval": interval,
            "reason": anchor.get("reason"), "markers": points,
            "uncertainty_mm": anchor.get("uncertainty_mm"),
            "source": anchor.get("source", anchor.get("name", anchor.get("kind")))}


def anchor_marker(s, anchor, origin):
    lateral = anchor.get("lateral")
    position = anchor.get("anchor_xyz")
    return [-s - origin[0], (origin[1] if lateral is None else lateral) - origin[1],
            0. if position is None else position[2] - origin[2]]


def marking(anchor, size):
    support = np.zeros(size, np.uint8)
    vertices = np.asarray(anchor.get("vertices", ()), int)
    if np.any((vertices < 0) | (vertices >= size)):
        raise ValueError("The displayed anchor does not index the measured cloud")
    support[vertices] = 1
    return support


def chain_markers(chain, locations):
    return [{"slot": p["slot"], "vertices": [locations[i] for i in p["members"] if i in locations]}
            for p in chain["positions"]]


def metadata(pred, result, original_anchor, improved_anchor, origin, locations, labels):
    absolute, relative, _, flags = labels
    anchor = result["anchor"]
    anchors = result.get("anchor_candidates", ())
    if isinstance(anchors, dict):
        anchors = [{"name": name, **candidate} for name, candidate in anchors.items()]
    size = len(absolute)
    family = np.zeros(size, np.uint8)
    chains = {}
    for part, name in enumerate(NAMES[:3]):
        chain = result["chains"][name]
        chains[name] = chain_markers(chain, locations)
        ids = [i for position in chain["positions"] for i in position["members"]]
        family[np.isin(pred["membership"], ids)] |= 1 << part
    bins = {"absolute": absolute, "relative": relative, "flags": flags, "family": family,
            "original_sacrum": marking(original_anchor, size), "improved_sacrum": marking(improved_anchor, size)}
    return {"bins": {k: encode(v, "u1") for k, v in bins.items()},
            "anchor": anchor_metadata(anchor, origin),
            "original_anchor": anchor_metadata(original_anchor, origin),
            "improved_anchor": anchor_metadata(improved_anchor, origin),
            "anchor_candidates": [anchor_metadata(a, origin) for a in anchors],
            "first_level": result["first_level"], "hypotheses": result.get("hypotheses", []),
            "positions": chain_markers(result, locations), "chains": chains,
            "primary": result["primary"], "reason": result["reason"]}


def choose_view(available, selected):
    arm, method = selected["arm"], selected["method"]
    family = selected.get("family", "")
    aliases = {"TP/SAP": "TP-SAP", "TP/SAP/SP": "TP-SAP-SP", "C1": "TP", "C2": "SAP",
               "C3": "TP-SAP", "C4": "TP-SAP-SP"}
    family = aliases.get(family, family)
    variant = f"{arm}/{method}/{family}"
    key = variant if variant in available else f"{arm}/{method}"
    if key not in available:
        raise ValueError(f"Selected numbering is absent from the actor receipt: {selected!r}")
    return key


def methods_for(actor, required=None):
    methods = actor["rules"]
    if required is None:
        required = {*RULES, *(f"B3/{family}" for family in FAMILIES)}
    if not required <= methods.keys():
        raise ValueError(f"Measured review methods are absent: {sorted(required - methods.keys())}")
    return methods


def actor_views(out, sid, predicted, xyz, indices, actors, visits, origin, selected, *,
                required=None, export_rules=RULES, metadata_fn=metadata, map_fn=None,
                anchor_fn=None, shown=None, arms=ARMS):
    views, exports, proxy = {}, {}, {}
    for arm in arms:
        pred = actors[arm]
        methods = methods_for(predicted[arm], required)
        rows, arrays, view = build_view(pred["membership"], pred["semantic"], pred["probability"],
                                        np.full(len(xyz), -1, np.int8), xyz, origin, visits, pred["membership"])
        locations = {r["instance_id"]: r["anchor_view_mm"] for r in view["regions"]}
        proxy[arm] = arrays["cluster"]
        if anchor_fn is None:
            original_anchor, improved_anchor = (methods[key]["anchor"] for key in ("B0", "B1"))
        else:
            original_anchor, improved_anchor = anchor_fn(methods)
        for rule, value in methods.items():
            if shown is not None and rule not in shown and f"{arm}/{rule}" != selected:
                continue
            labels = maps(pred, value) if map_fn is None else map_fn(pred, value, rule)
            evidence = {q["id"]: q for q in value["clusters"]}
            if set(locations) != set(evidence):
                raise ValueError(f"Numbering changed the original membership in {sid}/{arm}/{rule}")
            regions = []
            for region in view["regions"]:
                q = evidence[region["instance_id"]]
                level = f"L{q['level']}_{NAMES[q['part']]}" if q["level"] else "UNKNOWN_LEVEL"
                regions.append({**region, "levelLabel": level, "numbering": q})
            view_key = f"{arm}/{rule}"
            views[view_key] = {**view, "regions": regions,
                               "labeling": metadata_fn(pred, value, original_anchor, improved_anchor,
                                                    origin, locations, labels)}
            folder = out/"review/maps"/sid/arm/rule
            if rule in export_rules or view_key == selected:
                for name, digest in numerical(folder, xyz, indices, pred, *labels).items():
                    exports[str((folder/name).relative_to(out/"review"))] = digest
    return views, exports, proxy


def evaluator_views(predicted, actors, views, proxy, ref, oracle_data, *, arms=ARMS):
    evaluated = {}
    reference = next((r["A"]["numbering"]["anchor"].get("s") for r in oracle_data.values() if "A" in r), None)
    for arm in arms:
        pred = actors[arm]
        base = score_prediction(pred["membership"], pred["semantic"], ref["truth"], ref["references"])
        oracle_arrays = {}
        for name, details in oracle_data.get(arm, {}).items():
            numbering = details.get("numbering")
            if numbering is None:
                continue
            use_reference_membership = details.get("reference_membership", name in {"C", "AC", "AC_start"})
            cloud = {**pred, "membership": np.where(ref["truth"] >= 0, ref["truth"], -1)} if use_reference_membership else pred
            oracle_arrays[name] = encode(maps(cloud, numbering)[0], "u1")
        reference_edge = reference
        for rule, value in predicted[arm]["rules"].items():
            key = f"{arm}/{rule}"
            if key not in views:
                continue
            absolute = maps(pred, value)[0]
            ev, _ = evaluation_layers(views[key], base, ref["truth"], proxy[arm])
            ev["offline"]["level_error"] = encode(np.where(ref["lumbar"], np.where(absolute == 0, 3,
                np.where(absolute == ref["owner"], 1, 2)), 0), "u1")
            ev["offline"]["oracle_levels"] = oracle_arrays
            edge = value["anchor"].get("s")
            ev["offline"]["reference_edge"] = reference_edge
            ev["offline"]["anchor_error_mm"] = edge-reference_edge if edge is not None and reference_edge is not None else None
            evaluated[key] = ev
    return evaluated


def render_case(out, role, item, selected, actor_hash, oracle_data, page, *,
                actor_builder=actor_views, offline_context=None, version="V13.1", comparison_builder=None,
                actor_comparison_builder=None, arms=ARMS, baseline_arm="A0/B0"):
    sid, row, scene, actors, args = item
    path = out/"actor"/f"{sid}.json"
    check(path, actor_hash)
    predicted = sealed(path)
    xyz, indices = scene["xyz"], scene["vertex_index"]
    xyz_encoded, indices_encoded = xyz.astype("<f4", copy=False), indices.astype("<i4", copy=False)
    np.testing.assert_array_equal(xyz_encoded, xyz)
    np.testing.assert_array_equal(indices_encoded, indices)
    origin = xyz.mean(0, dtype=np.float64)
    fused, visits = load_geometry(row)
    np.testing.assert_array_equal(fused["xyz_mm"], xyz)
    all_visits = membership(visits)
    matrix = cameras(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    shared = {"session_label": sid, "cameras": {k: v.tolist() for k, v in matrix.items()}, "landmarks": [],
              "pointSources": np.column_stack([fused[k] for k in ("frame", "lane", "pixel_row", "pixel_col")]).tolist(),
              "vertexIndex": encode(indices_encoded, "<i4"),
              "layers": {"A_fused": {"xyz": encode(xyz_encoded, "<f4"), "origin": origin.tolist(),
                         "count": len(xyz), "alpha": 1., "color": [.71, .75, .79], "size": 3,
                         "name": "Measured fused surface", "lane": encode(fused["lane"], "u1"),
                         "observations": encode(fused["observations"], "<u2")}},
              "v5": {"predictions": {}, "cloud_sha256": row["cloud_sha256"]}}
    picked = choose_view({f"{arm}/{rule}" for arm in arms for rule in predicted[arm]["rules"]}, selected)
    layout = {"clustering": True, "levelLabeling": True, "method": picked, "baseline_arm": baseline_arm,
              "frames": all_visits["frame"], "lanes": all_visits["lane"]}
    views, exports, proxy = actor_builder(out, sid, predicted, xyz, indices, actors, visits, origin, picked)
    for mode in ("actor", "evaluator"):
        (out/"review"/mode/sid).mkdir(parents=True, exist_ok=True)
    avatar = save_viewer(out/"review/actor"/sid, page, {sid: json_value({**shared, "v7": {**layout, "views": views}})}, True)
    ref = reference_data(args)
    evaluated = evaluator_views(predicted, actors, views, proxy, ref, oracle_data, arms=arms)
    offline = {"identity": encode(np.maximum(ref["truth"]+1, 0), "<u2"),
               "owner": encode(np.where(ref["sacrum"], 6, ref["owner"]), "u1")}
    if offline_context is not None:
        offline.update(offline_context)
    example = save_viewer(out/"review/evaluator"/sid, page,
                          {sid: json_value({**shared, "v7": {**layout, "views": evaluated, "offline": offline}})})
    print(f"Verified {version} measured review", role, sid, len(xyz), flush=True)
    comparison = comparison_builder(shared, evaluated, offline) if comparison_builder else {}
    actor_comparison = actor_comparison_builder(shared, views) if actor_comparison_builder else {}
    return {**comparison, **actor_comparison, "role": role, "vertices": len(xyz), "methods": list(views), "selected": picked,
            "exact_index_exports_verified": True,
            "xyz_sha256": sha256(xyz_encoded.tobytes()).hexdigest(),
            "vertex_index_sha256": sha256(indices_encoded.tobytes()).hexdigest(),
            "maps_sha256": exports,
            "view_sha256": {str(p.relative_to(out/"review")): file_sha256(p) for p in (avatar, example)}}


def accuracy_coverage(out, selected):
    import matplotlib.pyplot as plt

    evaluation = sealed(out/"retrospective.json")
    curves = {sid: evaluation["curves"][sid] for sid in evaluation["cases"]["retrospective"]}
    margins = sorted({m for case in curves.values() for m in case}, key=float)
    calibration_margin = float(selected["margin"])
    domains = (("owner", "All qualified lumbar-owner points"),
               ("target_semantic", "Qualified TP, SAP and SP points"),
               ("complete_identity", "Complete qualified instance points"))
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained", sharey=True)
    for (domain, title), axis in zip(domains, axes, strict=True):
        values = []
        for margin in margins:
            points = [case[margin]["domains"][domain] for case in curves.values()]
            qualified, assigned, correct = (sum(p[k] for p in points) for k in ("qualified", "assigned", "correct"))
            if qualified and assigned:
                values.append((float(margin), 100*assigned/qualified, 100*correct/assigned, 100*correct/qualified))
        if values:
            keys, coverage, assigned, overall = np.asarray(values).T
            axis.plot(coverage, assigned, "o-", color="#186e8c", label="Assigned-only accuracy")
            axis.plot(coverage, overall, "s-", color="#b25732", label="Correct over all qualified points")
            selected_row = np.isclose(keys, calibration_margin)
            for y, color in ((assigned, "#186e8c"), (overall, "#b25732")):
                axis.scatter(coverage[selected_row], y[selected_row], s=85, facecolors="none",
                             edgecolors=color, linewidths=1.7, zorder=3)
        axis.axhline(90, linestyle=":", color="#186e8c", alpha=.6)
        axis.axhline(80, linestyle=":", color="#b25732", alpha=.6)
        axis.set(xlim=(-2, 102), ylim=(-2, 102), title=title, xlabel="Absolute assignment coverage (%)")
        axis.grid(alpha=.2)
    axes[0].set_ylabel("Correct level (%)")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="lower right", fontsize=8)
    figure.suptitle(f"Retrospective accuracy and coverage · {selected['arm']}/{selected['method']}/{selected['family']}")
    path = out/"review/accuracy_coverage.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return file_sha256(path)


def render(root, out):
    freeze = sealed(out/"actor_freeze.json")
    check(out/"selection.json", freeze["selection_sha256"])
    selected = sealed(out/"selection.json")
    oracles = sealed(out/"evaluator_oracles.json")
    page = template()
    rows = {}
    for role, total in ROLE_CASES.items():
        cases = list(scenes(root, role))
        if len(cases) != total:
            raise ValueError(f"Missing required {role} review sessions")
        for item in cases:
            sid = item[0]
            rows[sid] = render_case(out, role, item, selected, freeze["actors"][sid], oracles[sid], page)
    review = out/"review"
    receipt(review/"review_manifest.json",
            {"sessions": rows, "selection": selected, "actor_freeze_sha256": file_sha256(out/"actor_freeze.json"),
             "accuracy_coverage_sha256": accuracy_coverage(out, selected),
             "actor_index_sha256": index(review/"actor", rows, False, prefix=PREFIX, version="V13.1"),
             "evaluator_index_sha256": index(review/"evaluator", rows, True, prefix=PREFIX, version="V13.1")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.root, args.out)
