"""Export the seven frozen graph arms on the exact measured surfaces."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v8_review import export_map
from .stage1_landmark_v9_review import build_view, evaluation_layers, load_geometry, save_viewer, verify_map, viewer_template
from .stage1_landmark_v101_review import index
from .stage1_landmark_v11_review import comparison
from .stage1_landmark_v112_run import REFINED, frozen_path, inputs, load_final, qualified, verify_selection
from .stage1_multilane_review import cameras, encode

PREFIX = "anatomical_part_instances"


def comparison_page(folder, evaluator):
    suffix = "" if evaluator else "_actor"
    path = folder / f"comparison{suffix}.html"
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Compare measured anatomical instances</title>
<style>body{{margin:0;background:#101820;color:#eaf2f9;font:15px system-ui}}
header{{padding:10px}} main{{display:grid;grid-template-columns:1fr 1fr;height:calc(100vh - 52px)}}
iframe{{width:100%;height:100%;border:0;border-right:1px solid #495663}}</style>
<header><label for="method">Compare refinement with its initialization</label>
<select id="method"><option>B1</option><option>B2</option><option>J1</option><option>J2</option></select></header>
<main><iframe id="baseline" title="Unrefined arm"></iframe><iframe id="candidate" title="Refined arm"></iframe></main>
<script>const method=document.querySelector('#method');
const arm=new URLSearchParams(location.search).get('arm');
method.value=['B1','B2','J1','J2'].includes(arm)?arm:'J2';
function update(){{
document.querySelector('#candidate').src='{PREFIX}{suffix}.html?arm='+method.value;
document.querySelector('#baseline').src='{PREFIX}{suffix}.html?arm='+method.value[0]+'0';
}}
method.onchange=update;update();</script></html>""")
    return path


def action_views(node, actions, baseline, prediction):
    changed = prediction["semantic"] != baseline["semantic"]
    masks = {"atlasSemanticChanged": changed}
    for mode, kinds in (("atlasInstanceChanged", ("reassign", "discover", "merge", "split")),
                        ("atlasGraphMerged", ("merge",)), ("atlasGraphSplit", ("split",))):
        ids = {n for op in actions if op["kind"] in kinds for n in op["nodes"]}
        if mode in ("atlasGraphMerged", "atlasGraphSplit"):
            ids.update(n for op in actions if op["kind"] in kinds for g in op["before"] for n in g)
        masks[mode] = np.isin(node, sorted(ids)) & ~changed
    return {k: encode(v.astype(np.uint8), "u1") for k, v in masks.items()}


def template():
    root = Path(__file__).parent
    result = viewer_template().replace("V9 measured anatomical part instances", "V11.2 measured anatomical instances")
    result = result.replace("k+' · calibration selected'", "k+' · reference'")
    result = result.replace("Overlapping C0 components", "Overlapping initial instances")
    result = result.replace("Mean frozen class probability", "Mean class probability")
    js = (root / "stage1_landmark_v111_viewer.js").read_text().replace(
        "Compare side by side with B0", "Compare before and after refinement").replace(
        "atlas.atlasMethod.value === 'B0' ? 'J1-D16' : atlas.atlasMethod.value", "atlas.atlasMethod.value").replace(
        "Frozen B0 clusters", "Initial clusters for selected representation")
    js += "\n" + (root / "stage1_landmark_v112_viewer.js").read_text()
    return result.replace("window.addEventListener('resize',draw);rebuild();",
                          js + "\nwindow.addEventListener('resize',draw);rebuild();")


def render(data, previous, out):
    choice = verify_selection(out, previous, "calibration")
    target = out / "review"
    target.mkdir(exist_ok=True)
    orientation = cameras(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    pages = template()
    manifest = {}
    for role in ("calibration", "historical", "fresh"):
        lock = None if role == "calibration" else sealed(frozen_path(out, role))
        scores = sealed(out / f"{role}.json")
        if lock is not None:
            check(frozen_path(out, role), scores["prediction_sha256"])
        representative = max(scores["sessions"], key=lambda sid: (
            scores["sessions"][sid]["semantic_edits"]["J2"]["points_changed"],
            len(scores["sessions"][sid]["operation_quality"]["J2"])))
        for item in inputs(data, previous, role):
            sid, row, scene, original, *_ = item
            ref, other = qualified(item, role, lock)
            folder = target / sid
            folder.mkdir(exist_ok=True)
            predictions, actions, graphs = load_final(out, role, sid, original, lock)
            evaluation = scores["sessions"][sid]
            xyz = scene["xyz"]
            fused, visits = load_geometry(row)
            np.testing.assert_array_equal(xyz, fused["xyz_mm"])
            origin = xyz.mean(axis=0, dtype=np.float64)
            shifted = np.rint((xyz - origin) * 10)
            if np.abs(shifted).max() > 32767:
                raise ValueError("Invalid measured display extent")
            arrays, views, eval_views, exports = {}, {}, {}, {}
            for arm, pred in predictions.items():
                parent = REFINED.get(arm, arm)
                base = original[parent]
                groups, values, view = build_view(pred["membership"], pred["semantic"], pred["probability"],
                    np.full(len(xyz), -1, np.int8), xyz, origin, visits, base["membership"])
                if arm in REFINED:
                    graph = graphs[parent]
                    touched = actions[arm]
                    view.update(action_views(graph["vertex_node"], touched, base, pred))
                    view["operations"] = [{**op, "edges": [{**e, "xyz": (graph["node_xyz"][e["nodes"]] - origin).tolist()}
                                                          for e in op["edges"]]} for op in touched]
                arrays[arm] = values
                views[arm] = view
                eval_view, _ = evaluation_layers(view, evaluation["scores"][arm], ref["truth"], values["cluster"])
                truth = np.where(ref["semantic_target"] >= 0, ref["semantic_target"], other["expanded_target"])
                changed = base["semantic"] != pred["semantic"]
                outcome = np.where(changed, np.where(truth < 0, 3, np.where(pred["semantic"] == truth, 1, 2)), 0)
                eval_view["offline"]["semantic_correction"] = encode(outcome, "u1")
                eval_view["offline"]["semantic_error"] = encode((truth >= 0) & (truth != pred["semantic"]), "u1")
                eval_view["offline"]["edit_quality"] = evaluation["operation_quality"].get(arm, [])
                eval_views[arm] = eval_view
                fields = {**values, "source_component": base["membership"], "g0_membership": base["membership"],
                          "source_membership": pred["membership"], "initial_semantic": base["semantic"],
                          "semantic_probability": pred["probability"], "decoder_eligible": pred["decoder_eligible"]}
                stamp = (lock["cases"][sid][arm] if lock is not None and arm in REFINED else None)
                export_map(folder / arm, sid, xyz, fields, groups, arm, row["cloud_sha256"], stamp)
                export = folder / arm / "maps" / sid
                verify_map(export, xyz, scene["vertex_index"], values["cluster"])
                exports.update({str(p.relative_to(folder)): file_sha256(p) for p in export.glob("cluster_map.*")})
            visit = membership(visits)
            atlas = {"clustering": True, "method": choice["selected"] or "A0", "baseline_arm": "A0",
                     "semanticGraph": True, "frames": visit["frame"], "lanes": visit["lane"], "views": views}
            public = {"session_label": sid, "cameras": {k:v.tolist() for k,v in orientation.items()}, "landmarks": [],
                "pointSources": np.column_stack([fused[k] for k in ("frame","lane","pixel_row","pixel_col")]).tolist(),
                "layers": {"A_fused": {"xyz": encode(shifted, "<i2"), "count": len(xyz), "alpha": 1.,
                    "color": [.71,.75,.79], "size": 3, "name": "Measured fused surface",
                    "lane": encode(fused["lane"], "u1"), "observations": encode(fused["observations"], "<u2")}},
                "v5": {"predictions": {}, "cloud_sha256": row["cloud_sha256"]}, "v7": atlas}
            evaluator = {**public, "v7": {**atlas, "views": eval_views, "offline": {
                "identity": encode(np.maximum(ref["truth"] + 1, 0), "<u2"),
                "identities": [r["identity"] for r in ref["references"]]}}}
            files = [save_viewer(folder, pages, {sid: public}, True), save_viewer(folder, pages, {sid: evaluator}),
                     comparison_page(folder, False), comparison_page(folder, True)]
            manifest[sid] = {"role": role, "vertices": len(xyz), "exact_index_exports_verified": True,
                             "viewer_sha256": {p.name: file_sha256(p) for p in files}, "numerical_sha256": exports}
            if sid == representative:
                comparison(target, sid, xyz-origin, orientation["posterior"], ref["truth"], ref["references"],
                           arrays, evaluation["scores"], arms=("A0","B0","B1","B2","J0","J1","J2"))
            print("Verified measured maps and indexed viewers", role, sid, len(xyz), flush=True)
    receipt(target / "review_manifest.json", {"sessions": manifest,
        "actor_index_sha256": index(target, manifest, False, prefix=PREFIX, version="V11.2"),
        "evaluator_index_sha256": index(target, manifest, True, prefix=PREFIX, version="V11.2")})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    render(args.data, args.previous, args.out)
