"""Render indexed actor and evaluator pages for the final measured memberships."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_review import membership
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v8_review import export_map
from .stage1_landmark_v9_review import build_view, evaluation_layers, load_geometry, save_viewer, verify_map, viewer_template
from .stage1_landmark_v101_review import index
from .stage1_landmark_v11_data import actor, sources
from .stage1_landmark_v11_review import comparison
from .stage1_landmark_v111_run import read_prediction, score_targets
from .stage1_landmark_v111_train import ARMS
from .stage1_multilane_review import cameras, encode

PREFIX = "anatomical_part_instances"


def panel(folder, evaluator):
    name = PREFIX + (".html" if evaluator else "_actor.html")
    path = folder / ("comparison.html" if evaluator else "comparison_actor.html")
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Compare measured anatomical instances</title>
<style>body{{margin:0;background:#101820;color:#eaf2f9;font:15px system-ui}}
header{{padding:10px}} main{{display:grid;grid-template-columns:1fr 1fr;height:calc(100vh - 52px)}}
iframe{{width:100%;height:100%;border:0;border-right:1px solid #495663}}</style>
<header><label for="method">Compare B0 with</label>
<select id="method"><option>B2-D16</option><option>J1-D16</option></select></header>
<main><iframe title="Frozen B0" src="{name}?arm=B0"></iframe><iframe id="candidate" title="Comparison arm"></iframe></main>
<script>const method=document.querySelector('#method');
const arm=new URLSearchParams(location.search).get('arm');
method.value=['B2-D16','J1-D16'].includes(arm)?arm:'J1-D16';
function update(){{document.querySelector('#candidate').src='{name}?arm='+encodeURIComponent(method.value);}}
method.onchange=update;update();</script></html>""")
    return path


def curves(out, folder):
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for arm, color in (("B2", "#176e83"), ("J1", "#a04a39")):
        for seed in (61, 113, 257):
            folder_ = out / "checkpoints" if seed == 61 else out / "checkpoints" / f"seed-{seed}"
            history = sealed(folder_ / arm / "training.json")["history"]
            for i, (ax, label) in enumerate(zip(axes, ("semantic", "instance")), 1):
                y = np.asarray(history.get("joint", history.get(label)))[:, i]
                ax.plot(np.arange(1, len(y) + 1), y, color=color, alpha=1 if seed == 61 else .28,
                        label=arm + "-D16" if seed == 61 else None)
                ax.set(xlabel="Epoch", ylabel="Mean loss per scene", title=label.capitalize())
    for ax in axes:
        ax.legend()
    figure.savefig(folder / "training_curves.png", dpi=160)
    plt.close(figure)


def review(data, out):
    split = sealed(out / "split.json")
    decision = sealed(out / "confirmation.json")
    selected = decision["reference"]
    matrix = cameras(np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    template = viewer_template().replace("V9 measured anatomical part instances", "V11.1 measured anatomical instances")
    template = template.replace("k+' · calibration selected'", "k+' · reference'")
    template = template.replace("Overlapping C0 components", "Overlapping B0 instances")
    template = template.replace("Mean frozen class probability", "Mean class probability")
    script = Path(__file__).with_name("stage1_landmark_v111_viewer.js").read_text()
    template = template.replace("window.addEventListener('resize',draw);rebuild();",
                                script + "\nwindow.addEventListener('resize',draw);rebuild();")
    target = out / "review"
    target.mkdir(exist_ok=True)
    curves(out, target)
    rows = {}
    for role in ("calibration", "historical", "fresh"):
        fresh = role == "fresh"
        root = out if fresh else data
        bundle = sources(data)
        manifest = out / ("benchmark/freeze.json" if fresh else f"{role}_predictions.json")
        freeze = sealed(manifest)
        available = not fresh or decision["references_opened"]
        path = out / f"{role}_evaluation.json"
        evaluation = sealed(path) if available else None
        if evaluation is not None:
            check(manifest, evaluation["prediction_sha256"])
        sides = {}
        for sid in freeze["case_receipts"]:
            folder = target / sid
            folder.mkdir(exist_ok=True)
            record, scene = actor(root, bundle, sid)
            xyz = scene["xyz"]
            fused, visits = load_geometry(record)
            np.testing.assert_array_equal(xyz, fused["xyz_mm"])
            origin = xyz.mean(axis=0, dtype=np.float64)
            shifted = np.rint((xyz - origin) * 10)
            if np.abs(shifted).max() > 32767:
                raise ValueError("Measured display coordinates overflow the existing encoding")
            frame_lane = membership(visits)
            refs, scores = None, None
            if available:
                refs = score_targets(root, bundle, scene, split, role, freeze if fresh else None)
                scores = evaluation["sessions"][sid]["scores"]
            outputs = {arm: read_prediction(out, freeze, arm, sid) for arm in ARMS}
            base = outputs["B0"]["membership"]
            views, eval_views, maps = {}, {}, {}
            for arm, row in outputs.items():
                np.testing.assert_array_equal(row["xyz_mm"], xyz)
                np.testing.assert_array_equal(row["vertex_index"], scene["vertex_index"])
                groups, arrays, view = build_view(row["membership"], row["semantic"], row["probability"],
                    np.full(len(xyz), -1, np.int8), xyz, origin, visits, base)
                views[arm] = view
                export_map(folder / arm, sid, xyz, {**arrays, "source_component": base,
                    "source_membership": row["membership"], "semantic_probability": row["probability"]},
                    groups, arm, record["cloud_sha256"], freeze["predictions"][arm][sid])
                export = folder / arm / "maps" / sid
                verify_map(export, xyz, scene["vertex_index"], arrays["cluster"])
                maps[arm] = arrays
                if refs is not None:
                    eval_view, _ = evaluation_layers(view, scores[arm], refs["truth"], arrays["cluster"])
                    label = refs["semantic_target"]
                    eval_view["offline"]["semantic_error"] = encode((label >= 0) & (label != row["semantic"]), "u1")
                    eval_views[arm] = eval_view
            atlas = {"clustering": True, "method": selected, "baseline_arm": "B0", "frames": frame_lane["frame"],
                     "lanes": frame_lane["lane"], "reference_embargo": not available, "views": views}
            public = {"session_label": sid, "cameras": {k: v.tolist() for k, v in matrix.items()}, "landmarks": [],
                      "pointSources": np.column_stack([fused[k] for k in ("frame", "lane", "pixel_row", "pixel_col")]).tolist(),
                      "layers": {"A_fused": {"xyz": encode(shifted, "<i2"), "count": len(xyz), "alpha": 1.,
                                 "color": [.71, .75, .79], "size": 3, "name": "Measured fused surface",
                                 "lane": encode(fused["lane"], "u1"), "observations": encode(fused["observations"], "<u2")}},
                      "v5": {"predictions": {}, "cloud_sha256": record["cloud_sha256"]}, "v7": atlas}
            evaluator = public if refs is None else {**public, "v7": {**atlas, "views": eval_views,
                "offline": {"identity": encode(np.maximum(refs["truth"] + 1, 0), "<u2"),
                            "identities": [r["identity"] for r in refs["references"]]}}}
            p = save_viewer(folder, template, {sid: public}, True)
            if refs is not None:
                q = save_viewer(folder, template, {sid: evaluator})
            else:
                q = folder / (PREFIX + ".html")
                q.write_bytes(p.read_bytes())
            files = [p, q, panel(folder, False), panel(folder, True)]
            sides[sid] = (xyz - origin, refs, maps, scores)
            rows[sid] = {"role": role, "vertices": len(xyz), "reference_available": available,
                         "cloud_sha256": record["cloud_sha256"], "exact_index_exports_verified": True,
                         "viewer_sha256": {p.name: file_sha256(p) for p in files},
                         "numerical_sha256": {str(p.relative_to(folder)): file_sha256(p) for p in folder.rglob("cluster_map.*")}}
            print("verified viewer and exports", role, sid, len(xyz), flush=True)
        names = list(sides)
        if not names:
            continue
        illustrative = decision["selected_on_calibration"]
        if illustrative == "B0":
            illustrative = "J1-D16"
        def gain(case):
            scores = sides[case][3]
            return 0 if scores is None else sum(scores[illustrative]["groups"][p]["matched_50"] -
                scores["B0"]["groups"][p]["matched_50"] for p in ("TP", "SAP", "SP"))
        for sid in {min(names, key=gain), max(names, key=gain)}:
            xyz, refs, arrays, score = sides[sid]
            comparison(target, sid, xyz, matrix["posterior"], None if refs is None else refs["truth"],
                       () if refs is None else refs["references"], arrays, score, arms=ARMS)
    receipt(target / "review_manifest.json", {"selected": selected, "sessions": rows,
         "index_actor_sha256": index(target, rows, False, prefix=PREFIX, version="V11.1"),
         "index_evaluator_sha256": index(target, rows, True, prefix=PREFIX, version="V11.1")})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    review(a.data, a.out)
