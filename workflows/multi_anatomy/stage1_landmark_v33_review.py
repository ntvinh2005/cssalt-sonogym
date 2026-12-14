"""Publish V33 observations and nested decision records in Pipeline Replay."""

import argparse
from pathlib import Path
from shutil import copy2, copytree

import numpy as np
from PIL import Image

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24_review import feature_plot
from .stage1_landmark_v25_1_review import geometry
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed, diagnostics, fields
from .stage1_landmark_v29_review import overlay
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v33_capture import jsonl
from .stage1_landmark_v33_evaluate import get_anchor
from .stage1_landmark_v33_information import angle
from .stage1_landmark_v33_nested import PROTOCOL, V17
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js


RELEASE = "MODEL_B_V33_INFORMATION_FOUNDATION_REVIEW.zip"
ROUTE = "V33-Nested"


def image_png(image, path):
    value = np.asarray(image, dtype=float)
    # Keep the same linear frame-scale convention on both paired observations.
    if value.max() <= 1.001:
        value *= 255
    Image.fromarray(np.uint8(np.clip(np.rint(value), 0, 255))).save(path)


def observations(out, viewer):
    manifest = sealed(out/"acquisition/capture_plan.json")
    output = {}
    for rec in manifest["entries"]:
        if rec["arm"] != "direct":
            continue
        sid = rec["case"]
        run = out/"acquisition/full"/sid
        p = run/"direct/public"
        frames = jsonl(p/"direct_poses.jsonl")
        images = npz(p/"direct_ultrasound.npz")["ultrasound"]
        g = {(f["pair"], f["arm"]): f for f in frames if f["valid"]}
        dest = viewer/"v33-frames"/sid
        dest.mkdir(parents=True, exist_ok=True)
        rotation = jsonl(run/"rotation/raster_commands.jsonl")
        pose = {r["frame_sequence"]: r for r in jsonl(run/"rotation/public/frames.jsonl")}
        executed = npz(run/"rotation/public/ultrasound.npz")["ultrasound"]
        passing = [r for r in rotation if r["relative_yaw_deg"] == 90 and r["valid"]]
        robot = None
        if passing:
            r = passing[0]
            q = pose[r["frame_sequence"]]
            zero = next((v for v in rotation if v["lane"] == r["lane"] and v["relative_yaw_deg"] == 0 and v["valid"]), None)
            offset = angle(q["actor_base_to_ee_rotation_columns"],
                           pose[zero["frame_sequence"]]["actor_base_to_ee_rotation_columns"]) if zero else None
            robot = {"path": f"v33-frames/{sid}/robot.png", "angle": offset,
                     "contact": q["calibrated_contact_robot_base_mm"]}
            image_png(executed[r["frame_sequence"]], viewer/robot["path"])
        pairs = []
        for i in sorted({i for i, _ in g}):
            if (i, "same-plane") not in g or (i, "complementary") not in g:
                continue
            a, b = g[i, "same-plane"], g[i, "complementary"]
            row = {"id": a["original_waypoint"], "view": a["view"],
                   "robot": robot if a["view"] == "transverse" else None}
            for key, v, gain in (("original", a, 0.), ("alternate", b, angle(a["image_rotation"], b["image_rotation"]))):
                name = f"{i}-{key}.png"
                image_png(images[v["frame"]], dest/name)
                row[key] = {"path": f"v33-frames/{sid}/{name}", "angle": gain, "contact": v["contact_mm"],
                            "index": v["frame"]}
            pairs.append(row)
        output[sid] = {"pairs": pairs, "role": rec["role"]}
    js(viewer/"v33-observations-data.js", "SONO_V33_OBSERVATIONS", output)
    copy2(UI/"v33-observations.js", viewer/"v33-observations.js")
    return output


def reproduce_shell(base, pred, raw):
    order = np.argsort(raw["frame"], kind="stable")
    sequence = raw["frame"][order]
    frames = [{**r, "start": int(np.searchsorted(sequence, r["sequence"], side="left")),
               "end": int(np.searchsorted(sequence, r["sequence"], side="right"))} for r in base["frames"]]
    if sum(r["end"]-r["start"] for r in frames) != len(order):
        raise ValueError("Nested measured echoes are not covered by original B-mode frame IDs")
    return {**base, "variant": ROUTE, "frames": frames, "pointCount": len(pred["xyz_mm"]),
            "rawCount": len(order), "xyz": packed(pred["xyz_mm"], "<f4"),
            "vertex": packed(pred["vertex_index"], "<u4"), "rawXYZ": packed(raw["xyz_mm"][order], "<f4"),
            "rawVoxel": packed(pred["raw_to_fused"][order], "<u4"), "rawRow": packed(raw["pixel_row"][order], "<u2"),
            "rawCol": packed(raw["pixel_col"][order], "<u2"), "rawScore": packed(raw["score"][order], "<f4")}


def decision_layer(root, out, folder, sid):
    source = out/"nested/outer/actors"/sid
    card = sealed(source/"actor.json")
    check(source/"maps.npz", card["maps"])
    pred = npz(source/"maps.npz")
    raw, fused, membership = measured(out/"nested/outer/reconstruction/A2"/sid)
    np.testing.assert_array_equal(pred["raw_to_fused"], membership)
    np.testing.assert_array_equal(pred["xyz_mm"], fused["xyz_mm"])
    base = reproduce_shell(read_js(folder/"case.js", "SONO_CASE"), pred, raw)
    xyz, clusters, edges = geometry(base, pred, card)
    truth, _ = reference(root/V17, sid)
    ix = fixed_index(xyz, truth)
    settings = {"P2": card["P2"], "S2": card["S2"]}
    decision_file = out/"nested/decisions"/f"{sid}.json"
    if decision_file.exists():
        settings.update(sealed(decision_file)["decisions"])
    names = {f"V33-{key}": i for key, i in settings.items()}
    options, panels, grades = {}, {}, {}
    fixed = {"fixed_index": ix, "fixed_part": truth["part"], "vertex_index": pred["vertex_index"]}
    rep = "J-Long"
    for name, i in names.items():
        level = pred["level"][i]
        a = card["candidates"][i]
        anchor = get_anchor(a, card)
        options[name] = {"values": packed(level, "u1"), "side": packed(pred["side"], "i1"), "representation": rep,
                         "anchor": (np.asarray(anchor["anchor_xyz"])*[-1,1,1]).tolist()
                         if anchor and anchor["valid"] and anchor.get("anchor_xyz") else None,
                         "measuredAssigned": int((level>0).sum()), "measuredTotal": len(level)}
        panels[name] = {"embedding": rep, "clusters": clusters, "candidateId": i, "rank": a.get("rank"),
                        "score": a.get("score"), "candidateCount": len(card["candidates"]),
                        "selectedSource": anchor.get("source") if anchor else None}
        f = fields(pred["semantic"], level, pred["side"])
        d, _, _ = diagnostics(ix, f, pred["membership"], truth)
        comp = compare_fixed(ix, f, truth)[3]
        grades[name] = {"joint": d["lumbar"], "denominator": d["lumbar_den"], "part": d["part"], "side": d["side"],
                        "level": d["level"], "jointOracle": d["partition_oracle"],
                        "error": packed(overlay({**fixed, f"{name}_matched_components": comp}, name), "u1")}
    probability = pred["probability"]
    payload = {**base, "defaultMethod": "V33-validation_locked" if "V33-validation_locked" in names else "V33-P2",
               "methods": options, "representations": {rep: {"membership": packed(pred["membership"], "<i4"),
                                                            "semantic": packed(pred["semantic"], "u1")}},
               "graph": packed(edges, "<f4"), "graphDetails": {"edges": card["edges"],
                                                              "probability": card["probabilities"]["learned"]},
               "representationAudit": {"case": sid, "arms": panels, "numbering": True,
                   "recovered": packed(np.zeros(len(xyz), dtype=np.uint8), "u1"),
                   "features": {rep: packed(feature_plot(pred["embedding"]), "<f4")},
                   "confidence": {rep: packed(probability.max(1), "<f4")}},
               "jointIdentity": {"frame": card["frame"], "frameVariant": "B2", "probability": packed(probability, "<f4"),
                   "alternatives": packed(np.argsort(-probability, axis=1, kind="stable")[:,:2], "u1"),
                   "superpoint": packed(pred["membership"], "<i4"), "distance": packed(pred["lateral_mm"], "<f4"),
                   "uncertainty": packed(pred["side_uncertainty_mm"], "<f4"), "margins": [],
                   "landmark": "Measured Sacrum. Model C unavailable in the nested route."}}
    owner = np.zeros(len(xyz), np.uint8)
    seen = (ix >= 0) & (truth["part"] < 3)
    owner[ix[seen]] = truth["owner"][seen]
    js(folder/f"{ROUTE}.js", "SONO_CASE", json_value(payload))
    js(folder/f"{ROUTE}-evaluation.js", "SONO_EVALUATION",
       json_value({"id": sid, "variant": ROUTE, "owner": packed(owner, "u1"), "jointIdentity": grades}))
    return {"actor": file_sha256(folder/f"{ROUTE}.js"), "references": file_sha256(folder/f"{ROUTE}-evaluation.js"),
            "methods": list(names)}


def viewer(root, out):
    previous = out.parent/"sonogym-v32"/"review/viewer"
    dst = out/"review/viewer"
    dst.mkdir(parents=True, exist_ok=True)
    for directory in ("cases", "isaac-sim"):
        if not (dst/directory).exists():
            copytree(previous/directory, dst/directory, copy_function=link_or_copy)
    for file in previous.iterdir():
        if file.is_file():
            copy2(file, dst/file.name)
    acq = observations(out, dst)
    page = (previous/"index.html").read_text()
    dialog = """
    <style>
      #v33-observations {padding:1rem;border:1px solid #2c3d4d;border-radius:12px}
      #v33-observations .v33-views {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin-top:14px}
      #v33-observations figure {margin:0}
      #v33-observations figure img {max-width:100%;height:auto}
      @media (max-width:620px) {#v33-observations .v33-views {grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}}
    </style>
    <dialog id="v33-observations" style="width:min(960px,94vw);max-height:86vh">
      <form method="dialog"><button>Close</button></form>
      <h2>Complementary ultrasound</h2>
      <label>Anatomy <select id="v33-case"></select></label>
      <label>Measured pose pair <select id="v33-sample"></select></label>
      <div class="v33-views">
        <figure><img width="150" height="200" alt="Virtual same-plane ultrasound"><figcaption><b>Virtual same-plane</b><br><span class="v33-pose"></span></figcaption></figure>
        <figure><img width="150" height="200" alt="Virtual complementary ultrasound"><figcaption><b>Virtual complementary</b><br><span class="v33-pose"></span></figcaption></figure>
        <figure><img width="150" height="200" alt="Executed robot rotation ultrasound"><figcaption><b>Separate robot rotation</b><br><span class="v33-pose"></span></figcaption></figure>
      </div>
    </dialog>
    <script defer src="v33-observations-data.js"></script>
    <script defer src="v33-observations.js"></script>
    """
    control = '<button type="button" id="v33-open">Complementary ultrasound</button>'
    hook = '<select id="method"></select>'
    if hook not in page:
        raise ValueError("Pipeline Replay method controls changed")
    (dst/"index.html").write_text(page.replace(hook, hook + control, 1).replace("</body>", dialog + "</body>"))
    cfg = read_js(previous/"configurations.js", "SONO_CONFIGS")
    cfg["labels"][ROUTE] = "V33 · Nested fold 2"
    method_names = ("P2", "S2", "pairwise", "gain_damage", "pairwise_safeguarded",
                    "gain_damage_safeguarded", "validation_locked")
    cfg["methods"].update({f"V33-{n}": [n.replace("_", " "), "V33"] for n in method_names})
    nested = sealed(out/"nested"/"plan.json")
    records = {}
    for sid in nested["roles"]["held"]:
        if (out/"nested/outer/actors"/sid/"actor.json").is_file():
            records[sid] = decision_layer(root, out, dst/"cases"/sid, sid)
            cfg["cases"][sid].append(ROUTE)
            cfg["routes"][sid][ROUTE] = ROUTE
    js(dst/"configurations.js", "SONO_CONFIGS", cfg)
    note = ("# V33 offline review\n\nOpen **viewer/index.html**. Click **Complementary ultrasound** to inspect "
            "matched virtual frames and the separate guarded robot rotation. Where available, choose "
            "**V33 · Nested fold 2** to inspect its measured candidates. **Reference** reveals the evaluator layer. "
            "**V32 · Exact E0 + S1 fallback** retains the original 44-case comparator.\n")
    (dst/"START_HERE.md").write_text(note)
    (out/"review"/"START_HERE.md").write_text(note)
    receipt(out/"review"/"manifest.json", {"acquisition": {k: len(r["pairs"]) for k,r in acq.items()},
                                          "nested": records, "configuration": file_sha256(dst/"configurations.js")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("action", choices=("viewer", "package"))
    args = parser.parse_args()
    if args.action == "viewer":
        viewer(args.root, args.out)
    else:
        package(args.out, RELEASE, PROTOCOL, "PHASE1_MODEL_B_V33*",
                extra=("release_receipts", "dataset", "acquisition/actor_observations", "acquisition/evaluator_observations",
                       "acquisition/probes", "acquisition/learned_readout/actor_observations",
                       "acquisition/learned_readout/evaluator_observations", "acquisition/learned_readout/probes", "nested/decisions", "nested/selector_features",
                       "nested/selector_targets", "nested/outer/actors", "nested/nested-0/actors",
                       "nested/nested-1/actors", "nested/nested-2/actors"))
