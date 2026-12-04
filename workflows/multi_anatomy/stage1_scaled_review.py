"""Build matched per-session tables and an offline viewer of R2 through R5."""

import argparse
from collections import defaultdict
import csv
import html
import json
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json, read_jsonl, validate_seal, write_json
from .stage1_learned_review import gallery
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_review import cameras, encode

COLORS = {"R2": [.30,.84,.59], "R3": [.65,.49,.93], "R4": [.94,.57,.23], "R5": [.35,.76,1.]}


def viewer_layer(payload, name, color, origin, *, error_path=None, cap=55000):
    # Rendering samples are only for the browser; PLY/NPZ and metrics use all points.
    total = len(payload["xyz_mm"])
    keep = np.linspace(0, total-1, min(total, cap), dtype=int)
    xyz = np.rint((payload["xyz_mm"][keep]-origin)*10)
    if len(xyz) and abs(xyz).max() > 32767:
        raise ValueError("viewer encoding overflow")
    row = {"xyz": encode(xyz, "<i2"), "count": len(xyz), "name": name,
           "alpha": .9, "color": color, "size": 2.2}
    if total > len(keep):
        row["total"] = total
    for key, dtype in [("lane", "u1"), ("level", "u1"), ("observations", "<u2")]:
        if key in payload:
            row[key] = encode(np.minimum(payload[key][keep], 65535) if key == "observations" else payload[key][keep], dtype)
    if "score" in payload and name.startswith(("R4", "R5")):
        row["confidence"] = encode(np.rint(np.clip(payload["score"][keep], 0, 1)*255), "u1")
    if error_path is not None and error_path.is_file():
        d = np.load(error_path)
        if len(d) != total:
            raise ValueError(f"error rows do not match {name}")
        row["error"] = encode(np.rint(np.clip(d[keep]*10, 0, 65535)), "<u2")
    return row


def viewer(study, records, directory):
    scenes = {}
    for session, methods in records.items():
        base = study / "matched/clouds" / session
        orig = read_json(base / "evaluator/metrics.json")
        origin = np.asarray(orig["home_robot_base_mm"])
        layers = {}
        for arm, parent in [("R2", base / "evaluator"), ("R3", base / "actor")]:
            for fmt in ("raw", "fused"):
                key = f"{arm}_{fmt}"
                error = base / "evaluator" / f"{key}_surface_error_mm.npy"
                if arm == "R3" and methods:
                    error = methods[0][-1] / f"{key}_surface_error_mm.npy"
                layers[key] = viewer_layer(read_cloud(parent / f"{key}.npz"),
                                           f"{arm} {'Oracle echo-supported' if arm == 'R2' else 'strongest echo'}, {fmt}",
                                           COLORS[arm], origin, error_path=error)
        for key, arm, actor, evaluator in methods:
            for fmt in ("raw", "fused"):
                folder = arm + "_" + fmt
                layers[f"{key}_{fmt}"] = viewer_layer(read_cloud(actor / f"{folder}.npz"), f"{key}, {fmt}",
                                                     COLORS[arm], origin, error_path=evaluator / f"{folder}_surface_error_mm.npy")
        scans = read_jsonl(study / "matched/acquisitions" / f"{session}_raster/public/frames.jsonl")
        contacts = {"xyz_mm": np.array([m["calibrated_contact_robot_base_mm"] for m in scans[1:]]),
                    "lane": np.array([m["lane_id"] for m in scans[1:]])}
        layers["trajectory"] = viewer_layer(contacts, "Executed contacts at recorded frames",
                                             [1.,.43,.57], origin)
        layers["ct_reference_surface"] = viewer_layer(read_cloud(base / "evaluator/ct_reference_surface.npz"),
                                                      "Offline CT reference", [.64,.67,.70], origin)
        layers["ct_reference_surface"]["alpha"] = .32
        scenes[session] = {"layers": layers, "cameras": {k:v.tolist()
                           for k,v in cameras(np.asarray(orig["native_to_base_rotation"])).items()}}
    template = Path(__file__).with_name("stage1_multilane_viewer.html").read_text()
    (directory / "reconstruction.html").write_text(template.replace("__DATA__", json.dumps(scenes,separators=(",", ":"))))


def row_from_metrics(metrics, arm, model):
    col = metrics["column_metrics"][arm]
    g = metrics[f"R3_{arm}_geometry"]
    fused, raw = (g[f"{arm}_{v}"] for v in ("fused", "raw"))
    return {
        "model": model, "frames": metrics["matched_frames"], "point_predictions": col["accepted_columns"],
        "precision": col["precision"], "recall": col["recall"], "none_specificity": col["none_specificity"],
        "positive_columns": col["positive_columns"], "negative_columns": col["negative_columns"],
        "ignored_columns": col["ignored_columns"], "accepted_ignored": col["accepted_on_ignored"],
        "raw_outliers": raw["outlier_fraction"], "fused_outliers": fused["outlier_fraction"],
        "raw_points": raw["count"], "fused_points": fused["count"],
        "median_mm": fused["median_mm"], "p90_mm": fused["p90_mm"], "p95_mm": fused["p95_mm"],
        "R2": fused["coverage_echo_supported"]["fraction"], "R2_count": fused["coverage_echo_supported"]["n"],
        "whole_ct": fused["coverage_whole_ct_S1_L5_L4"]["fraction"],
        "shallow_raw_outliers": raw["shallow_outliers"]["count"],
        "high_confidence_incorrect_columns": metrics.get("high_confidence_incorrect_supervised_columns"),
        "high_confidence_raw_outliers": raw.get("high_confidence", {}).get("outliers"),
        **{f"{level}_{kind}": fused["per_level"][level][measure]["fraction"] for level in ("S1","L5","L4")
           for kind, measure in [("R2","echo_supported"), ("whole_ct","full_reference")]},
    }


def aggregate(rows, sessions, r4, cfg):
    paired = []
    fields = ("precision", "recall", "none_specificity", "raw_outliers", "fused_outliers", "R2", "whole_ct",
              "S1_R2", "L5_R2", "L4_R2", "shallow_raw_outliers")
    organized = defaultdict(list)
    for record in rows:
        organized[record["session"]].append(record)
    for session, records in organized.items():
        old = [r for r in records if r["model"].startswith("R4")]
        new = next((r for r in records if r["model"] == "R5"), None)
        if not old or new is None:
            continue
        if {r["R2_count"] for r in [*old, new]} != {new["R2_count"]} or {r["frames"] for r in [*old, new]} != {new["frames"]}:
            raise ValueError("matched methods used different denominators")
        means = {k:float(np.mean(vals)) if (vals := [r[k] for r in old if r[k] is not None]) else None for k in fields}
        paired.append({"session": session, "anatomy": cfg["session_anatomies"][session], "R4_checkpoints": len(old),
                       "frames": new["frames"], "R4": means, "R5": {k:new[k] for k in fields}})
    primary = [r for r in paired if r["session"] == r["anatomy"]]
    macro = {arm: {k:float(np.mean(vals)) if (vals := [r[arm][k] for r in primary if r[arm][k] is not None]) else None
                   for k in fields} for arm in ("R4","R5")}
    worst = {k:min(primary,key=lambda r:r["R5"][k] if r["R5"][k] is not None else float("inf"))["anatomy"] if primary else None
             for k in ("precision","recall","R2","whole_ct")}
    valid_outliers = [r for r in primary if r["R5"]["fused_outliers"] is not None]
    worst["fused_outliers"] = max(valid_outliers,key=lambda r:r["R5"]["fused_outliers"])["anatomy"] if valid_outliers else None
    return {"paired": paired, "primary_macro": macro, "primary_macro_anatomies": len(primary), "worst": worst,
            "frozen_per_model": r4, "acquisition": sessions}


def review(study):
    cfg = read_json(study / "protocol.json")
    sessions = read_json(study / "acquisition.json")
    directory = study / "review"
    directory.mkdir(exist_ok=True)
    methods = defaultdict(list)
    rows = []
    def add(path, case, key, arm, actor):
        m = read_json(path)
        rows.append({"session":case, "anatomy":cfg["session_anatomies"][case], **row_from_metrics(m,arm,key)})
        methods[case].append((key,arm,actor,path.parent))
    frozen = study / "frozen_r4.json"
    r4 = {}
    if frozen.exists():
        validate_seal(frozen)
        for item in read_json(frozen)["entries"]:
            case, fold = item["session"], item["fold"]
            p = Path(item["metrics"])
            if file_sha256(p) != item["metrics_sha256"]:
                raise ValueError("frozen result was changed after sealing")
            add(p,case,f"R4 {fold}","R4",study/"frozen"/fold/"actor"/case)
    for case in cfg["session_anatomies"]:
        p = study / "evaluation" / case / "metrics.json"
        if p.is_file():
            add(p,case,"R5","R5",study/"actor"/case)
        if case in methods:
            r3_ref = next(iter(methods[case]))[-1] / "metrics.json"
            m = read_json(r3_ref)
            g = next(v for k,v in m.items() if k.startswith("R3_R") and k.endswith("_geometry"))
            m["R3_R3_geometry"] = g
            rows.append({"session":case, "anatomy":cfg["session_anatomies"][case], **row_from_metrics(m,"R3","R3")})
    new_cases = {case for case,v in sessions.items() if str(Path(v["capture_path"]).parent.parent) == str(study)
                 and case == v["anatomy"]}
    for fold in ("F1","F2","F3"):
        sample = [r for r in rows if r["model"] == f"R4 {fold}" and r["anatomy"] in new_cases and r["session"] == r["anatomy"]]
        fields = ["precision","recall","none_specificity","raw_outliers","fused_outliers","median_mm","p90_mm","p95_mm","R2"]
        r4[fold] = {"anatomies": len(sample), "mean":{k:float(np.mean(vals)) if (vals := [r[k] for r in sample if r[k] is not None]) else None for k in fields}}
    summary = aggregate(rows,sessions,r4,cfg)
    write_json(directory / "summary.json", summary)
    if rows:
        with (directory / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for case in cfg["session_anatomies"]:
        methods.setdefault(case, [])
    viewer(study, methods, directory)
    examples = []
    for case in cfg["session_anatomies"]:
        if not (study / "evaluation" / case / "metrics.json").is_file():
            continue
        examples.extend(gallery(study/"matched",study,directory,case,cfg,arm="R5",n_uniform=2,n_extreme=1))
    write_json(directory/"gallery_manifest.json",examples)
    items = []
    for item in examples:
        img = html.escape(item["image"], quote=True)
        label = html.escape(f"{item['case']} · frame {item['frame']} · {item['selection']} · "
                            f"{item['matched']} matched · {item['false_detections']} errors · {item['missed']} missed")
        items.append(f"<figure><a href='{img}'><img loading='lazy' src='{img}' alt='{label}'></a><figcaption>{label}</figcaption></figure>")
    (directory/"gallery.html").write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Phase 1 predictions</title>"
        "<style>body{max-width:1100px;margin:auto;padding:20px;font:16px system-ui}img{width:100%;height:auto}</style>"
        "<h1>Held-out Model A predictions</h1><p><a href='reconstruction.html'>Open point clouds</a></p>"
        "<p>The ground truth and scored detections use offline evaluator overlays.</p>"
        +"".join(items)+"</html>")
    print(f"Review: {len(methods)} sessions, {len(rows)} model rows, {len(examples)} gallery examples",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    args = parser.parse_args()
    review(args.study)
