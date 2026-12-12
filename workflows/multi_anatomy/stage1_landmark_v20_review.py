"""Extend the V19 offline inspector with matched support and counterfactual levels."""

import argparse
from base64 import b64decode
import os
from pathlib import Path
from shutil import copy2, copytree
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, map_from
from .stage1_landmark_v151 import load_stage
from .stage1_landmark_v163_reproduce import archived
from .stage1_landmark_v17_data import FOLDS
from .stage1_landmark_v20 import DEPENDENCIES, PROTOCOL
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js


RELEASE = "MODEL_B_V20_ASSIGNMENT_AWARE_GRAPH_REVIEW.zip"


def lineage(root, out):
    _, v17, plan = inputs(root, V18)
    stages = {}
    for stage in (*FOLDS, "calibration", "retrospective"):
        upstream = stage if stage in FOLDS else "final"
        model = v17 / "fitting" / f"{upstream}.json"
        training = sealed(model)
        path = archived(root, stage)[0] / "fitting.json"
        relation = sealed(path)
        _, _, source, _, _, _, _, frozen = load_stage(root, stage)
        cfg = source / "S2" / "configuration.json"
        stages[stage] = {"model_a": plan["model_a"][upstream], "model_b": training["arms"][training["selected"]],
                         "model_b_route_receipt": file_sha256(model), "fit": plan["splits"][upstream],
                         "signed_relation": {k: relation[k] for k in ("fit", "held", "inner_splits",
                                                                     "fitting_sources", "source_numbering_configuration")},
                         "signed_relation_receipt": file_sha256(path), "s2_configuration": file_sha256(cfg),
                         "candidate_freeze": frozen.get("protocol", frozen.get("source_sha256")),
                         "notes": "Frozen upstream lineage. No V20 fitting or threshold selection."}
    receipt(out / "review" / "lineage.json", {"upstream_plan": file_sha256(v17 / "plan.json"),
                                              "archive_model_a": plan["archive_model_a"],
                                              "archived_jlong": plan["archived_jlong"], "stages": stages})


def viewer(root, out):
    archive = root / read_json(PROTOCOL)["archive"]
    source = archive / "review" / "viewer"
    dest = out / "review" / "viewer"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("cases", "isaac-sim"):
        if not (dest / name).exists():
            copytree(source / name, dest / name, copy_function=os.link)
    for path in source.iterdir():
        if path.is_file():
            copy2(path, dest / path.name)
    for name in ("viewer.js", "viewer.css", "index.html"):
        copy2(UI / name, dest / name)
    html = dest / "index.html"
    html.write_text(html.read_text().replace("<!-- review-configurations -->", '<script defer src="configurations.js"></script>'))
    lineage(root, out)
    configuration = read_js(source / "configurations.js", "SONO_CONFIGS")
    configuration["labels"]["V20"] = "V20 · assignment-aware factor graph"
    configuration["methods"]["S6"] = ["V20 final map", "Evidence-aware assignment and abstention"]
    configuration["assignment"] = {"V20": True}
    configuration["factor"]["V20"] = True
    paths = sorted((out / "actor").glob("s*.json"))
    if len(paths) != 44 or {p.stem for p in paths} != set(configuration["cases"]):
        raise ValueError("V20 replay requires the exact 44-case catalog")
    manifest = {}
    for path in paths:
        sid = path.stem
        actor = sealed(path)
        ev = sealed(out / "evaluator" / path.name)
        check(path, ev["actor_sha256"])
        v19_path = archive / "actor" / path.name
        check(v19_path, actor["input"]["v19_actor"])
        v19 = sealed(v19_path)
        pred_path = Path(v19["input"]["prediction"])
        check(pred_path, actor["input"]["prediction"])
        pred = npz(pred_path)
        inventory_path = archive / "inventory" / path.name
        check(inventory_path, actor["input"]["inventory"])
        raw = sealed(inventory_path)
        inventory = {r["identity"]: r for r in raw["maps"]}
        for k, source_path in (("inventory", inventory_path), ("neural", archive / "neural" / path.name)):
            holder = out / k
            holder.mkdir(exist_ok=True)
            for copy in (source_path, source_path.with_suffix(".sha256")):
                if not (holder / copy.name).exists():
                    os.link(copy, holder / copy.name)
        folder = dest / "cases" / sid
        existing = configuration["routes"][sid]["V17-frozen"]
        configuration["routes"][sid]["V20"] = existing
        configuration["cases"][sid].append("V20")
        data = read_js(folder / f"{existing}.js", "SONO_CASE")
        np.testing.assert_array_equal(np.frombuffer(b64decode(data["vertex"]), dtype="<u4"), pred["vertex_index"])
        np.testing.assert_array_equal(np.frombuffer(b64decode(data["xyz"]), dtype="<f4").reshape(-1, 3), pred["xyz_mm"])
        label = point_labels(pred["membership"], map_from(inventory[actor["selected"]]))
        expected = inventory[actor["selected"]]["point_sha256"]
        if point_signature(pred["vertex_index"], label) != expected:
            raise ValueError("V20 viewer map cannot be reproduced")
        f6 = ev["selection"]["S6"]
        observed = read_js(folder / "factor-actor.js", "SONO_FACTOR_ACTOR")
        choices = {"original": actor["original"], "minimum energy": actor["proposed"], "emitted": actor["selected"],
                   "V19 F4": v19["ranks"]["F4"][0]}
        ids = set(map(str, choices.values()))
        method = {"values": packed(label, "u1"), "representation": "J-Long",
                  "anchor": data["methods"]["P2"]["anchor"], "correct": f6["native"],
                  "qualified": ev["denominators"]["native"], "assigned": f6["native_assigned"]}
        js(folder / "assignment-actor.js", "SONO_ASSIGNMENT_ACTOR", {
            "case": sid, "method": method, "choices": choices, "reason": actor["reason"],
            "nodes": observed["nodes"], "signals": actor["signals"], "quality": actor["qualities"],
            "sharedAnchors": actor["shared_anchors"],
            "profiles": {k: actor["assignment_evidence"][k] for k in sorted(ids)},
            "scores": {k: actor["scores"][k] for k in sorted(ids)},
            "comparisons": {k: v for k, v in actor["baseline_comparisons"].items() if k in ids}})
        js(folder / "assignment-evaluator.js", "SONO_ASSIGNMENT_EVALUATOR", {
            "case": sid, "oracle": ev["oracle_id"], "correct": ev["pool_oracle"],
            "cases": {k: ev["candidate_metrics"][k]["vs_same"]["lumbar"] for k in sorted(ids)}})
        manifest[sid] = {"actor": file_sha256(folder / "assignment-actor.js"),
                         "evaluator": file_sha256(folder / "assignment-evaluator.js"),
                         "points": len(label), "point_sha256": expected, "geometry_route": existing}
    js(dest / "configurations.js", "SONO_CONFIGS", configuration)
    notes = ("# Model B V20 assignment-aware graph review\n\n"
             "Open **viewer/index.html** in the extracted ZIP. Select **V20 · assignment-aware factor graph** "
             "under Reconstruction. Open **Anatomical factor graph** to compare the original, minimum energy, "
             "emitted and V19 F4 candidates. Reference mode loads evaluator correctness and oracle metadata.\n")
    for path in (out / "review" / "START_HERE.md", dest / "START_HERE.md"):
        path.write_text(notes)
    receipt(out / "review" / "manifest.json", {"cases": manifest, "protocol": file_sha256(PROTOCOL),
                                              "dependency_graph": file_sha256(DEPENDENCIES),
                                              "viewer_config": file_sha256(dest / "configurations.js")})
    print("Exact V20 geometry and emitted assignments verified", len(manifest), flush=True)


def package(out, release=RELEASE, protocol=PROTOCOL, report_glob="PHASE1_MODEL_B_V20*", extra=(), destination=None):
    items = {}
    for directory in ("actor", "evaluator", "fitting", "inventory", "neural", "verification", "results", "review", *extra):
        for p in (out / directory).rglob("*"):
            if p.is_file():
                rel = out / "review" if p.is_relative_to(out / "review" / "viewer") else out
                items[str(p.relative_to(rel))] = p
    for p in out.iterdir():
        if p.is_file() and p.suffix in {".log", ".json", ".sha256", ".psv"} and not p.name.startswith(("MODEL_B", "ood-")):
            items[p.name] = p
    for p in (*Path("docs/research").glob(report_glob), *protocol.parent.iterdir()):
        if p.is_file():
            items[str(p)] = p
    items["START_HERE.md"] = out / "review" / "START_HERE.md"
    sums = "".join(f"{file_sha256(p)}  {k}\n" for k, p in sorted(items.items()))
    destination = out if destination is None else destination
    tmp = destination / f"{release}.writing"
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for name, p in sorted(items.items()):
            z.write(p, name, compress_type=ZIP_STORED if p.suffix in {".webp", ".png"} else ZIP_DEFLATED)
        z.writestr("SHA256SUMS", sums)
    with ZipFile(tmp) as z:
        if failed := z.testzip():
            raise ValueError(f"Failed review CRC check for {failed}")
    dest = destination / release
    tmp.replace(dest)
    digest = file_sha256(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n")
    check(dest, digest)
    print("Verified", digest, dest, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("output", type=Path)
    args.add_argument("action", choices=("viewer", "package"))
    p = args.parse_args()
    viewer(p.root, p.output) if p.action == "viewer" else package(p.output)
