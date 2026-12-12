"""Add V19 factor receipts to the existing offline V18 replay and verify the release."""

import argparse
from base64 import b64decode
import os
from pathlib import Path
from shutil import copy2, copytree
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, map_from
from .stage1_landmark_v19 import PROTOCOL
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js


RELEASE = "MODEL_B_V19_ANATOMICAL_FACTOR_GRAPH_REVIEW.zip"


def viewer(root, out):
    _, _, manifest = inputs(root, V18)
    archive = root / "stage1-model-b-v18"
    configuration = out / "review"
    target = configuration / "viewer"
    target.mkdir(parents=True, exist_ok=True)
    source = archive / "review" / "viewer"
    for name in ("cases", "isaac-sim"):
        if not (target / name).exists():
            copytree(source / name, target / name, copy_function=os.link)
    for file in source.iterdir():
        if file.is_file():
            copy2(file, target / file.name)
    for name in ("viewer.js", "viewer.css", "index.html"):
        copy2(UI / name, target / name)
    html = target / "index.html"
    html.write_text(html.read_text().replace("<!-- review-configurations -->",
                                             '<script defer src="configurations.js"></script>'))
    configs = read_js(source / "configurations.js", "SONO_CONFIGS")
    configs["labels"]["V19"] = "V19 · conservative factor graph"
    configs["methods"]["F5"] = ["V19 factor graph", "Conservative factor-based selection"]
    configs["factor"] = {"V19": True}
    receipts = {}
    for sid in sorted(manifest["cases"]):
        folder = target / "cases" / sid
        actor = sealed(out / "actor" / f"{sid}.json")
        ev = sealed(out / "evaluator" / f"{sid}.json")
        check(out / "actor" / f"{sid}.json", ev["actor_sha256"])
        candidate_archive = sealed(archive / "actor" / "R2" / f"{sid}.json")
        chosen = actor["decision"]["selected"]
        picks = set((chosen, actor["decision"]["proposed"], candidate_archive["selected"]))
        routes = configs["routes"][sid]
        routes["V19"] = routes["V17-frozen"]
        configs["cases"][sid].append("V19")
        data = read_js(folder / f'{routes["V19"]}.js', "SONO_CASE")
        pred_path = Path(actor["input"]["prediction"])
        check(pred_path, actor["input"]["prediction_sha256"])
        pred = npz(pred_path)
        np.testing.assert_array_equal(np.frombuffer(b64decode(data["vertex"]), dtype="<u4"), pred["vertex_index"])
        np.testing.assert_array_equal(np.frombuffer(b64decode(data["xyz"]), dtype="<f4").reshape(-1, 3), pred["xyz_mm"])
        np.testing.assert_array_equal(np.frombuffer(b64decode(data["methods"]["P2"]["values"]), dtype="u1"), pred["level"])
        inventory = {c["identity"]: c for c in candidate_archive["candidates"]}
        receipt(out / "inventory" / f"{sid}.json", {
            "case": sid, "source": actor["input"]["archive_sha256"],
            "original": candidate_archive["selected"],
            "maps": [{k: c.get(k) for k in ("identity", "point_sha256", "completed", "provenance",
                                           "raw_index", "decision", "score", "rank",
                                           "track_order_admissible")} for c in inventory.values()]})
        levels = point_labels(pred["membership"], map_from(inventory[chosen]))
        if point_signature(pred["vertex_index"], levels) != inventory[chosen]["point_sha256"]:
            raise ValueError(f"Viewer F5 assignment mismatch for {sid}")
        path = out / "neural" / f"{sid}.json"
        neural = sealed(path) if path.exists() else None
        if neural and (neural["cloud"] != actor["input"]["prediction_sha256"] or
                       neural["checkpoint"] != actor["model_b"]["sha256"]):
            raise ValueError("Neural descriptor data corresponds to a different measured cloud")
        f5 = ev["selection"]["F5"]
        details = actor["selected_details"]
        anchor_id = details[str(chosen)]["anchor_detail"]["chosen"][0]
        source_card = sealed(pred_path.with_name("actor.json"))
        anchor = source_card["anchors"][anchor_id]["anchor_xyz"] if anchor_id is not None else None
        method = {"values": packed(levels, "u1"), "representation": "J-Long",
                  "anchor": data["methods"]["P2"]["anchor"] if chosen == candidate_archive["selected"] else anchor,
                  "correct": f5["native"], "qualified": ev["denominators"]["native"], "assigned": f5["native_assigned"]}
        node_card = {k: {"part": n["part"], "track": n["track"], "points": n["point_count"],
                         "confidence": n["semantic"]["mean"][n["part"]],
                         "dispersion": n["instance"]["median_distance"], "fragments": len(n["instance"]["fragment_sizes"]),
                         "center": n["geometry"]["center_mm"], "extent": n["geometry"]["extent_mm"],
                         "frames": len(n["observation"]["frames"]), "lanes": len(n["observation"]["lane_support"]),
                         "viewCells": n["observation"]["pose_cells"], "acoustic": n["acoustic"],
                         "reliability": n["reliability"], "neural": bool(neural and k in neural["vectors"])}
                     for k, n in actor["nodes"].items()}
        record = {"case": sid, "method": method, "original": candidate_archive["selected"], "decision": actor["decision"],
                  "nodes": node_card, "edges": actor["edges"],
                  "details": {str(k): details[str(k)] for k in sorted(picks)},
                  "changes": {str(k): actor["comparison_to_original"][str(k)] for k in sorted(picks)}}
        js(folder / "factor-actor.js", "SONO_FACTOR_ACTOR", record)
        js(folder / "factor-evaluator.js", "SONO_FACTOR_EVALUATOR", {
            "case": sid, "best": ev["oracle_id"], "native": ev["pool_oracle"], "eligible": ev["denominators"]["native"],
            "gain": f5["vs_same"]["lumbar"]["gained"], "damage": f5["vs_same"]["lumbar"]["damaged"]})
        receipts[sid] = {"actor": file_sha256(folder / "factor-actor.js"),
                        "evaluator": file_sha256(folder / "factor-evaluator.js"),
                        "vertices": len(levels), "points_digest": inventory[chosen]["point_sha256"],
                        "representation": routes["V19"]}
    js(target / "configurations.js", "SONO_CONFIGS", configs)
    guide = ("# Model B V19 anatomical factor graph review\n\nOpen **viewer/index.html** from the extracted ZIP. "
             "Choose **V19 · conservative factor graph** in Reconstruction, then open **Anatomical factor graph**. "
             "Inspect the original, minimum-energy and emitted candidates. "
             "Node, edge and group menus describe measured evidence. Reference exposes the evaluator-only candidate oracle.\n")
    for path in (configuration / "START_HERE.md", target / "START_HERE.md"):
        path.write_text(guide)
    receipt(configuration / "manifest.json", {
        "cases": receipts, "protocol_sha256": file_sha256(PROTOCOL),
        "viewer_config_sha256": file_sha256(target / "configurations.js"), "source": str(source)})
    print("Verified V19 geometry and assignments", len(receipts), flush=True)


def package(out):
    items = {}
    for directory in ("actor", "evaluator", "neural", "inventory", "verification", "results", "review"):
        for file in (out / directory).rglob("*"):
            if file.is_file():
                rel = out / "review" if file.is_relative_to(out / "review" / "viewer") else out
                items[str(file.relative_to(rel))] = file
    for file in out.iterdir():
        if file.is_file() and file.suffix in (".log", ".json", ".sha256", ".psv") and not file.name.startswith("MODEL_B"):
            items[file.name] = file
    for file in (*Path("docs/research").glob("PHASE1_MODEL_B_V19*"), *PROTOCOL.parent.iterdir()):
        if file.is_file():
            items[str(file)] = file
    items["START_HERE.md"] = out / "review" / "START_HERE.md"
    work = out / f"{RELEASE}.writing"
    sums = "".join(f"{file_sha256(p)}  {key}\n" for key, p in sorted(items.items()))
    with ZipFile(work, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for key, p in sorted(items.items()):
            archive.write(p, key, compress_type=ZIP_STORED if p.suffix in (".webp", ".png") else ZIP_DEFLATED)
        archive.writestr("SHA256SUMS", sums)
    with ZipFile(work) as archive:
        if failed := archive.testzip():
            raise ValueError(f"Review ZIP failed CRC check for {failed}")
    dest = out / RELEASE
    work.replace(dest)
    digest = file_sha256(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n")
    check(dest, digest)
    print("Verified", digest, dest, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("action", choices=("viewer", "package"))
    args = cli.parse_args()
    if args.action == "viewer":
        viewer(args.root, args.output)
    else:
        package(args.output)
