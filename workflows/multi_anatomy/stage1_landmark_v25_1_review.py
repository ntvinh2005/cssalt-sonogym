"""Export independently rebuilt routing variants through the existing Pipeline Replay."""

import argparse
from base64 import b64decode
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24_review import clusters, feature_plot
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v25_1 import PROTOCOL, lock
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js

RELEASE = "MODEL_B_V25_1_END_TO_END_ROUTING_REVIEW.zip"
NAMES = {"D0": "S0 · Original G0 + P2", "D1": "S1 · Confidence admission + P2",
         "D2": "S3 · Context recovery + P2", "D3": "S4 · Combined routing + P2"}


def name(arm):
    return "V25_1_" + arm


def geometry(template, pred, actor):
    # The original A2 B-mode replay coordinates and raw projections are reused exactly.
    xyz = np.frombuffer(b64decode(template["xyz"]), dtype="<f4").reshape(-1, 3)
    vertex = np.frombuffer(b64decode(template["vertex"]), dtype="<u4")
    np.testing.assert_array_equal(xyz, pred["xyz_mm"])
    np.testing.assert_array_equal(vertex, pred["vertex_index"])
    member = pred["membership"]
    records = clusters(xyz, member)
    edges = actor["edges"]
    graph = np.asarray([[records[i]["center"], records[j]["center"]] for i,j in edges], np.float32)
    return xyz, records, graph


def export_arm(out, folder, sid, arm, source, evaluation, evidence, audit):
    dest = out/"actor"/arm/sid
    seal = sealed(dest/"routing_replay.json")
    check(dest/"actor.json", seal["actor"])
    actor = sealed(dest/"actor.json")
    check(dest/"prediction.npz", actor["sha256"])
    p = npz(dest/"prediction.npz")
    xyz, cluster_data, graph = geometry(source, p, actor)
    variant = name(arm)
    level, side, member = (p[k] for k in ("level","side","membership"))
    record = evaluation["scores"][arm]
    qualified, actual = evidence["qualified"], evidence[f"{arm}_native"]
    np.testing.assert_array_equal(qualified & (level == evidence["owner"]), actual)
    if len(qualified) != len(xyz) or int(actual.sum()) != record["native"]:
        raise ValueError("Exported labels do not match the frozen evaluator")
    base_level, _, base_side, _ = maps(p, actor["baseline_numbering"])
    methods = {}
    panels = {}
    options = (("P2", level, side, actor["numbering"], int(actor["selected_id"])),
               ("A1", base_level, base_side, actor["baseline_numbering"], 0))
    candidates = {i["identity"]: i for i in actor["inventory"]}
    for key, labels, lateral, numbering, cid in options:
        anchor = numbering["anchor"]
        methods[key] = {"values": packed(labels, "u1"), "side": packed(lateral, "i1"),
                        "representation": "J-Long", "measuredAssigned": int((labels > 0).sum()),
                        "measuredTotal": len(labels), "anchor": anchor.get("anchor_xyz") if anchor["valid"] else None}
        candidate = candidates[cid]
        panels[key] = {"embedding": "R2", "clusters": cluster_data, "candidateId": cid, "rank": candidate.get("rank"),
                       "score": candidate.get("score"), "reason": actor["p2"][str(cid)]["reason"],
                       "candidateCount": len(candidates), "rawEdge": seal["raw_edge_mm"],
                       "selectedEdge": anchor["s"] if anchor["valid"] else None,
                       "selectedSource": anchor.get("source"), "regionCount": seal["region_count"]}
    overlay = evidence[f"{arm}_new_members"]
    route_record = {
        "case": sid, "arms": panels, "numbering": True, "recovered": packed(overlay, "u1"),
        "features": {"R2": packed(feature_plot(p["embedding"]), "<f4")},
        "confidence": {"R2": packed(p["probability"].max(1), "<f4")},
    }
    data = {**source, "variant": variant, "methods": methods, "representationAudit": route_record,
            "representations": {"J-Long": {"membership": packed(member, "<i4"), "semantic": packed(p["semantic"], "u1")}},
            "graph": packed(graph, "<f4"),
            "graphDetails": {"edges": actor["edges"], "probability": actor["probabilities"]["learned"],
                             "sacrumCandidates": [{k: q[k] for k in ("s","anchor_xyz","valid","interval","source") if k in q}
                                                   for q in actor["anchors"]]}}
    histograms = {}
    for i in cluster_data:
        count = np.bincount(evidence["owner"][qualified & (member == i)], minlength=6)
        histograms[i] = {"counts": count[1:], "oracle_loss": int(count.sum()-count.max())}
    lost = [r for r in audit["arms"][arm]["strict_events"] if r["lost_strict"]]
    lost_mask = np.zeros(len(xyz), bool)
    for r in lost:
        lost_mask[r["old"]["matched_vertices"]] = True
    shared = {"clusters": histograms, "oracle": record["oracle"], "qualified": record["native_den"],
              "unclustered": record["unclustered"], "candidateOracle": record["candidate_oracle"],
              "lostMatches": [r["identity"] for r in lost]}
    ref = {"id": sid, "variant": variant, "owner": packed(np.where(qualified,evidence["owner"],0),"u1"),
           "part": packed(evidence["part"],"i1"), "side": packed(evidence["side"],"i1"),
           "numberingAudit": {"case": sid, "lostMask": packed(lost_mask,"u1"),
                             "qualified": packed(qualified,"u1"), "arms": {
                                  "P2": {**shared, "actual": int(actual.sum())},
                                  "A1": {**shared, "actual": int((qualified & (base_level == evidence["owner"])).sum())},
                             }}}
    a,e = (folder/f"{variant}{suffix}.js" for suffix in ("","-evaluation"))
    js(a,"SONO_CASE",json_value(data))
    js(e,"SONO_EVALUATION",json_value(ref))
    return {"points": len(xyz), "edges": len(actor["edges"]), "actor_sha256": file_sha256(a),
            "evaluator_sha256": file_sha256(e)}


def viewer(root, v25, out):
    lock(root, v25, out)
    prior = v25/"review"/"viewer"
    target = out/"review"/"viewer"
    target.mkdir(parents=True, exist_ok=True)
    for directory in ("cases","isaac-sim"):
        if not (target/directory).exists():
            copytree(prior/directory,target/directory,copy_function=link_or_copy)
    for p in prior.iterdir():
        if p.is_file():
            copy2(p,target/p.name)
    copy2(UI/"viewer.js",target/"viewer.js")
    configs = read_js(prior/"configurations.js","SONO_CONFIGS")
    cases = {}
    for sid in sorted(configs["cases"]):
        folder = target/"cases"/sid
        template = read_js(folder/f"{configs['routes'][sid]['V25']}.js","SONO_CASE")
        case_path = out/"evaluator"/f"{sid}.npz"
        evaluation = sealed(case_path.with_suffix(".json"))
        check(case_path,evaluation["sha256"])
        evidence = npz(case_path)
        audit = sealed(out/"representation"/f"{sid}.json")
        cases[sid] = {name(arm): export_arm(out,folder,sid,arm,template,evaluation,evidence,audit) for arm in NAMES}
        for arm in NAMES:
            variant = name(arm)
            configs["cases"][sid].append(variant)
            configs["routes"][sid][variant] = variant
    if len(cases) != 44:
        raise ValueError("Expected all 44 archived anatomy cases")
    configs["labels"].update({name(k):v for k,v in NAMES.items()})
    configs["numberedRouting"] = [name(k) for k in NAMES]
    js(target/"configurations.js","SONO_CONFIGS",configs)
    guide = """# V25.1 end-to-end semantic routing review

Open **viewer/index.html**. The Reconstruction selector offers the four frozen
routing arms. Each arm has an independently rebuilt E2 graph, P2 numbering and
A1 fallback. Use Graph in Clusters or Number. Open Representation audit for the
selected candidate and Sacrum edge, and use Recovered support to locate new
members. Reference mode loads the qualified oracle, actual correctness and lost
strict-instance support. The scan geometry and calibration are the original A2
replay. Measurements, cluster IDs, graph endpoints and signed relationship
rows are sealed per arm.
"""
    for p in (out/"review"/"START_HERE.md", target/"START_HERE.md"):
        p.write_text(guide)
    receipt(out/"review"/"manifest.json", {"cases": cases, "viewer": file_sha256(target/"viewer.js"),
             "config": file_sha256(target/"configurations.js")})
    print("Exported 176 aligned numbered variants across all 44 anatomy cases", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","v25","out"):
        p.add_argument(arg,type=Path)
    p.add_argument("action",choices=("viewer","package"))
    a = p.parse_args()
    if a.action == "viewer":
        viewer(a.root,a.v25,a.out)
    else:
        package(a.out, RELEASE, PROTOCOL, "PHASE1_MODEL_B_V25_1*", ("representation",), destination=a.out)
