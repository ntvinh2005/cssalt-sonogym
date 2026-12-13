"""Export V25 actor routes and separately loaded evaluator evidence in Pipeline Replay."""

import argparse
from base64 import b64decode
from errno import EXDEV
import os
from pathlib import Path
from shutil import copy2, copytree

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24_metrics import oracle
from .stage1_landmark_v24_review import clusters, feature_plot
from .stage1_landmark_v25 import PROTOCOL, V24_DIR, lock
from .stage1_landmark_v25_evaluate import ARMS
from .stage1_landmark_v25_routing import evidence
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js

RELEASE = "MODEL_B_V25_HIERARCHICAL_SEMANTIC_ROUTING_REVIEW.zip"
LABELS = {
    "S0": "S0 · Original G0",
    "S1": "S1 · Confidence admission",
    "S2": "S2 · Hierarchical routing",
    "S3": "S3 · Embedding and spatial recovery",
    "S3E": "S3E · Embedding recovery control",
    "S4": "S4 · Combined routing and recovery",
}


def case_data(out, sid, folder, route):
    original = read_js(folder/f"{route}.js", "SONO_CASE")
    xyz = np.frombuffer(b64decode(original["xyz"]), dtype="<f4").reshape(-1, 3)
    vertex = np.frombuffer(b64decode(original["vertex"]), dtype="<u4")
    actor_path = out/"actor"/f"{sid}.npz"
    card = sealed(actor_path.with_suffix(".json"))
    check(actor_path, card["sha256"])
    measured = npz(actor_path)
    check(Path(card["source_path"]), card["source_sha256"])
    baseline = npz(Path(card["source_path"]))
    np.testing.assert_array_equal(vertex, measured["vertex_index"])
    np.testing.assert_array_equal(xyz, measured["xyz_mm"])
    np.testing.assert_array_equal(measured["probability"], baseline["probability"])
    np.testing.assert_array_equal(measured["embedding"], baseline["embedding"])
    prob = measured["probability"]
    lumbar, conditional, _, _ = evidence(prob)
    methods, representations, actors = {}, {}, {}
    routes = sorted({str(r) for a in card["choices"] for r in measured[f"{a}_routing"]})
    route_codes = {s: i for i, s in enumerate(routes)}
    for arm in ARMS:
        if arm not in card["choices"]:
            continue
        key = f"V25{arm}"
        member = measured[f"{arm}_membership"]
        semantic = measured[f"{arm}_semantic"]
        values = baseline["level"] if arm == "S0" else np.zeros_like(baseline["level"])
        methods[key] = {"values": packed(values, "u1"), "representation": key,
                        "measuredAssigned": int((member >= 0).sum()), "measuredTotal": len(vertex)}
        representations[key] = {"membership": packed(member, "<i4"), "semantic": packed(semantic, "u1")}
        anchor = card["anchors"][arm]
        anchor_base = card["anchors"]["S0"]
        actors[key] = {"embedding": "R2", "clusters": clusters(xyz, member),
                       "routing": packed([route_codes[k] for k in measured[f"{arm}_routing"]], "u1"),
                       "region": packed(measured[f"{arm}_region"] + 1, "u1"),
                       "context": packed(measured[f"{arm}_context"], "u1"),
                       "admission": packed(measured[f"{arm}_admitted"], "u1"),
                       "anchorEdge": anchor.get("s") if anchor["valid"] else None,
                       "originalAnchorEdge": anchor_base.get("s") if anchor_base["valid"] else None,
                       "anchorRegions": len(anchor["regions"]), "rule": card["choices"][arm]}
    payload = {"case": sid, "methods": methods, "representations": representations, "arms": actors,
               "features": {"R2": packed(feature_plot(measured["embedding"]), "<f4")},
               "confidence": {"R2": packed(prob.max(axis=1), "<f4")},
               "routingAudit": {"probability": packed(prob, "<f4"), "lumbar": packed(lumbar, "<f4"),
                                "conditional": packed(conditional, "<f4"), "routes": routes}}
    a = folder/"routing-actor.js"
    js(a, "SONO_REPRESENTATION_ACTOR", json_value(payload))

    ref_path = out/"evaluator"/f"{sid}.npz"
    evaluation = sealed(ref_path.with_suffix(".json"))
    check(ref_path, evaluation["sha256"])
    ref = npz(ref_path)
    q, owner = ref["qualified"], ref["owner"]
    evaluator = {}
    for arm in card["choices"]:
        key = f"V25{arm}"
        member = measured[f"{arm}_membership"]
        _, correct = oracle(member, owner, q)
        detail = {}
        for k in np.unique(member[member >= 0]):
            hist = np.bincount(owner[q & (member == k)], minlength=6)[1:]
            detail[int(k)] = {"counts": hist, "oracle_loss": int(hist.sum() - hist.max())}
        evaluator[key] = {"clusters": detail, "qualified": int(q.sum()), "oracle": int(correct.sum()),
                          "unclustered": int((q & (member < 0)).sum()),
                          "gain": evaluation["scores"][arm]["gain"], "damage": evaluation["scores"][arm]["damage"]}
    e = folder/"routing-evaluator.js"
    js(e, "SONO_REPRESENTATION_EVALUATOR", json_value({
        "case": sid, "arms": evaluator, "owner": packed(owner, "u1"), "qualified": packed(q, "u1"),
    }))
    return {"dataset": route, "vertices": len(vertex), "actor_sha256": file_sha256(a),
            "evaluator_sha256": file_sha256(e), "arms": list(methods)}


def link_or_copy(src, dst):
    try:
        return os.link(src, dst)
    except OSError as exc:
        if exc.errno != EXDEV:
            raise
        return copy2(src, dst)


def viewer(root, out):
    lock(out, root/V24_DIR)
    previous = root/V24_DIR/"review"/"viewer"
    target = out/"review"/"viewer"
    target.mkdir(parents=True, exist_ok=True)
    for folder in ("cases", "isaac-sim"):
        if not (target/folder).exists():
            copytree(previous/folder, target/folder, copy_function=link_or_copy)
    for path in previous.iterdir():
        if path.is_file():
            copy2(path, target/path.name)
    copy2(UI/"viewer.js", target/"viewer.js")
    html = (UI/"index.html").read_text().replace(
        "<!-- review-configurations -->", '<script defer src="configurations.js"></script>'
    )
    (target/"index.html").write_text(html)
    configs = read_js(previous/"configurations.js", "SONO_CONFIGS")
    configs["representationAudit"]["V25"] = "routing"
    configs["labels"]["V25"] = "V25 · Lumbar and Sacrum routing"
    cases = {}
    for sid in sorted(configs["cases"]):
        configs["cases"][sid].append("V25")
        route = configs["routes"][sid]["V24"]
        configs["routes"][sid]["V25"] = route
        cases[sid] = case_data(out, sid, target/"cases"/sid, route)
    for key, label in LABELS.items():
        full = "V25" + key
        if any(full in c["arms"] for c in cases.values()):
            configs["methods"][full] = [label, "Frozen representation" if key == "S0" else "Measured routing diagnostic"]
    if len(cases) != 44:
        raise ValueError("Catalog must include all 44 original anatomies")
    js(target/"configurations.js", "SONO_CONFIGS", configs)
    guide = """# V25 hierarchical semantic routing review

Open **viewer/index.html** and select V25 under Reconstruction. Choose S0–S4
where available. S3E is the embedding-only recovery control. Open the
Representation audit panel and choose a measured vertex ID to inspect the four
original probabilities, their lumbar sum, conditional parts, membership and
routing. Use the color selector to view new admission, contextual recovery,
uncertainty and Sacrum changes. The viewer uses the original point coordinates.
Reference mode loads evaluator-only level ownership and oracle losses. New
routing arms display measured clusters without inherited graph or numbering.
"""
    for path in (out/"review"/"START_HERE.md", target/"START_HERE.md"):
        path.write_text(guide)
    receipt(out/"review"/"manifest.json", {"cases": cases,
            "config": file_sha256(target/"configurations.js"),
            "viewer_js": file_sha256(target/"viewer.js"), "lock": file_sha256(out/"protocol_lock.json")})
    print("Verified all 44 V25 viewer case payloads against exact sealed measured vertices", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("action", choices=("viewer", "package"))
    parser.add_argument("--destination", type=Path)
    a = parser.parse_args()
    if a.action == "viewer":
        viewer(a.root, a.out)
    else:
        package(a.out, RELEASE, PROTOCOL, "PHASE1_MODEL_B_V25*",
                ("compatibility",), destination=a.destination)
