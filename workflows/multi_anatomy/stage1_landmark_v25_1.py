"""Reproduce sealed routing and rebuild each arm with the original frozen numbering actor."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_actor import context, infer
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v18 import PROTOCOL as V18, inputs
from .stage1_landmark_v25 import anchor_for, lock as lock_v25, scene_coordinates, track_config, V24_DIR
from .stage1_landmark_v25_1_audit import audit_case, source
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v25_1/protocol.json")
AUDIT = Path("workflows/multi_anatomy/stage1_landmark_v25_1_audit.py")
ACTOR = Path("workflows/multi_anatomy/stage1_landmark_v25_1.py")


def lock(root, v25, out, initialize=False):
    lock_v25(v25, root/V24_DIR)
    source_seals = [v25/f"{n}.json" for n in ("protocol_lock", "selection", "lineage")]
    v25_gate = v25/"results"/"representation_gate.json"
    if sealed(v25_gate)["selected"] != "S0":
        raise ValueError("Original V25 gate decision differs")
    files = (PROTOCOL, ACTOR, AUDIT, v25_gate, *source_seals)
    stamp = out/"protocol_lock.json"
    if initialize and not stamp.exists():
        receipt(stamp, {"hashes": {str(p): file_sha256(p) for p in files},
                        "job": os.environ.get("SLURM_JOB_ID")})
    locked = sealed(stamp)
    if set(locked["hashes"]) != set(map(str, files)):
        raise ValueError("Frozen inputs differ")
    for p, digest in locked["hashes"].items():
        check(Path(p), digest)
    return file_sha256(stamp)


def audit_gate(out, plan, cfg, digest):
    packets = {}
    totals = {k: {d: 0 for d in cfg["arms"]} for k in cfg["expected"]}
    for sid, row in sorted(plan["cases"].items()):
        path = out/"representation"/f"{sid}.json"
        r = sealed(path)
        if r["protocol"] != digest or r["cohort"] != row["cohort"]:
            raise ValueError("Representation audit used a different protocol or cohort")
        packets[sid] = file_sha256(path)
        for arm in cfg["arms"]:
            totals[r["cohort"]][arm] += r["arms"][arm]["representation"]["oracle"]
    for cohort, table in totals.items():
        if list(table.values()) != cfg["expected"][cohort]["oracle"]:
            raise ValueError(f"V25 oracle does not reproduce on {cohort}")
    receipt(out/"representation_audit.json", {"protocol": digest, "cases": packets, "totals": totals,
                                              "job": os.environ.get("SLURM_JOB_ID")})
    print("Exact V25 reproduction and strict-instance audit complete", totals, flush=True)


def candidate_signature(card):
    return [(c["identity"], c["point_sha256"], c.get("rank"),
             [(a["family"], a.get("anchor")) for a in c["provenance"]]) for c in card["inventory"]]


def compare_d0(dest, parent, pred, updated, output):
    for k in ("level", "relative", "side"):
        np.testing.assert_array_equal(updated[k], pred[k], err_msg=f"{dest}: frozen {k}")
    for k in ("numbering", "baseline_numbering", "selected_id", "edges", "anchors", "h3_available"):
        if output[k] != parent[k]:
            raise ValueError(f"{dest}: exact baseline {k} does not reproduce")
    np.testing.assert_allclose(output["probabilities"]["learned"], parent["probabilities"]["learned"],
                               rtol=0, atol=1e-12)
    if candidate_signature(output) != candidate_signature(parent):
        raise ValueError(f"{dest}: exact baseline completed maps, ranks or provenance differ")


def run_case(root, v25, out, plan, selection, cfg, sid, mode, gate, decoder):
    audit_file = out/"representation"/f"{sid}.json"
    check(audit_file, gate["cases"][sid])
    card, parent, data, pred = source(v25, sid, plan, selection)
    stage = card["fold"]
    role = plan["cases"][sid]["cohort"]
    recipe = stage if role == "D28" else role
    state = context(root, recipe)
    cloud = Path(parent["reconstruction_dir"])
    raw, _, _ = measured(cloud)
    cfg13 = decoder[2]
    x, visits = scene_coordinates(pred, raw, cfg13)
    # Both ways of supplying Sacrum support must agree. The existing actor
    # keeps the original semantic probability matrix for lumbar descriptors.
    unmasked = anchor_for(pred, pred, x, visits, cfg13)
    output_arms = ("D0",) if mode == "baseline" else ("D1", "D2", "D3")
    for arm in output_arms:
        variant = cfg["arms"][arm]
        selected = {**pred, **{k: data[f"{variant}_{k}"] for k in (
            "semantic", "membership", "centers_xyz_mm", "center_part", "center_support", "center_instance_id")},
            "decoder_eligible": data[f"{variant}_admitted"]}
        if json_value(unmasked) != card["anchors"][variant]:
            raise ValueError(f"{sid}/{arm}: masked and original input Sacrum hypotheses differ")
        dest = out/"actor"/arm/sid
        infer(dest, sid, role, stage, selected, cloud, card["model_b"], state)
        output = sealed(dest/"actor.json")
        check(dest/"prediction.npz", output["sha256"])
        numbered = npz(dest/"prediction.npz")
        for k in ("xyz_mm", "vertex_index", "raw_to_fused", "probability", "embedding", "semantic", "membership"):
            np.testing.assert_array_equal(numbered[k], selected[k])
        if arm == "D0":
            compare_d0(dest, parent, pred, numbered, output)
        receipt(dest/"routing_replay.json", {"arm": arm, "v25_arm": variant, "recipe": recipe, "fold": stage,
                 "parent": card["source_sha256"], "v25": card["sha256"], "actor": file_sha256(dest/"actor.json"),
                 "audit": gate["cases"][sid], "job": os.environ.get("SLURM_JOB_ID"),
                 "raw_edge_mm": unmasked["s"] if unmasked["valid"] else None,
                 "region_count": len(unmasked["regions"]), "eligible_regions": len(unmasked["eligible_regions"])})


def baseline_gate(out, plan, digest):
    receipts = {}
    for sid in sorted(plan["cases"]):
        folder = out/"actor"/"D0"/sid
        path = folder/"routing_replay.json"
        replay = sealed(path)
        check(folder/"actor.json", replay["actor"])
        receipts[sid] = file_sha256(path)
    receipt(out/"baseline_replay.json", {"cases": receipts, "protocol": digest,
                                         "job": os.environ.get("SLURM_JOB_ID")})
    print("Exact archived D0 actor replay on all 44 anatomies", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "v25", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("action", choices=("lock", "audit", "audit-gate", "baseline", "baseline-gate", "variants"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    cfg = read_json(PROTOCOL)
    digest = lock(a.root, a.v25, a.out, a.action == "lock")
    if a.action == "lock":
        return
    _, _, plan = inputs(a.root, V18)
    selection = sealed(a.v25/"selection.json")
    cases = sorted(plan["cases"])[a.shard::a.workers]
    if a.action == "audit":
        decoder = track_config(a.root)
        for sid in cases:
            audit = audit_case(a.root, a.v25, sid, plan, selection, cfg, decoder)
            receipt(a.out/"representation"/f"{sid}.json", {**audit, "protocol": digest})
            print("Verified", sid, flush=True)
    elif a.action == "audit-gate":
        audit_gate(a.out, plan, cfg, digest)
    elif a.action == "baseline-gate":
        baseline_gate(a.out, plan, digest)
    else:
        torch.set_num_threads(1)
        gate = sealed(a.out/"representation_audit.json")
        check(a.out/"protocol_lock.json", gate["protocol"])
        d0 = sealed(a.out/"baseline_replay.json") if a.action == "variants" else None
        decoder = track_config(a.root)
        for sid in cases:
            if d0:
                check(a.out/"actor"/"D0"/sid/"routing_replay.json", d0["cases"][sid])
            run_case(a.root, a.v25, a.out, plan, selection, cfg, sid, a.action, gate, decoder)


if __name__ == "__main__":
    main()
