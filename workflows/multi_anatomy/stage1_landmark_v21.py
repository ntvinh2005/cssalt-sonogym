"""Replay held Model C evidence and integrate only structured landmark observations."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v138_run import config
from .stage1_landmark_v151 import STAGES, load_stage
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v17_data import V3
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, map_from, parameter_source
from .stage1_landmark_v21_factors import candidate_evidence, legacy, pick, structured
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_transition_v152_data import SPEC
from .stage1_transition_v152_evaluate import AXIS, held_prediction
from .stage1_transition_v152_model import aggregate_landmark, projected


PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v21/protocol.json")
ACTUAL = ("O0", "S2", "F4", "S6", "Sacrum-only", "C1-U2", "C1-U3", "C1-mid", "C1-two", "C1-local",
          "C1-only", "joint", "E5")


def bridge(root, out, plan):
    detector = root / plan["detector"]
    split = sealed(detector / "split.json")
    policy_path = detector / "policy.json"
    policy = sealed(policy_path)
    check(detector / "split.json", policy["split_sha256"])
    check(SPEC, policy["protocol_sha256"])
    union = set(split["train"]) | set(split["calibration"])
    if union & set(split["held"]) or set(split["train"]) & set(split["calibration"]):
        raise ValueError("Model C checkpoint dependencies overlap its holdout")
    arms = {}
    for name in ("C1", "C2"):
        folder = detector / "models" / name
        train = sealed(folder / "training.json")
        check(folder / "checkpoint.pt", policy["arms"][name]["checkpoint_sha256"])
        if train["checkpoint_sha256"] != policy["arms"][name]["checkpoint_sha256"]:
            raise ValueError("Model C checkpoint lineage differs from policy")
        arms[name] = {"sha256": train["checkpoint_sha256"], "threshold": policy["arms"][name]["threshold"],
                      "parameters": train["parameters"], "training": train["training_anatomies"],
                      "calibration": train["calibration_anatomies"]}
        if set(arms[name]["training"]) != set(split["train"]) or set(arms[name]["calibration"]) != set(split["calibration"]):
            raise ValueError("Model C checkpoint has different fitting parents")
    receipt(out / "detector_lineage.json", {"arms": arms, "split": split, "policy_sha256": file_sha256(policy_path),
             "architecture": {"C1": "single B-mode", "C2": "five-frame center-window B-mode",
                              "encoder": [16,24,32], "two_margin_heatmaps": True, "presence_head": True},
             "aggregation": read_json(SPEC)["aggregation"], "historical_inference": False})
    for stage in STAGES:
        _, _, _, parent, setup, frozen, _, _ = load_stage(root, stage)
        if set(setup["fit"]) & set(setup["validation"]):
            raise ValueError("Bridge data cross stage boundary")
        if stage == "fold-1" and set(setup["validation"]) != set(split["held"]):
            raise ValueError("Detector holdout differs from graph routing")
        pieces, hashes = [], {}
        for sid in setup["fit"]:
            path = root / plan["v154"] / "annotations" / f"{sid}.json"
            a = sealed(path)
            check(path.with_suffix(".npz"), a["arrays_sha256"])
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
                pairs = f["geometry_27"] * AXIS
            if len(pairs):
                pieces.append(np.median(pairs[:,0]-pairs.mean(1),axis=0))
                hashes[sid] = a["arrays_sha256"]
        receipt(out / "bridge" / f"{stage}.json", {"stage": stage, "held": setup["validation"],
                 "fit": setup["fit"], "offsets": frozen["offsets"], "fit_endpoint_offset": np.median(pieces,axis=0),
                 "fitting_extent": policy["fitting_extent_robot_mm"], "fitting_pair_receipts": hashes,
                 "midpoint_configuration": file_sha256(parent / "freeze.json"),
                 "protocol": file_sha256(PROTOCOL)})
    print("Sealed detector lineage and six fitting-only correspondence priors", flush=True)


def spatial_modes(pairs, lane, cfg):
    center = pairs.mean(1)
    p = cfg["aggregation"]
    close = (cdist(center[:, [0,2]], center[:,[0,2]]) <= p["axial_depth_radius_mm"]) & (
        abs(center[:, None, 1]-center[None,:,1]) <= p["lateral_radius_mm"])
    unused = np.ones(len(center), bool)
    modes = []
    while unused.any():
        eligible = [(int(len(np.unique(lane[r]))), int(r.sum()), -i, r)
                    for i in np.flatnonzero(unused) if (r := close[i] & unused).any()]
        n, size, _, picked = max(eligible, key=lambda r:r[:3])
        if size < p["minimum_detections"] or n < p["minimum_lanes"]:
            break
        modes.append({"indexes": np.flatnonzero(picked), "lanes": n, "frames": size,
                      "center": np.median(center[picked],axis=0)})
        unused[picked]=False
    return modes


def detector_observation(root, plan, sid, stage, fit, case):
    src = root / plan["detector"]
    split = sealed(src / "split.json")
    if sid not in split["held"]:
        return None, {"availability": "no detector-held prediction",
                      "scope": ("training" if sid in split["train"] else "calibration"
                                if sid in split["calibration"] else "outside pilot")}
    if stage != "fold-1" or sid not in fit["held"]:
        raise ValueError("Model C not eligible on this R2 route")
    frozen = sealed(src/"inference_freeze.json")
    check(src/"policy.json", frozen["policy_sha256"])
    integrated = sealed(src/"integration_freeze.json")
    check(src/"inference_freeze.json", integrated["inference_sha256"])
    path = src/"actor"/f"{sid}.json"
    check(path,integrated["cases"][sid])
    card = sealed(path)
    pub = src/"public"/f"{sid}.npz"
    public_seal = sealed(pub.with_suffix(".json"))
    check(pub, public_seal["sha256"])
    # Model C frame scores and coordinates are replayed. Images stay outside the graph.
    with np.load(pub, allow_pickle=False) as f:
        public = {k:f[k] for k in ("frame","lane","origin","basis")}
    rays_path = root / V3 / "supervision" / sid / "rays.npz"
    check(rays_path,case["files"]["rays.npz"])
    with np.load(rays_path,allow_pickle=False) as f:
        pose = {k:f[k] for k in ("frame","origin","basis","lane")}
    indices = np.searchsorted(pose["frame"],public["frame"])
    for k in ("frame","lane"):
        np.testing.assert_array_equal(pose[k][indices],public[k])
    for k in ("origin","basis"):
        np.testing.assert_allclose(pose[k][indices],public[k],rtol=0,atol=1e-6)
    pred = held_prediction(src, frozen, "C1", sid)
    np.testing.assert_array_equal(public["frame"],pred["frame"])
    cfg = read_json(SPEC)
    threshold = card["arms"]["C1"]["threshold"]
    result = aggregate_landmark(public,pred,threshold,cfg)
    old = card["arms"]["C1"]["measurement"]
    if result["reason"] != old["reason"]:
        raise ValueError("Frozen detector consensus did not reproduce")
    ids = np.asarray(result["accepted"],dtype=int)
    actual = None
    if "center_mm" in result:
        np.testing.assert_allclose(result["center_mm"],old["center_mm"],atol=1e-8)
        taken = np.asarray(result["cluster_frames"])
        points = projected({k:v[taken] for k,v in public.items()},pred["uv"][taken])*AXIS
        actual = structured(points,fit["fitting_extent"],fit["fit_endpoint_offset"],
                            lanes=public["lane"][taken],minimum_lanes=plan["minimum_observed_lanes"],
                            center=result["center_mm"]*AXIS)
    if len(ids):
        allpairs = projected({k:v[ids] for k,v in public.items()},pred["uv"][ids])*AXIS
        modes = spatial_modes(allpairs,public["lane"][ids],cfg)
    else:
        modes = []
        allpairs = np.empty((0,2,3))
    return actual, {
        "availability": result["reason"], "scope": "held", "frame_count": len(public["frame"]),
        "threshold": threshold, "accepted": [{"frame":public["frame"][i], "lane":public["lane"][i],
                  "score": pred["score"][i], "uv": pred["uv"][i], "peak": pred["concentration"][i],
                  "world": p} for i,p in zip(ids,allpairs,strict=True)],
        "modes": modes, "dispersion": result.get("dispersion_mm"),
        "lane_centers": result.get("lane_centers_mm",[]), "public_sha256": public_seal["sha256"],
        "prediction_seal": frozen["cases"]["C1"][sid], "a2_pose_sha256": case["files"]["rays.npz"], "final_center": actual["center"] if actual is not None else None}


def scene(root, plan, sid):
    folder = root / plan["v19"]
    v20_path = root / plan["v20"] / "actor" / f"{sid}.json"
    v20 = sealed(v20_path)
    path = folder / "actor" / f"{sid}.json"
    check(path,v20["input"]["v19_actor"])
    old = sealed(path)
    inventory = folder / "inventory" / f"{sid}.json"
    check(inventory,v20["input"]["inventory"])
    archive = sealed(inventory)
    entries = {h["identity"]:h for h in archive["maps"]}
    pool = {k:map_from(r) for k,r in entries.items()}
    pred_path = Path(old["input"]["prediction"])
    check(pred_path,v20["input"]["prediction"])
    pred = npz(pred_path)
    card = sealed(pred_path.with_name("actor.json"))
    check(pred_path,card["sha256"])
    nodes = {r["id"]:r for r in card["nodes"]}
    if old["ranks"]["F0"] != v20["ranks"]["S0"]:
        raise ValueError("Baseline candidate differs")
    baseline = v20["ranks"]["S0"][0]
    np.testing.assert_array_equal(pred["vertex_index"], np.arange(len(pred["xyz_mm"])))
    np.testing.assert_array_equal(pred["level"],point_labels(pred["membership"],pool[baseline]))
    for k,z in pool.items():
        if point_signature(pred["vertex_index"],point_labels(pred["membership"],z)) != entries[k]["point_sha256"]:
            raise ValueError(f"Wrong measured vertex indices for candidate {sid}/{k}")
    comparators = {"O0":baseline, "S2":old["ranks"]["S2"][0], "F4":old["ranks"]["F4"][0],
                   "S6":v20["ranks"]["S6"][0]}
    stage = v20["stage"] if v20["stage"] != "final" else v20["cohort"]
    scores = {k:r["score"] or 0. for k,r in entries.items()}
    return v20, pred, card, stage, pool, nodes, scores, comparators, file_sha256(v20_path)


def s1_associations(obs, anchors):
    if obs is None:
        return []
    return [{"hypothesis": k, "s1_delta_mm": np.asarray(a["anchor_xyz"])-obs["endpoints"][1],
             "boundary_uncertainty_mm": a.get("uncertainty_mm")} for k,a in enumerate(anchors) if a.get("valid")]


def run(root, out, plan, sid, v17, case):
    start = perf_counter()
    v20, _, card, stage, pool, nodes, scores, choices, stamp = scene(root, plan, sid)
    fit = sealed(out / "bridge" / f"{stage}.json")
    check(PROTOCOL,fit["protocol"])
    obs, detection = detector_observation(root,plan,sid,stage,fit,case)
    prior = parameter_source(root,v17,stage,"R2")[0]["prior"]
    limit = config()[2]["absolute_anchor_limit"]
    base = choices["O0"]
    legacy_ids, replay = legacy(pool,base,nodes,fit["offsets"],obs,plan["longitudinal_uncertainty_mm"],prior,limit,scores)
    choices.update({f"C1-{k}":v for k,v in legacy_ids.items()})
    terms = {}
    for mode in ("mid","two","local"):
        terms[mode] = candidate_evidence(pool,base,nodes,fit["offsets"],obs,mode,plan,v20,card_edges(card))
        choices[f"C1-{mode}"] = pick(terms[mode],base,plan)
    local = terms["local"]
    choices["C1-only"] = pick(local,base,plan,"C")
    choices["joint"] = pick(local,base,plan,"joint")
    choices["E5"] = pick(local,base,plan,"joint",guarded=True)
    reason = "all changed nodes have supported paths" if choices["E5"]!=base else (
        "no stable compatible candidate with reliable paths" if obs else detection["availability"])
    receipt(out / "actor" / f"{sid}.json", {"sid":sid,"cohort":v20["cohort"],"stage":stage,"choices":choices,
             "graph_counts":{"maps":len(pool),"nodes":len(nodes),"edges":len(card["edges"])},
             "detector":detection,"structured":obs,"s1_associations":s1_associations(obs,card["anchors"]),
             "landmark_scores":terms,"legacy":replay,"reason":reason,
             "v20_actor":stamp,"bridge":file_sha256(out/"bridge"/f"{stage}.json"),
             "protocol":file_sha256(PROTOCOL),"job":os.getenv("SLURM_JOB_ID"),"seconds":perf_counter()-start})
    print(sid,detection["availability"],choices,flush=True)


def card_edges(card):
    return [{"nodes":e,"probabilities":p} for e,p in zip(card["edges"],card["probabilities"]["learned"],strict=True)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("bridge","actor"))
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    cfg=read_json(PROTOCOL)
    _,v17,plan=inputs(args.root,V18)
    if args.action=="bridge":
        bridge(args.root,args.out,cfg)
    else:
        for sid in sorted(plan["cases"])[args.shard::args.workers]:
            run(args.root,args.out,cfg,sid,v17,plan["cases"][sid])
