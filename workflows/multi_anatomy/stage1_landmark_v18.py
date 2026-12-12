"""Audit frozen V17 candidates and measured absolute evidence before evaluation."""

import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v13_rules import positions, sacral_support
from .stage1_landmark_v132_rules import correction
from .stage1_landmark_v134a_rules import anchor_error, label_groups, level_centers
from .stage1_landmark_v134b_rules import features
from .stage1_landmark_v138_run import config
from .stage1_landmark_v150_oracle import l5_costs
from .stage1_landmark_v151 import load_stage
from .stage1_landmark_v162_decode import ordered
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v17_actor import context, fold_for
from .stage1_landmark_v17_data import V3, measured
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v18/protocol.json")
REPRESENTATIONS = ("R0", "R1", "R2", "R3")
EVIDENCE = ("S2", "Sacrum", "Sacrum-stable", "C1", "Geometry", "Combined")


def translations(labels):
    if labels:
        for offset in range(1-min(labels.values()), 6-max(labels.values())):
            yield offset, {i: level+offset for i, level in labels.items()}


def relative_key(labels):
    first = min(labels.values(), default=0)
    return tuple(sorted((i, level-first) for i, level in labels.items()))


def components(ids, edges):
    pending = {i: set() for i in ids}
    for i, j in edges:
        if i in pending and j in pending:
            pending[i].add(j)
            pending[j].add(i)
    groups = []
    while pending:
        stack = [min(pending)]
        group = []
        while stack:
            i = stack.pop()
            if i in pending:
                group.append(i)
                stack.extend(pending.pop(i))
        groups.append(sorted(group))
    return groups


def match(left, right, sizes, plan):
    common = left.keys() & right.keys()
    mass = sum(sizes[i] for i in common)
    total = max(sum(sizes[i] for i in left), sum(sizes[i] for i in right), 1)
    offsets = {right[i]-left[i] for i in common}
    if (mass/total < plan["minimum_common_support"]
            or len({left[i] for i in common}) < plan["minimum_common_levels"]
            or len(offsets) != 1 or next(iter(offsets)) == 0):
        return None
    return {"shift": offsets.pop(), "shared_fraction": mass/total, "common": sorted(common),
            "exact": left.keys() == right.keys()}


def map_from(candidate):
    return {int(i): int(l) for i, l in candidate["completed"].items()}


@lru_cache(maxsize=1)
def inputs(root, plan_path):
    protocol = read_json(plan_path)
    v17 = root/protocol["v17"]
    return protocol, v17, sealed(v17/"plan.json")


@lru_cache(maxsize=8)
def parameter_source(root, v17, stage, rep):
    setup, relation, _, solver, _, _ = context(root, stage)
    source = None
    if rep == "R3":
        source = v17/"adaptation"/"E5"/f"{stage if stage.startswith('fold-') else 'final'}.json"
        adapted = sealed(source)
        setup, relation = adapted["setup"], adapted["relation"]
    return setup, relation, solver, source


def actor_source(root, v17, plan, sid, rep):
    stage = fold_for(plan, sid)
    arm = {"R0": "E0", "R1": "E1", "R3": "E5"}.get(rep)
    if arm is None:
        arm = sealed(v17/"fitting"/f"{stage}.json")["selected"]
    folder = (root/V3 if rep in ("R0", "R1") else v17)/"pipeline"/arm/sid
    card = sealed(folder/"actor.json")
    check(folder/"prediction.npz", card["sha256"])
    return folder, card, arm


def anchor_view(a):
    return {k: a[k] for k in ("valid", "s", "interval", "uncertainty_mm", "source",
                              "confidence", "profiles_agreeing", "component_vertices",
                              "edge_vertices", "reason") if k in a}


def lane_anchors(x, pred, raw, mapping, prior, all_anchors):
    old, original, _, _ = config()
    p = pred["probability"].copy()
    p[pred["semantic"] == 4] = 0
    raw_base = sacral_support(x, p, original)
    lane = raw["lane"]
    views = {}
    for k in np.unique(lane):
        keep = np.unique(mapping[lane != k])
        omit = np.ones(len(x), bool)
        omit[keep] = False
        view = sacral_support(x, p, original, omit=omit)
        views[str(k)] = anchor_view(correction(view, prior["bias"], old))
    return {"raw": anchor_view(raw_base), "archived": [anchor_view(a) for a in all_anchors],
            "leave_lane_out": views, "raw_frames_per_lane": {
                str(k): int(len(np.unique(raw["frame"][lane == k]))) for k in np.unique(lane)}}


def c1_evidence(root, sid, stage, plan):
    from .stage1_transition_v152_data import SPEC
    from .stage1_transition_v152_evaluate import AXIS, held_prediction
    from .stage1_transition_v152_model import aggregate_landmark, load_case

    c1 = root/plan["c1"]
    split = sealed(c1/"split.json")
    if sid not in split["held"]:
        return {"reason": "no sealed held C1 prediction"}
    if stage != "fold-1" or sid in set(split["train"]+split["calibration"]):
        raise ValueError(f"{sid}: C1 lineage is incompatible")
    _,_,_,_,setup,stage_fit,_,_=load_stage(root,stage)
    if sorted(setup["fit"])!=sorted(split["fold_fit"]):
        raise ValueError("C1 fitting parent set differs from the outer split")
    policy = sealed(c1/"policy.json")
    frozen = sealed(c1/"inference_freeze.json")
    integration = sealed(c1/"integration_freeze.json")
    check(c1/"inference_freeze.json", integration["inference_sha256"])
    check(c1/"policy.json", frozen["policy_sha256"])
    path = c1/"actor"/f"{sid}.json"
    check(path, integration["cases"][sid])
    prior = sealed(path)["arms"]["C1"]["measurement"]
    pcard = sealed(c1/"predictions"/"held"/"C1"/f"{sid}.json")
    check(c1/"models"/"C1"/"checkpoint.pt", pcard["checkpoint_sha256"])
    assert pcard["checkpoint_sha256"] == policy["arms"]["C1"]["checkpoint_sha256"]
    check(SPEC, split["protocol_sha256"])
    public = load_case(c1, sid, False)
    pred = held_prediction(c1, frozen, "C1", sid)
    np.testing.assert_array_equal(public["frame"], pred["frame"])
    obs = aggregate_landmark(public, pred, policy["arms"]["C1"]["threshold"], read_json(SPEC))
    if obs["reason"] != prior["reason"]:
        raise ValueError("Archived C1 measurement reason did not reproduce")
    accepted = np.array(obs["accepted"], dtype=int)
    result = {"reason": obs["reason"], "prediction_sha256": pcard["sha256"],
              "public_sha256": pcard["public_sha256"],
              "checkpoint": pcard["checkpoint_sha256"], "threshold": policy["arms"]["C1"]["threshold"],
              "frames": len(pred["frame"]), "accepted": len(accepted),
              "confidence": [float(v) for v in pred["score"][accepted]],
              "accepted_frames": public["frame"][accepted].tolist(), "fit": split["fold_fit"],
              "train": split["train"], "calibration": split["calibration"]}
    if "center_mm" in obs:
        np.testing.assert_allclose(obs["center_mm"], prior["center_mm"], atol=1e-6)
        result.update(center=(obs["center_mm"]*AXIS).tolist(), extent=policy["fitting_extent_robot_mm"],
                      lane_centers=(obs["lane_centers_mm"]*AXIS).tolist(),
                      dispersion_mm=obs["dispersion_mm"].tolist(), offsets=stage_fit["offsets"],
                      cluster_frames=public["frame"][obs["cluster_frames"]].tolist())
    return result


def absolute_options(labels, nodes, anchors, prior, limit):
    rows = []
    for shift, shifted in translations(labels):
        first = max(shifted.values())
        center = level_centers(label_groups(shifted), nodes)[first]
        residuals = [abs(float(anchor_error(center, first, a, prior["prior"], prior)))
                     if a.get("valid") else None for a in anchors]
        passed = [i for i, v in enumerate(residuals) if v is not None and v <= limit]
        rows.append({"shift": shift, "labels": shifted, "residuals": residuals, "anchors": passed})
    return rows


def difference(left, right):
    return None if left is None or right is None else float(left-right)


def margins(left, right, record, c1, plan):
    a, b = record
    sacrum = [(p, q) for p, q in zip(a["anchors"], b["anchors"], strict=True) if p is not None and q is not None]
    lanes = [(p, q) for p, q in zip(a["lanes"], b["lanes"], strict=True) if p is not None and q is not None]
    ds = [q-p for p, q in sacrum]
    dl = [q-p for p, q in lanes]
    # Anti-symmetric conservative margin. Zero means plausible evidence on both sides.
    def robust(d):
        if not d:
            return None
        return min(d) if min(d)>0 else max(d) if max(d)<0 else 0.
    stable = robust(ds+dl) if len(dl)>=2 else None
    c1_deltas = []
    right_cost = []
    left_cost = []
    if "center" in c1:
        # Compare the same available families at every measured lane center and perturbation.
        for p, q in zip(a["c1"], b["c1"], strict=True):
            common = p.keys() & q.keys()
            if len(common)<2:
                c1_deltas = []
                break
            l, r = np.mean([p[k] for k in common]), np.mean([q[k] for k in common])
            c1_deltas.append(float(r-l))
            right_cost.append(float(r))
            left_cost.append(float(l))
    combined = None
    c1_margin = robust(c1_deltas)
    if stable is not None and c1_margin is not None:
        combined = robust([stable/plan["sacrum_standardized_margin"], c1_margin/plan["c1_standardized_margin"]])
    return {"S2": difference(left.get("score"),right.get("score")), "Sacrum": difference(
                -min(p for p,_ in sacrum), -min(q for _,q in sacrum)) if sacrum else None,
            "Sacrum-stable": stable, "C1": c1_margin, "Geometry": difference(a["geometry"], b["geometry"]),
            "Combined": combined, "arc": ds, "leave_lane_out": dl, "c1_scenario_margins": c1_deltas,
            "c1_left_max_cost": max(left_cost,default=None), "c1_right_max_cost": max(right_cost,default=None)}


def score_candidate(labels, nodes, anchors, view, prior, c1, geometry, plan):
    if not labels:
        return {"anchors": [None]*len(anchors), "lanes": [None]*len(view["leave_lane_out"]),
                "c1": [], "geometry": geometry}
    level = max(labels.values())
    center = level_centers(label_groups(labels), nodes)[level]
    def losses(items):
        return [abs(float(anchor_error(center, level, a, prior["prior"], prior)))
                if a.get("valid") else None for a in items]
    costs = []
    if "center" in c1:
        for point in (c1["center"], *c1["lane_centers"]):
            for shift in (-plan["c1_axial_uncertainty_mm"], 0, plan["c1_axial_uncertainty_mm"]):
                origin = np.asarray(point)+np.array([shift,0,0])
                cost, _ = l5_costs({"labels":labels}, nodes, origin, c1["extent"], c1["offsets"])
                costs.append(cost)
    return {"anchors": losses(anchors), "lanes": losses(view["leave_lane_out"].values()),
            "c1": costs, "geometry": geometry}


def relative_consistency(labels, edges, probabilities):
    scores = [row[labels[j]-labels[i]+4] for (i,j),row in zip(edges, probabilities, strict=True)
              if i in labels and j in labels]
    return float(np.mean(scores)) if scores else None


def audit(root, out, sid, protocol, v17, plan):
    stage = fold_for(plan,sid)
    role = plan["cases"][sid]["cohort"]
    if stage=="final":
        stage=role
    c1=c1_evidence(root,sid,stage,protocol)
    seen = {}
    for rep in REPRESENTATIONS:
        folder, card, arm = actor_source(root,v17,plan,sid,rep)
        pred=npz(folder/"prediction.npz")
        cloud=Path(card["reconstruction_dir"])
        if cloud not in seen:
            seen[cloud]=measured(cloud)
        raw,fused,mapping=seen[cloud]
        check(cloud/"actor.json",card["prediction_source_sha256"])
        np.testing.assert_array_equal(pred["xyz_mm"],fused["xyz_mm"])
        np.testing.assert_array_equal(pred["raw_to_fused"],mapping)
        np.testing.assert_array_equal(pred["vertex_index"],np.arange(len(fused["xyz_mm"])))
        np.testing.assert_array_equal(pred["level"],maps(pred,card["numbering"])[0])
        setup, _, _, source = parameter_source(root,v17,stage,rep)
        if source is not None:
            check(source,card["adaptation"])
        prior = setup["prior"]
        xyz=positions(pred["xyz_mm"],config()[1])
        view=lane_anchors(xyz,pred,raw,mapping,prior,card["anchors"])
        nodes={r["id"]:r for r in card["nodes"]}
        sizes=dict(Counter(pred["membership"].tolist()))
        candidates = card["inventory"]
        groups = {}
        compact=[]
        scores={}
        raw_rows=[p["raw"] for row in candidates for p in row["provenance"] if "raw" in p]
        starts={}
        for labels in raw_rows:
            level=max(labels.values(), default=0)
            for i in labels:
                if labels[i]==level:
                    starts.setdefault(i,set()).add(level)
        for row in candidates:
            key=row["identity"]
            labels=map_from(row)
            value=point_labels(pred["membership"],labels)
            if point_signature(pred["vertex_index"],value)!=row["point_sha256"]:
                raise ValueError(f"{sid} {rep} candidate {key} point digest")
            feature_vector = None
            feature_status = "unavailable archived raw feature identity"
            if row.get("evidence") and "score" in row:
                for p in row["provenance"]:
                    if not p.get("raw"):
                        continue
                    raw_labels=p["raw"]
                    first=max(raw_labels.values())
                    common=set().union(*(starts[i] for i in raw_labels if raw_labels[i]==first))
                    feature=features({"labels":raw_labels,"evidence":row["evidence"]},(len(common)-1)/4)
                    if np.isclose(np.dot(feature,setup["head"]["coefficients"]),row["score"],atol=1e-8,rtol=1e-8):
                        feature_vector=feature
                        feature_status="reconstructed vector reproduces sealed score"
                        break
            support=relative_key(labels)
            groups.setdefault(support,[]).append(key)
            geom=relative_consistency(labels,card["edges"],card["probabilities"]["learned"])
            scores[key]=score_candidate(labels,nodes,card["anchors"],view,prior,c1,geom,protocol)
            parts=components(labels,card["edges"])
            ordered_parts=[[(i,labels[i]-min(labels[k] for k in group)) for i in group] for group in parts]
            compact.append({**row,"features":feature_vector,"feature_status":feature_status,
                            "assigned":int((value>0).sum()),"unassigned":int((value==0).sum()),
                            "graph_consistency":geom,"decision":card["p2"].get(str(key)),
                            "track_order_admissible": ordered(ordered_parts,nodes,prior["prior"]["spacing"]),
                            "evidence_residuals":scores[key],"components":parts})
        by_id={c["identity"]:c for c in compact}
        pairs=[]
        for u,v in combinations(compact,2):
            i,j=u["identity"],v["identity"]
            pairspec=match(map_from(u),map_from(v),sizes,protocol)
            if pairspec:
                pairs.append({"left":i,"right":j,**pairspec,"margins":margins(
                    u,v,(scores[i],scores[j]),c1,protocol)})
        selected=card["selected_id"]
        chosen=map_from(by_id[selected])
        np.testing.assert_array_equal(pred["level"],point_labels(pred["membership"],chosen))
        limit=config()[2]["absolute_anchor_limit"]
        group_rows=[]
        for grouping,ids in groups.items():
            labels=dict(grouping)
            group_rows.append({"relative":labels,"components":components(labels,card["edges"]),
                               "candidates":ids,"translations":absolute_options(labels,nodes,card["anchors"],prior,limit)})
        receipt(out/"actor"/rep/f"{sid}.json",{
            "case":sid,"cohort":role,"representation":rep,"arm":arm,"folder":str(folder),
            "source_sha256":file_sha256(folder/"actor.json"),"protocol_sha256":file_sha256(PROTOCOL),
            "model_b":card["model_b"],"model_a":str(cloud),"selected":selected,
            "candidates":compact,"groups":group_rows,"pairs":pairs,"anchor":view,"c1":c1,
            "selected_translations":absolute_options(chosen,nodes,card["anchors"],prior,limit)})
    print("Audited",sid,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--shard",type=int,default=0)
    cli.add_argument("--shards",type=int,default=1)
    args=cli.parse_args()
    protocol,v17,plan=inputs(args.root,PROTOCOL)
    for sid in sorted(plan["cases"])[args.shard::args.shards]:
        audit(args.root,args.out,sid,protocol,v17,plan)


if __name__=="__main__":
    main()
