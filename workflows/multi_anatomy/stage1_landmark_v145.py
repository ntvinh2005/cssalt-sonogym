"""Audit measured replay stability without changing or fitting the numbering pipeline."""

import argparse
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, fusion_membership, sealed
from .stage1_landmark_v81_data import emit, json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v12_train import load_joint
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_evaluate import reference_domains
from .stage1_landmark_v134a_rules import common_score, key_of
from .stage1_landmark_v134b_rules import pool_features
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v138_graph import cohorts, items
from .stage1_landmark_v141 import directories
from .stage1_landmark_v142 import frozen_actor, labels_of
from .stage1_landmark_v144 import ArchiveBank, PILOT, VOXEL, reconstruct

CASES = {**PILOT, "D28": (*PILOT["D28"], "s1267", "s1373")}
ARCHIVE = "stage1-model-b-v14-3-v14-4-20261208"
FEATURE_RADIUS_MM = 15.


def observation_sets(bank, archived):
    full = sorted(bank.planned)
    stations = {"D3": full}
    pairs = []
    if archived:
        stations.update(D0=archived["initial"])
        for arm in ("D1", "D2"):
            stations[arm] = sorted(set(stations["D0"]) | set(archived[arm]))
        pairs.extend(("D0", a) for a in ("D1", "D2", "D3"))
    lanes = {}
    for i in full:
        lane = bank.planned[i]["lane"]
        lanes.setdefault(lane, []).append(i)
    viable = [v for v in lanes.values() if sum(bank.commands[i]["valid"] for i in v) >= 12]
    if not viable:
        raise ValueError("No archived lane contains twelve valid stations")
    lane = min(viable, key=lambda v: (abs(np.median([bank.planned[i]["nominal"][1] for i in v])), v[0]))
    lane = sorted(lane, key=lambda i: (bank.planned[i]["nominal"][0], i))
    segments = [lane[i:i+12] for i in range(len(lane)-11)]
    segment = min(enumerate(segments), key=lambda pair: (-sum(bank.commands[i]["valid"] for i in pair[1]),
                  abs(pair[0]+6-len(lane)/2)))[1]
    for name, removed in (("segment", segment), ("lane", lane)):
        omit, half = f"{name}_removed", f"{name}_half"
        stations[omit] = sorted(set(full)-set(removed))
        stations[half] = sorted(set(full)-set(removed[len(removed)//2:]))
        pairs.extend(((omit, half), (half, "D3"), ("D3", omit)))
    return stations, pairs


def comparable_voxels(raw_ids, mapping, full_map, count):
    parent = full_map[raw_ids]
    low = np.full(count, len(full_map), dtype=int)
    high = np.full(count, -1, dtype=int)
    np.minimum.at(low, mapping, parent)
    np.maximum.at(high, mapping, parent)
    if np.any(low != high) or len(np.unique(low)) != count:
        raise ValueError("Replay vertices do not identify unique comparable full-archive voxels")
    return low


def region_card(region):
    return {k: v for k, v in region.items() if k != "vertices"} | {
        "support_vertices": len(region.get("vertices", [])) if "vertices" in region else region.get("points")}


def snapshot(folder, arm, product, trace, ids, observed, stations, parent, elapsed, setup):
    cloud, pred, membership, n, result, pool, evidence, corrected = product
    path = folder/"actor"/f"{arm}.npz"
    payload = dict(xyz_mm=cloud["xyz_mm"], level=maps(pred, result)[0], semantic=pred["semantic"],
                   probability=pred["probability"], embedding=pred["embedding"], vertex_index=pred["vertex_index"],
                   membership=pred["membership"], raw_index=ids, raw_to_fused=membership,
                   frame=cloud["frame"], lane=cloud["lane"], archive_voxel=parent)
    stamp = emit(path, **payload)
    coeff = np.array(setup["head"]["coefficients"])
    candidates = [{**{k: h[k] for k in ("labels", "completed", "score", "features", "anchor_index")},
                   "contributions": (coeff*np.asarray(h["features"])).tolist()}
                  for h in pool]
    ambiguous = [(h, ev) for h, ev in evidence if ev["shared_support"] >= .6 and ev["groups"] >= 2
                 and ev["shift"] and ev["relative_agreement"] >= .75 and ev["dominant_fraction"] >= .8]
    relative_disagreement = [1.-ev["relative_agreement"] for _, ev in evidence if ev["shared_support"] >= .6]
    raw = trace["raw_anchor"]
    result_anchor = result["anchor"]
    raw_lane = np.unique(cloud["lane"][np.asarray(raw.get("vertices", []), dtype=int)]).tolist()
    relative = trace["relative_alignments"]
    card = dict(sha256=stamp, stations=stations, valid_stations=sorted(observed), contacts=observed,
                model_seconds=elapsed, anchor=result_anchor, raw_anchor={**region_card(raw), "lanes": raw_lane},
                regions=[region_card(r) for r in trace["regions"]], corrected=corrected,
                selected_anchor=trace["selected_anchor"], selected_raw=trace["selected_raw"],
                emitted=labels_of(result), first_level=result["first_level"], clusters=result["clusters"],
                descriptors=n.rows, tracks=n.tracks, relative_alignments=relative, candidates=candidates,
                coefficients=setup["head"]["coefficients"], feature_names=setup["head"]["features"],
                indicator={"anchor_spread_mm": float(np.ptp([a["s"] for a in corrected if a["valid"]]))
                           if any(a["valid"] for a in corrected) else None,
                           "rank_margin": pool[0]["score"]-pool[1]["score"] if len(pool)>1 else None,
                           "absolute_competitors": len(ambiguous),
                           "max_relative_disagreement": max(relative_disagreement, default=0.)})
    receipt(path.with_suffix(".json"), card)
    return payload, card


def difference(a, b):
    if a.shape != b.shape:
        return {"same_shape": False, "exact": False, "source_shape": a.shape, "replay_shape": b.shape}
    delta = np.abs(a.astype(float)-b.astype(float))
    return {"same_shape": True, "exact": bool(np.array_equal(a, b)), "different_elements": int(np.count_nonzero(delta)),
            "max_abs": float(delta.max(initial=0.))}


def compare_archive(folder, arms):
    output = {}
    for arm, (data, card) in arms.items():
        path = folder/"actor"/f"{arm}.npz"
        old = sealed(path.with_suffix(".json"))
        check(path, old["sha256"])
        output[arm] = {k: difference(v, data[k]) for k, v in npz(path).items()}
        output[arm]["anchor_exact"] = json_value(card["anchor"]) == old["anchor"]
        output[arm]["archive_sha256"] = old["sha256"]
    return output


def compare_full(root, source, role, fold, sid, data, card):
    g = source/"graph"/sid
    archived = g/"prediction.npz"
    check(archived, sealed(g/"actor.json")["prediction_sha256"])
    output = {k: difference(v, data[k]) for k, v in npz(archived).items() if k in data}
    folder = root/"stage1-model-b-v14-2-20261208"/(f"fold-{fold}" if role == "D28" else role)
    frozen = frozen_actor(folder, sealed(folder/"actor_freeze.json"), sid)
    old = frozen["pool"]
    now = card["candidates"]
    maps_of = lambda pool, field: [key_of({"labels": h[field]}) for h in pool]
    output["archived_pool_size"] = len(old)
    output["replay_pool_size"] = len(now)
    for field in ("labels", "completed"):
        left, right = maps_of(old, field), maps_of(now, field)
        output[field] = {"ordered_exact": left == right, "archive_only": len(set(left)-set(right)),
                         "replay_only": len(set(right)-set(left))}
    if output["labels"]["ordered_exact"]:
        for field in ("score", "features"):
            output[field] = difference(np.asarray([h[field] for h in old]), np.asarray([h[field] for h in now]))
    output["emitted_exact"] = labels_of(frozen["arms"]["B0"]["numbering"]) == card["emitted"]
    output["prediction_sha256"] = file_sha256(archived)
    output["a1_pool_sha256"] = file_sha256(folder/"actor"/f"{sid}.json")
    return output


def values(x):
    return [float(v) for v in np.quantile(x, [.5, .9, 1.])] if len(x) else None


def cluster_changes(a, b, left, right, old, new):
    source, dest = a["membership"][left], b["membership"][right]
    a_ids, a_at = np.unique(source, return_inverse=True)
    b_ids, b_at = np.unique(dest, return_inverse=True)
    overlap = np.zeros((len(a_ids), len(b_ids)), dtype=int)
    np.add.at(overlap, (a_at, b_at), 1)
    weights = overlap[np.ix_(a_ids >= 0, b_ids >= 0)]
    src, dst = a_ids[a_ids >= 0], b_ids[b_ids >= 0]
    source_size, dest_size = overlap.sum(1)[a_ids >= 0], overlap.sum(0)[b_ids >= 0]
    split_edges = (weights >= 4) & (weights >= .1*source_size[:, None])
    merge_edges = (weights >= 4) & (weights >= .1*dest_size[None, :])
    # Match by shared voxels, with comparable support on both sides.
    strong = split_edges & merge_edges
    si, di = linear_sum_assignment(-np.where(strong, weights, 0))
    rows = {int(r["id"]): r for r in old["descriptors"]}
    after = {int(r["id"]): r for r in new["descriptors"]}
    matches = []
    for i, j in zip(si, di, strict=True):
        if not strong[i, j]:
            continue
        s, t = int(src[i]), int(dst[j])
        x, y = rows[s], after[t]
        matches.append({"before": s, "after": t, "support": int(weights[i, j]),
                        "shared_coverage": [weights[i, j]/source_size[i], weights[i, j]/dest_size[j]],
                        "sizes": [x["point_count"], y["point_count"]],
                        "center_shift_mm": float(np.linalg.norm(np.array(x["median"])-y["median"])),
                        "extent_mm": [(np.array(r["quantiles"])[4]-np.array(r["quantiles"])[0]).tolist() for r in (x,y)],
                        "tracks": [x["track"], y["track"]]})
    old_abs, new_abs = old["selected_raw"], new["selected_raw"]
    ordered_pairs = [(m["before"], m["after"]) for m in matches
                     if m["before"] in old_abs and m["after"] in new_abs]
    same_before = {(i,j) for i,j in combinations(range(len(ordered_pairs)),2)
                   if old_abs[ordered_pairs[i][0]] == old_abs[ordered_pairs[j][0]]}
    same_after = {(i,j) for i,j in combinations(range(len(ordered_pairs)),2)
                  if new_abs[ordered_pairs[i][1]] == new_abs[ordered_pairs[j][1]]}
    order_changes = sum(np.sign(rows[i]["s_common"]-rows[j]["s_common"]) !=
                        np.sign(after[k]["s_common"]-after[l]["s_common"])
                        for (i,k),(j,l) in combinations([(m["before"], m["after"]) for m in matches],2)
                        if rows[i]["track"] == rows[j]["track"] == after[k]["track"] == after[l]["track"])
    def slots(card):
        return {cid: (track, int(p["slot"])) for track, t in card["tracks"].items()
                for p in t["positions"] for cid in p["members"]}
    at, bt = slots(old), slots(new)
    represented = [(m["before"], m["after"]) for m in matches
                   if m["before"] in at and m["after"] in bt]
    slot_gap_changes = sum(at[i][1]-at[j][1] != bt[k][1]-bt[l][1] for (i,k),(j,l) in combinations(represented,2)
                           if at[i][0] == at[j][0] == bt[k][0] == bt[l][0])
    return {"split_ids": src[split_edges.sum(1)>1], "merged_ids": dst[merge_edges.sum(0)>1],
            "source_shared_clusters": len(src), "dest_shared_clusters": len(dst),
            "lost_shared_clusters": src[(split_edges.sum(1)==0) & (source_size>=4)],
            "track_changes": sum(m["tracks"][0]!=m["tracks"][1] for m in matches),
            "track_order_inversions": order_changes, "track_slot_gap_changes": slot_gap_changes,
            "matches": matches, "matched_and_numbered": len(ordered_pairs),
            "changed_same_group_pairs": len(same_before^same_after),
            "same_group_jaccard": len(same_before&same_after)/len(same_before|same_after) if same_before|same_after else None,
            "matched_cluster_level_deltas": [new_abs[j]-old_abs[i] for i,j in ordered_pairs]}


def stage_change(folder, first, second, arms, raw_xyz):
    a, x = arms[first]
    b, y = arms[second]
    shared, ai, bi = np.intersect1d(a["raw_index"], b["raw_index"], return_indices=True)
    ka, kb = a["raw_to_fused"][ai], b["raw_to_fused"][bi]
    voxels, matched = np.unique(a["archive_voxel"][ka], return_index=True)
    left, right = ka[matched], kb[matched]
    np.testing.assert_array_equal(a["archive_voxel"][left], b["archive_voxel"][right])
    added = np.setdiff1d(b["raw_index"], a["raw_index"], assume_unique=True)
    removed = np.setdiff1d(a["raw_index"], b["raw_index"], assume_unique=True)
    different = np.concatenate((added, removed))
    displacement = np.linalg.norm(a["xyz_mm"][left]-b["xyz_mm"][right], axis=1)
    distance = cKDTree(raw_xyz[different]).query(a["xyz_mm"][left])[0] if len(different) else np.full(len(left),np.inf)
    sem_a, sem_b = a["semantic"][left], b["semantic"][right]
    p_a, p_b = a["probability"][left], b["probability"][right]
    p_delta = np.abs(p_b-p_a).sum(axis=1)
    stable_xyz = displacement == 0
    far = stable_xyz & (distance > FEATURE_RADIUS_MM)
    confusion = np.zeros((5,5), dtype=int)
    np.add.at(confusion, (sem_a,sem_b), 1)
    key = f"{first}_to_{second}"
    stamp = emit(folder/"actor"/f"{key}.npz", stable_raw_id=shared, before_vertex=ka, after_vertex=kb,
                 before_level=a["level"][ka], after_level=b["level"][kb], comparable_archive_voxels=voxels,
                 added_raw_id=added, removed_raw_id=removed)
    return {"correspondence_sha256": stamp,
            "geometry": {"shared_raw": len(shared), "shared_voxels": len(voxels), "added_raw": len(added),
                         "removed_raw": len(removed), "added_vertices": len(b["xyz_mm"])-len(voxels),
                         "removed_vertices": len(a["xyz_mm"])-len(voxels), "moved_shared_voxels": int(np.sum(~stable_xyz)),
                         "shared_voxel_displacement_mm": values(displacement),
                         "centroid_shift_mm": (b["xyz_mm"].mean(0,dtype=float)-a["xyz_mm"].mean(0,dtype=float)).tolist(),
                         "added_bounds_mm": [raw_xyz[added].min(0),raw_xyz[added].max(0)] if len(added) else None,
                         "added_valid_frames": len(set(y["valid_stations"])-set(x["valid_stations"])),
                         "removed_valid_frames": len(set(x["valid_stations"])-set(y["valid_stations"]))},
            "semantic": {"class_transitions": confusion, "changed_classes": int(np.sum(sem_a!=sem_b)),
                         "probability_l1": values(p_delta), "sacrum_probability_delta": values(np.abs(p_b[:,3]-p_a[:,3])),
                         "unmoved_far_voxels": int(far.sum()), "far_class_changes": int(np.sum((sem_a!=sem_b)&far)),
                         "far_probability_l1": values(p_delta[far]),
                         "embedding_norm_delta": values(np.linalg.norm(b["embedding"][right]-a["embedding"][left],axis=1))},
            "clusters_and_groups": cluster_changes(a,b,left,right,x,y),
            "labels_changed_comparable": int(np.sum(a["level"][left]!=b["level"][right])),
            "anchor_change_mm": y["anchor"]["s"]-x["anchor"]["s"]
                                if x["anchor"]["valid"] and y["anchor"]["valid"] else None}


def counts(expected, actual, valid):
    return {"qualified": int(valid.sum()), "correct": int(np.sum(valid & (expected==actual))),
            "assigned": int(np.sum(valid & (actual>0)))}


def score_snapshot(data, card, truth, q, full_map, original):
    parent = data["archive_voxel"]
    vertices= data["raw_to_fused"]
    ids = data["raw_index"]
    available = parent[vertices]
    actual = data["level"]
    original_raw = np.isin(ids,original)
    support = q[parent]
    values_raw = q[available]
    raw_truth = truth[available]
    result = {"unique": counts(truth[parent],actual,support),
              "raw": counts(raw_truth,actual[vertices],values_raw),
              "initial": counts(raw_truth,actual[vertices],values_raw & original_raw),
              "new": counts(raw_truth,actual[vertices],values_raw & ~original_raw)}
    utility = []
    unique_table = np.zeros((data["membership"].max(initial=-1)+2,6), dtype=int)
    np.add.at(unique_table, (data["membership"][support]+1,truth[parent][support]),1)
    raw_table = np.zeros_like(unique_table)
    np.add.at(raw_table,(data["membership"][vertices[values_raw]]+1,raw_truth[values_raw]),1)
    for h in card["candidates"]:
        row = {}
        for domain, table in (("unique", unique_table), ("raw", raw_table)):
            for kind in ("labels","completed"):
                row[f"{domain}_{kind}"] = int(sum(table[int(i)+1,v] for i,v in h[kind].items()))
        utility.append(row)
    result["candidates"] = utility
    result["oracle"] = {k: max((r[k] for r in utility),default=0)
                        for k in ("unique_labels","unique_completed","raw_labels","raw_completed")}
    result["perfect_unique"] = int(unique_table[1:].max(axis=1).sum())
    result["selected_rank"] = next((i+1 for i,h in enumerate(card["candidates"])
                                    if key_of(h)==key_of({"labels":card["selected_raw"]})),None)
    return result


def score_change(a,b,truth,q,full_map):
    ids, ai, bi = np.intersect1d(a["raw_index"],b["raw_index"],return_indices=True)
    parent = full_map[ids]
    def delta(at, bt, keep):
        qualified, expected = q[parent[keep]], truth[parent[keep]]
        aa, bb = a["level"][at[keep]], b["level"][bt[keep]]
        was, now = qualified & (aa==expected), qualified & (bb==expected)
        both = qualified & (aa>0) & (bb>0)
        hist = lambda v: dict(zip(*[u.tolist() for u in np.unique(v,return_counts=True)]))
        return {"before": counts(expected,aa,qualified), "after": counts(expected,bb,qualified),
                "preserved": int(np.sum(was&now)), "damaged": int(np.sum(was&~now)), "gained": int(np.sum(~was&now)),
                "assigned_changes":hist(bb[both]-aa[both]), "damaged_assigned_changes":hist(bb[both&was]-aa[both&was])}
    ka,kb = a["raw_to_fused"][ai],b["raw_to_fused"][bi]
    return {"raw":delta(ka,kb,np.arange(len(ids))),
            "unique":delta(ka,kb,np.unique(parent,return_index=True)[1])}


def fixed_anchor_test(product, anchor, setup):
    """Rescore the already admitted updated maps; retain completed maps and all other evidence."""
    _,_,_,n,numbering,pool,*_ = product
    if not (anchor["valid"] and numbering["anchor"]["valid"] and pool):
        return {"valid":False}
    def ranked(edge):
        candidates = []
        for h in pool:
            _, evidence = common_score(h,n.by_id,n.tracks,edge,n.prior,n.cfg,n.priors,n.extent)
            candidates.append({**h,"evidence":evidence})
        return raw_order(pool_features(candidates),setup["head"])
    return {"valid":True, "pool_size":len(pool),
            "before_edge_mm": anchor["s"], "after_edge_mm": numbering["anchor"]["s"],
            "old_edge_ranked":ranked(anchor), "new_edge_ranked":ranked(numbering["anchor"])}


def audit(root,out,role,sid):
    if sid not in CASES[role]:
        raise ValueError("Anatomy outside V14.5 pilot")
    folder = out/"cases"/sid
    if (folder/"evaluation.sha256").exists():
        sealed(folder/"evaluation.json")
        return
    torch.set_num_threads(1)
    archive, inv, groups = cohorts(root)
    if sid not in groups[role]:
        raise ValueError("Pilot anatomy does not have the approved archive role")
    _,row,_,_,args = next(items(root,archive,role,[sid]))
    bank = ArchiveBank(row)
    full_map = fusion_membership(bank.raw,bank.full,VOXEL)
    fold = next((i for i,v in enumerate(inv["folds"]) if sid in v["validation"]),None)
    source, path, _ = directories(root,role,fold)
    configuration = path/"S2/configuration.json"
    setup = sealed(configuration)
    base = root/ARCHIVE
    if sealed(base/"development.json")["selected"] != "C0":
        raise ValueError("Replay source did not freeze A1")
    old_path = base/"replay"/sid
    archived = sealed(old_path/"request.json") if sid in PILOT[role] else None
    stations, pairs = observation_sets(bank,archived)
    if role != "D28":
        stations = {a: ids for a,ids in stations.items() if a in ("D0","D1","D2","D3")}
        pairs = [(a,b) for a,b in pairs if a in stations and b in stations]
    model_path = root/"stage1-model-b-v13-9-20261208/models/J-Long/J1/checkpoint.pt"
    model = load_joint(model_path, torch.device("cpu"))
    arms, computed = {}, {}
    counterfactual = None
    for arm, requested in stations.items():
        key = tuple(requested)
        if key not in computed:
            raw, ids, poses = bank.reveal(requested)
            trace = {}
            started = perf_counter()
            product = reconstruct(raw,model,args[3],setup,"C0",None,trace=trace)
            elapsed = perf_counter()-started
            computed[key] = (product,trace,ids,poses,elapsed)
        product,trace,ids,poses,elapsed = computed[key]
        parent = comparable_voxels(ids,product[2],full_map,len(product[0]["xyz_mm"]))
        arms[arm] = snapshot(folder,arm,product,trace,ids,poses,requested,parent,elapsed,setup)
        if sid == "s0703" and arm == "D2":
            counterfactual = fixed_anchor_test(product,arms["D0"][1]["anchor"],setup)
        print(sid,arm,"vertices",len(parent),"candidates",len(product[5]),flush=True)
    for product,*_ in computed.values():
        product[3].clear()
    array_audit = compare_archive(old_path,{a:arms[a] for a in ("D0","D1","D2","D3")}) if archived else {}
    full_audit = compare_full(root,source,role,fold,sid,*arms["D3"])
    transitions = {f"{a}_to_{b}":stage_change(folder,a,b,arms,bank.raw["xyz_mm"]) for a,b in pairs}
    receipt(folder/"actor/freeze.json",{"case":sid,"role":role,"fold":fold,"configuration_sha256":file_sha256(configuration),
            "checkpoint_sha256":file_sha256(model_path),"source_cloud_sha256":row["cloud_sha256"],
            "request_sha256": file_sha256(old_path/"request.json") if archived else None,
            "snapshot_hashes":{a:file_sha256(folder/"actor"/f"{a}.json") for a in arms},
            "transitions":transitions,"archive_check":array_audit,"full_check":full_audit,
            "fixed_edge_test":counterfactual})
    # The entire actor replay, matches, and diagnostic rescoring are sealed before references open.
    ref = reference_data(args)
    truth = ref["owner"]
    q = reference_domains(ref)["target_semantic"]
    original = arms["D0" if archived else "D3"][0]["raw_index"]
    scores = {}
    for arm,(data,card) in arms.items():
        parent = data["archive_voxel"]
        index=data["raw_index"]
        stamp=emit(folder/"evaluator"/f"{arm}.npz",reference_level=np.where(q[parent],truth[parent],0),
                   qualified=q[parent],raw_id=index,raw_reference=truth[full_map[index]],raw_qualified=q[full_map[index]])
        scores[arm]={"reference_arrays_sha256":stamp,**score_snapshot(data,card,truth,q,full_map,original)}
    if archived:
        previous=sealed(old_path/"evaluation.json")
        for arm,old in previous["arms"].items():
            for region in ("initial","new","all"):
                if old[region] != scores[arm]["raw" if region=="all" else region]:
                    raise ValueError(f"Archived evaluation discrepancy on {sid}/{arm}/{region}")
            before = npz(old_path/"evaluator"/f"{arm}.npz")
            index = arms[arm][0]["raw_index"]
            np.testing.assert_array_equal(before["stable_raw_indices"],index)
            np.testing.assert_array_equal(before["qualified"],q[full_map[index]])
            np.testing.assert_array_equal(before["raw_reference"],truth[full_map[index]])
    fixed_scores = {}
    if counterfactual and counterfactual["valid"]:
        base_score = scores["D2"]["candidates"]
        utility = {key_of(h):v for h,v in zip(arms["D2"][1]["candidates"],base_score,strict=True)}
        for k in ("old_edge_ranked","new_edge_ranked"):
            winner = counterfactual[k][0]
            fixed_scores[k] = {"candidate":winner["labels"],"score":winner["score"],"utility":utility[key_of(winner)]}
    receipt(folder/"evaluation.json",{"actor_freeze_sha256":file_sha256(folder/"actor/freeze.json"),
            "scores":scores,"comparisons":{f"{a}_to_{b}":score_change(arms[a][0],arms[b][0],truth,q,full_map)
                                            for a,b in pairs},"fixed_edge_test":fixed_scores})
    print(sid,"complete", {a:(r["initial"]["correct"],r["unique"]["correct"]) for a,r in scores.items()},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("role",choices=tuple(CASES))
    p.add_argument("anatomy")
    args=p.parse_args()
    audit(args.root,args.out,args.role,args.anatomy)
