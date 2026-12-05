"""Build measured-index instance targets from qualified same-ray ownership."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_v5_data import PROTOCOL as V5, ray_indices
from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v51_data import native_inputs, projected_owner
from .stage1_multilane_clouds import read_cloud, voxel_indices

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v6/protocol.json")
LUMBAR = tuple(range(27, 32))


def fusion_membership(raw, fused, voxel_mm):
    keys = np.rec.fromarrays(voxel_indices(fused["xyz_mm"], voxel_mm).T)
    queries = np.rec.fromarrays(voxel_indices(raw["xyz_mm"], voxel_mm).T)
    order = np.argsort(keys)
    ix = order[np.searchsorted(keys[order], queries).clip(0, len(order)-1)]
    if not np.all(keys[ix] == queries) or not np.array_equal(np.bincount(ix, minlength=len(keys)), fused["observations"]):
        raise ValueError("Raw returns do not reproduce fusion membership")
    return ix


def unanimous_owner(raw_owner, fused_owner, membership):
    """Require the representative and all valid returns to agree on bone ownership."""
    yes = raw_owner > 0
    lo = np.full(len(fused_owner), 256, dtype=int)
    hi = np.full(len(fused_owner), 0, dtype=int)
    np.minimum.at(lo, membership[yes], raw_owner[yes])
    np.maximum.at(hi, membership[yes], raw_owner[yes])
    conflict = (hi > 0) & ((lo != hi) | ((fused_owner > 0) & (fused_owner != hi)))
    return np.where(~conflict & (fused_owner == hi), fused_owner, 0), conflict


def sealed(path):
    validate_seal(path)
    return read_json(path)


def check(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Changed source: {path}")
    return digest


def verify_lineage(source, v5, v51, cfg):
    inventory, semantic, ancestry = (sealed(p) for p in (v5/"inventory.json", v51/"dataset.json", source/"model_a_dependencies.json"))
    part = cfg["partition"]
    if any(part != p for p in (inventory["partition"], semantic["partition"], ancestry["model_b_partition"])):
        raise ValueError("Anatomy partitions changed")
    check(source/"model_a_dependencies.json", inventory["model_a_dependencies_sha256"])
    if set(inventory["sessions"]) != set(ancestry["sessions"]) or set(inventory["sessions"]) != set(semantic["sessions"]):
        raise ValueError("Session set changed")
    checkpoints = {}
    for key in ("R2-61", "E1-61"):
        model = v51/"models"/key
        meta = sealed(model/"frozen.json")
        if set(meta["roles"]["fitting"]) != set(part["training"]) or meta["roles"]["calibration"] != part["calibration"]:
            raise ValueError(f"Changed semantic checkpoint dependencies: {key}")
        checkpoints[key] = check(model/"checkpoint.pt", meta["checkpoint_sha256"])
        check(v5/"inventory.json", meta["original_inventory_sha256"])
        if meta["revised_dataset_sha256"]:
            check(v51/"dataset.json", meta["revised_dataset_sha256"])
    for sid, e in inventory["sessions"].items():
        a = ancestry["sessions"][sid]
        expected = set(part["training"]) - {e["anatomy"]}
        f = a["fitting_selection_and_calibration"]
        if a["anatomy"] != e["anatomy"] or e["anatomy"] not in part[e["role"]] or any(set(x) != expected for x in f.values()):
            raise ValueError(f"Changed Model A dependencies: {sid}")
        manifest = Path(a["checkpoint_manifest"])
        m = sealed(manifest)
        check(manifest.with_name("checkpoint.pt"), a["checkpoint_sha256"])
        if m["checkpoint_sha256"] != a["checkpoint_sha256"]:
            raise ValueError(f"Changed Model A checkpoint receipt: {sid}")
    return inventory, semantic, ancestry, checkpoints


def load_session(source, v5, v51, prior, sid, inv, sem, ancestry, cfg):
    row, revised = inv["sessions"][sid], sem["sessions"][sid]
    anatomy = row["anatomy"]
    actor = source/"actor"/sid
    receipt = read_json(actor/"actor.json")
    check(actor/"actor.json", ancestry["sessions"][sid]["actor_sha256"])
    check(actor/"A_fused.npz", row["cloud_sha256"])
    check(actor/"A_raw.npz", receipt["files"]["A_raw.npz"])
    r2case = prior/"matched"/"clouds"/sid/"evaluator"
    for name, digest in inv["anatomies"][anatomy]["assets"].items():
        check(Path(name), digest)
    check(v5/"labels"/f"{sid}.npz", row["labels_sha256"])
    check(v51/"labels"/f"{sid}.npz", revised["labels_sha256"])
    raw, fused = (read_cloud(actor/f"A_{k}.npz") for k in ("raw", "fused"))
    r2 = read_cloud(r2case/"R2_raw.npz")
    anatomy_row = {**inv["anatomies"][anatomy], "case": anatomy}
    _, sim, seg, vol, sub, ext, rot, offset = native_inputs(source, anatomy_row, read_json(r2case/"metrics.json"))
    xyz = fused["xyz_mm"]
    owner, level, _, exterior = projected_owner(r2["xyz_mm"], rot, offset, sim, vol, seg, sub, ext)
    public = Path(ancestry["sessions"][sid]["inference_public"])
    check(public/"frames.jsonl", receipt["public_frames_sha256"])
    with np.load(public.parent/"privileged/raw_labels.npz", allow_pickle=False) as archive:
        actual = archive["raw_labels"][r2["frame"], r2["pixel_row"], r2["pixel_col"]]
    if not np.array_equal(actual, r2["level"]):
        raise ValueError(f"Archived first interface inconsistent with R2: {sid}")
    valid = exterior & (level == actual) & np.isin(level, (25, 26, *LUMBAR))
    with np.load(v5/"labels"/f"{sid}.npz", allow_pickle=False) as z, np.load(v51/"labels"/f"{sid}.npz", allow_pickle=False) as y:
        qualified = {}
        matched = {}
        for kind, cloud in (("raw", raw), ("fused", fused)):
            i = ray_indices(cloud, r2, V5CFG["max_same_ray_depth_rows"], V5CFG["max_same_ray_distance_mm"])
            if not np.array_equal(i, z[f"{kind}_r2_index"]):
                raise ValueError(f"Qualified-ray ordering changed: {sid}/{kind}")
            j = i.clip(0)
            keep = (i >= 0) & valid[j] & (z[f"{kind}_surface_distance_mm"] <= V5CFG["max_surface_distance_mm"])
            known = keep & (z[f"{kind}_quality"] != 4)
            qualified[kind] = np.where(known, level[j], 0)
            matched[kind] = np.where(keep, level[j], 0)
        index = fusion_membership(raw, fused, V5CFG["voxel_mm"])
        owned, conflict = unanimous_owner(matched["raw"], qualified["fused"], index)
        near_other = np.zeros(len(xyz), bool)
        for code in (25, 26, *LUMBAR):
            i = np.flatnonzero(owned == code)
            alternate = r2["xyz_mm"][valid & (level != code)]
            if len(i) and len(alternate):
                near_other[i] = cKDTree(alternate).query(xyz[i])[0] <= cfg["instance_boundary_mm"]
        owned[near_other] = 0
        semantic_labels = y["fused_revised"]
        old_left_right = y["fused_side"]
        native = y["fused_native"]
        lv_by_rep = z["fused_level"]
        r2id = z["fused_r2_index"]
        distance = z["fused_surface_distance_mm"]
        cap = y["fused_reviewed_part"]
        coarse = y["fused_coarse"]
        boundary = (z["fused_quality"] == 3) | near_other
    # Labels are positive only for anonymous lumbar instances, -2 marks verified sacral cortex.
    yinst = np.full(len(owned), -1, np.int16)
    yinst[owned == 25] = -2
    yinst[owned == 26] = -3
    # Deliberately permute the evaluator's level codes; no level identity is a class target.
    permutation = np.random.default_rng(1771 + sum(ord(c) for c in anatomy)).permutation(len(LUMBAR))
    for code, inst in zip(LUMBAR, permutation):
        yinst[owned == code] = inst
    q = np.isin(matched["raw"], LUMBAR) & (matched["raw"] == owned[index])
    insts = []
    for k in np.unique(yinst[yinst >= 0]):
        ii = np.flatnonzero(yinst == k)
        use = q & (yinst[index] == k)
        extent = np.ptp(xyz[ii], axis=0)
        groups = clusters(xyz, ii, cfg["component_radius_mm"], 1)
        frames = len(np.unique(raw["frame"][use]))
        limits = cfg["gate"]
        qualifies = len(ii) >= limits["points"] and frames >= limits["frames"] and extent.max() >= limits["extent_mm"]
        insts.append({"instance": int(k), "offline_level": int(owned[ii[0]]), "points": len(ii),
                      "raw_returns": int(use.sum()), "frames": frames, "lanes": len(np.unique(raw["lane"][use])),
                      "extent_robot_base_mm": extent.tolist(),
                      "bbox_robot_base_mm": [xyz[ii].min(0).tolist(), xyz[ii].max(0).tolist()],
                      "semantic_counts_unknown_first": np.bincount(semantic_labels[ii]+1, minlength=6).tolist(),
                      "side_counts_unknown_left_right_mid": np.bincount(old_left_right[ii]+1, minlength=4).tolist(),
                      "components_mm4": sorted([len(g) for g in groups], reverse=True), "qualifies": bool(qualifies)})
    adjacent = []
    for a in insts:
        for b in insts:
            if b["offline_level"] == a["offline_level"] + 1:
                pa, pb = [xyz[yinst == q["instance"]] for q in (a, b)]
                ds = cKDTree(pa).query(pb)[0]
                adjacent.append({"levels": [a["offline_level"], b["offline_level"]], "minimum_mm": float(ds.min()),
                                 "closest_p10_mm": float(np.percentile(ds, 10))})
    arrays = dict(instance=yinst, owner_level=owned, source_level=lv_by_rep, semantic=semantic_labels, native=native,
                  reviewed_cap=cap, coarse_v51=coarse, r2_index=r2id, owner_ijk=np.where(r2id[:,None]>=0, owner[r2id.clip(0)], -1),
                  measured_index=np.arange(len(xyz)), side=old_left_right, valid_ray_owner=matched["fused"],
                  surface_distance_mm=distance, conflict=conflict, boundary=boundary, near_other_owner=near_other,
                  raw_to_fused=index, raw_owner=matched["raw"])
    stats = {"anatomy": anatomy, "role": row["role"], "cloud_sha256": row["cloud_sha256"], "fused_points":len(xyz),
             "raw_points":len(raw["xyz_mm"]), "valid_frames":row["frames"], "instances":insts,
             "adjacent_separation":adjacent, "admitted_lumbar":int((yinst>=0).sum()),"admitted_sacrum":int((yinst==-2).sum()),
             "unresolved_s1":int((yinst==-3).sum()), "unknown":int((yinst==-1).sum()), "fine_v51":int((semantic_labels>=0).sum()),
             "coarse_lumbar_v51":int((coarse==1).sum()),"sacrum_v51":int((coarse==0).sum()),"fusion_conflicts":int(conflict.sum()),
             "near_other_owner":int(near_other.sum()), "lateral_extent_robot_y_mm":float(np.ptp(xyz[:,1])),
             "outliers_gt_5mm":int((distance>5).sum()), "r2_sha256": file_sha256(r2case/"R2_raw.npz")}
    return arrays,stats


V5CFG = read_json(V5)


def build(source, v5, v51, prior, out):
    cfg = read_json(PROTOCOL)
    inv, sem, ancestry, checkpoints = verify_lineage(source, v5, v51, cfg)
    (out/"labels").mkdir(parents=True, exist_ok=True)
    sessions = {}
    for sid in inv["sessions"]:
        labels, rec = load_session(source, v5, v51, prior, sid, inv, sem, ancestry, cfg)
        path = out/"labels"/f"{sid}.npz"
        np.savez_compressed(path, **labels)
        rec["labels_sha256"] = file_sha256(path)
        sessions[sid] = rec
        print(sid, rec["admitted_lumbar"], [(x["offline_level"],x["points"],x["qualifies"]) for x in rec["instances"]], flush=True)
    gate = {}
    for role, needed in (("training","fitting_anatomies"),("calibration","calibration_anatomies")):
        passing = [r["anatomy"] for r in sessions.values() if r["role"] == role and
                   sum(x["qualifies"] for x in r["instances"]) >= cfg["gate"]["instances_per_anatomy"]]
        gate[role] = {"passing": passing, "pass":len(set(passing)) >= cfg["gate"][needed]}
    cols = ["session","role","anatomy","instance","offline_level","points","raw_returns","frames","lanes","extent_robot_base_mm",
            "bbox_robot_base_mm","semantic_counts_unknown_first","side_counts_unknown_left_right_mid","components_mm4","qualifies"]
    with (out/"distribution.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=cols)
        writer.writeheader()
        for sid,r in sessions.items():
            for i in r["instances"]:
                writer.writerow(dict(session=sid,role=r["role"],anatomy=r["anatomy"],**i))
    path = out/"dataset.json"
    write_json(path, {"protocol_sha256":file_sha256(PROTOCOL), "source_semantics_sha256":file_sha256(v51/"dataset.json"),
                      "model_a_dependencies_sha256":file_sha256(source/"model_a_dependencies.json"),
                      "semantic_checkpoints":checkpoints, "partition":cfg["partition"],"sessions":sessions, "gate":gate})
    write_seal(path)


def read_samples(source, out, roles, with_labels):
    d = sealed(out/"dataset.json")
    check(PROTOCOL,d["protocol_sha256"])
    records = {}
    for sid,row in d["sessions"].items():
        if row["role"] not in roles:
            continue
        p = source/"actor"/sid/"A_fused.npz"
        check(p,row["cloud_sha256"])
        cloud = read_cloud(p)
        rec = dict(xyz=cloud["xyz_mm"],lane=cloud["lane"],row=row)
        if with_labels:
            p = out/"labels"/f"{sid}.npz"
            check(p,row["labels_sha256"])
            with np.load(p,allow_pickle=False) as z:
                rec.update({k:z[k] for k in ("instance","semantic","side","native","owner_level","source_level","reviewed_cap","boundary","conflict")})
        records[sid] = rec
    return d,records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","v5","v51","prior","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    build(args.source,args.v5,args.v51,args.prior,args.out)
