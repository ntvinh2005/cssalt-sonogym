"""Transfer offline CT semantics through the first echo-supported owner on the recorded ray."""

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_v2_data import BASE_PROTOCOL, grouped_rows, make_supervision, public_cloud
from .stage1_landmark_v3_inputs import frozen_inputs
from .stage1_landmark_v4_audit import CODES
from .stage1_multilane_clouds import read_cloud, voxel_indices
from .stage1_multilane_evaluate import SOURCE_MAP, SPACING, exterior_faces

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v5/protocol.json")
BONE_CODES = tuple(int(k) for k,v in yaml.safe_load(SOURCE_MAP.read_text()).items() if v == 13)
QUALITY = ("unlabelled", "outlier", "no verified subregion", "boundary", "conflict", "automatic", "reviewed cap")


def ray_indices(cloud, r2, max_rows, max_mm):
    """Associate each measured return with a qualified owner on its own image ray."""
    ray = np.rec.fromarrays([r2[k] for k in ("frame", "pixel_col")])
    query = np.rec.fromarrays([cloud[k] for k in ("frame", "pixel_col")])
    order = np.argsort(ray)
    if not len(order):
        return np.full(len(query), -1, int)
    if len(np.unique(ray)) != len(ray):
        raise ValueError("Multiple R2 references assigned to an image ray")
    ix = order[np.searchsorted(ray[order], query).clip(0, len(order)-1)]
    same = (ray[ix] == query) & (np.abs(r2["pixel_row"][ix].astype(int)-cloud["pixel_row"]) <= max_rows)
    same &= np.linalg.norm(r2["xyz_mm"][ix]-cloud["xyz_mm"], axis=1) <= max_mm
    return np.where(same, ix, -1)


def sample_semantic(owners, sim_affine, subregion, inv_subregion):
    coordinates = nib.affines.apply_affine(inv_subregion @ sim_affine, owners)
    idx = np.rint(coordinates).astype(int)
    inside = ((idx >= 0) & (idx < subregion.shape)).all(axis=1)
    labels = np.zeros(len(idx), np.uint8)
    labels[inside] = subregion[tuple(idx[inside].T)]
    return labels


def owner_labels(r2, processed, volume, semantic, metadata, raster, cfg, *, raw_label_path=None):
    rotation = np.asarray(metadata["native_to_base_rotation"], float)
    origin = np.asarray(metadata["native_to_base_translation_mm"], float)
    native = (r2["xyz_mm"]-origin) @ rotation / SPACING
    owner = np.floor(native).astype(int)
    valid = ((owner >= 0) & (owner < volume.shape)).all(axis=1)
    owner = np.clip(owner, 0, np.array(volume.shape)-1)
    archive = raw_label_path if raw_label_path is not None else raster / "privileged/raw_labels.npz"
    with np.load(archive, allow_pickle=False) as z:
        raw = z["raw_labels"]
        plane = raw[r2["frame"],r2["pixel_row"],r2["pixel_col"]]
    if not np.array_equal(plane, r2["level"]):
        raise ValueError("R2 does not match the archived first-visible pixel label")
    same = valid & (volume[tuple(owner.T)] == plane)
    bone = np.isin(volume, BONE_CODES)
    exterior = bone & ~binary_erosion(bone)
    same &= exterior[tuple(owner.T)]
    seg = np.asarray(semantic.dataobj, dtype=np.uint8)
    inv = np.linalg.inv(semantic.affine)
    center = sample_semantic(owner, processed.affine, seg, inv)
    lumbar = np.isin(plane, [27, 28, 29, 30, 31])
    mapping = np.full(256, -1, np.int8)
    for src, dst in cfg["lumbar_subregion_to_class"].items():
        mapping[int(src)] = dst
    proposal = np.where(lumbar, mapping[center], np.where(plane == 25, 3, -1))
    boundary = np.zeros(len(center), bool)
    # Compare peers that belong to the same processed vertebra and are still on its exterior.
    for axis in range(3):
        for sign in (-1, 1):
            peer = owner.copy()
            peer[:, axis] += sign
            ok = ((peer >= 0) & (peer < volume.shape)).all(axis=1)
            peer = np.clip(peer, 0, np.array(volume.shape)-1)
            ok &= exterior[tuple(peer.T)] & (volume[tuple(peer.T)] == plane)
            other = sample_semantic(peer, processed.affine, seg, inv)
            boundary |= ok & lumbar & (mapping[other] != proposal)
    # Distance to a distinct subregion is evaluated on the native CT semantic grid.
    extent = nib.affines.voxel_sizes(semantic.affine)
    coords = nib.affines.apply_affine(inv @ processed.affine, owner)
    base = np.rint(coords).astype(int)
    radius = cfg["boundary_radius_mm"]
    offsets = np.array(list(np.ndindex(*((2*np.ceil(radius/extent)+3).astype(int)))))
    offsets -= offsets.max(axis=0)//2
    for step in offsets:
        peer = base + step
        ok = ((peer >= 0) & (peer < seg.shape)).all(axis=1)
        ok &= (np.linalg.norm((peer-coords)*extent,axis=1) <= radius) & lumbar
        j = np.flatnonzero(ok)
        v = mapping[seg[tuple(peer[j].T)]]
        boundary[j] |= (v >= 0) & (v != proposal[j])
    return proposal.astype(np.int8), same, boundary, owner


def transfer(cloud, r2, proposal, eligible, boundary, owners, surfaces, cfg):
    ix = ray_indices(cloud, r2, cfg["max_same_ray_depth_rows"], cfg["max_same_ray_distance_mm"])
    match = ix >= 0
    rows = ix.clip(0)
    ap = np.where(match, proposal[rows], -1).astype(np.int8)
    dist = surfaces.query(cloud["xyz_mm"], workers=1)[0]
    state = np.zeros(len(ix), np.uint8)
    state[dist > cfg["outlier_distance_mm"]] = 1
    state[match] = 2
    valid = match & eligible[rows] & (ap >= 0) & (dist <= cfg["max_surface_distance_mm"])
    state[valid & boundary[rows]] = 3
    state[valid & ~boundary[rows]] = 5
    labels = np.where(state == 5, ap, -1).astype(np.int8)
    return {"label":labels, "automatic_proposal":ap, "quality":state, "r2_index":ix.astype(np.int32),
            "level":np.where(match, r2["level"][rows], -1).astype(np.int16),
            "owner_ijk":np.where(match[:,None], owners[rows], -1).astype(np.int16),
            "surface_distance_mm":dist.astype(np.float32)}


def reject_conflicting_voxels(raw, fused, raw_labels, fused_labels, voxel_mm):
    keys = np.rec.fromarrays(voxel_indices(fused["xyz_mm"],voxel_mm).T)
    other = np.rec.fromarrays(voxel_indices(raw["xyz_mm"],voxel_mm).T)
    order = np.argsort(keys)
    i = order[np.searchsorted(keys[order],other).clip(0,len(order)-1)]
    if not np.all(keys[i] == other) or not np.array_equal(np.bincount(i,minlength=len(keys)), fused["observations"]):
        raise ValueError("Raw observations do not reproduce the fused voxel membership")
    accepted = raw_labels["label"] >= 0
    signature = raw_labels["level"]*5 + raw_labels["label"]
    lo, hi = np.full(len(keys), 32767), np.full(len(keys), -1)
    np.minimum.at(lo,i[accepted],signature[accepted])
    np.maximum.at(hi,i[accepted],signature[accepted])
    conflicts = (hi >= 0) & (lo != hi)
    for annotation, mask in ((raw_labels, conflicts[i]), (fused_labels, conflicts)):
        use = mask & (annotation["label"] >= 0)
        annotation["label"][use] = -1
        annotation["quality"][use] = 4
    return conflicts


def cap_agreement(dense, reviewed):
    trusted = (reviewed[:,0] >= 0) & (dense["r2_index"] >= 0)
    overlap = trusted & (dense["quality"] == 5)
    results = {}
    for c in range(3):
        ref = trusted & (reviewed[:,0] == c)
        check = ref & overlap
        results[str(c)] = {"reviewed":int(ref.sum()),"overlap":int(check.sum()),
                           "agree":int(np.sum(check & (dense["automatic_proposal"] == c))),
                           "predictions":np.bincount(dense["automatic_proposal"][check],minlength=5).tolist()}
    conflict = overlap & (dense["automatic_proposal"] != reviewed[:,0])
    # A reviewed historical cap remains a separate evaluation reference. A conflict cannot validate its transfer.
    dense["quality"][conflict] = 4
    dense["label"][conflict] = -1
    agree = overlap & ~conflict
    dense["quality"][agree] = 6
    dense["reviewed_part"] = reviewed[:,0].astype(np.int8)
    dense["reviewed_side"] = reviewed[:,2].astype(np.int8)
    return results


def summary(cloud, annotations, radii):
    ensure = {"vertices":len(cloud["xyz_mm"]),
              "quality":{name:int(np.sum(annotations["quality"]==i)) for i,name in enumerate(QUALITY)},
              "level_counts":{str(i):int(n) for i,n in zip(*np.unique(annotations["level"],return_counts=True))}}
    tree = cKDTree(cloud["xyz_mm"])
    support = {str(r): tree.query_ball_point(cloud["xyz_mm"],r,return_length=True,workers=1) for r in radii}
    for cls in range(5):
        keep = annotations["label"] == cls
        ensure[str(cls)] = {"points":int(keep.sum()),"frames":len(np.unique(cloud["frame"][keep])),
                            "lanes":len(np.unique(cloud["lane"][keep])),
                            "regions":len(np.unique(np.column_stack((annotations["level"][keep],annotations["side"][keep])),axis=0)),
                            "vertices_per_neighborhood":{r: np.quantile(n[keep],[.1,.5,.9]).tolist() if np.any(keep) else []
                                                         for r,n in support.items()},
                            "reviewed":int(np.sum(keep & (annotations["quality"]==6))),
                            "automatic":int(np.sum(keep & (annotations["quality"]==5))),
                            "ambiguous":int(np.sum((annotations["automatic_proposal"]==cls) & np.isin(annotations["quality"],[3,4])))}
    ensure["all_points_neighbors"] = {r:np.quantile(n,[.1,.5,.9]).tolist() for r,n in support.items()}
    ensure["surface_error_mm"] = np.quantile(annotations["surface_distance_mm"],[.5,.9,.95]).tolist()
    ensure["outliers_beyond_5mm"] = int((annotations["surface_distance_mm"]>5).sum())
    return ensure


def side_labels(annotations, affine, sagittal, deadband):
    level = annotations["level"]
    side = np.full(len(level),-1,np.int8)
    points = nib.affines.apply_affine(affine,annotations["owner_ijk"])
    for code, mid in sagittal.items():
        take = level == code
        delta = points[take,0]-mid
        side[take] = np.where(delta > deadband,1,np.where(delta < -deadband,0,-1))
    side[annotations["label"]==2] = 2
    annotations["side"] = side


def anatomy_geometry(volume, affine):
    info, mid = {}, {}
    for name, code in CODES.items():
        indices = np.argwhere(volume==code)
        if not len(indices):
            continue
        ras = nib.affines.apply_affine(affine,indices)
        center = np.median(ras,axis=0)
        mid[code] = float(center[0])
        info[name] = {"ras_center_mm":center.tolist(),"ras_extent_mm":np.ptp(ras,axis=0).tolist(),
                      "voxels":len(indices),"R_L_width_mm":[float(center[0]-ras[:,0].min()),float(ras[:,0].max()-center[0])]}
    return info, mid


def audit(source,v2,prior,v4,runtime,out):
    cfg = read_json(PROTOCOL)
    base = read_json(BASE_PROTOCOL)
    archive = runtime / "external/Spine_Subregions/V1/nnUNetTrainerV2__nnUNetPlansv2.1.zip"
    if file_sha256(archive) != base["nnunet_archive_sha256"]:
        raise ValueError("The original Spine_Subregions release archive changed")
    for path in (source/"ct_input_manifest.json", v4/"observability.json"):
        validate_seal(path)
    mapping, _ = frozen_inputs(source,v2)
    anatomy_v4 = read_json(v4/"observability.json")
    ct_inputs = read_json(source/"ct_input_manifest.json")
    annotations = grouped_rows(source)
    (out/"labels").mkdir(parents=True,exist_ok=True)
    result = {"partition":mapping["partition"],"protocol_sha256":file_sha256(PROTOCOL),"anatomies":{},"sessions":{},
              "ct_model":{"release":"V1 Task005, 3d_fullres, nnUNetTrainerV2, fold 0",
                          "archive":str(archive),"archive_sha256":file_sha256(archive)},
              "quality_codes":list(QUALITY),"classes":cfg["classes"]}
    distribution = []
    for session, entry in mapping["sessions"].items():
        case, role = entry["anatomy"], entry["source_role"]
        v4_row = anatomy_v4["sessions"][session]
        ann = read_json(source/"annotations"/f"{case}.json")
        mask = Path(anatomy_v4["ct_assets"][case]["source"])
        ct = Path(ct_inputs[case]["input"])
        sem = source/"ct_semantic"/f"{case}.nii.gz"
        refs = prior/"matched/clouds"/session/"evaluator"
        metrics = read_json(refs/"metrics.json")
        inputs = {str(mask):ann["simulator_label_sha256"],str(ct):ann["CT_sha256"],str(sem):ann["semantic_sha256"],
                  str(refs/"R2_raw.npz"):entry["r2_sha256"],str(refs/"metrics.json"):entry["r2_metrics_sha256"]}
        if any(file_sha256(Path(path))!=digest for path,digest in inputs.items()):
            raise ValueError(f"{session}: CT or R2 input hashes changed")
        raster = Path(entry["inference_public"]).parent
        actor = source/"actor"/session
        receipt = read_json(actor/"actor.json")
        for path in (actor/"A_raw.npz",raster/"public/frames.jsonl",raster/"public/ultrasound.npz"):
            expected = receipt["files"]["A_raw.npz"] if path.name=="A_raw.npz" else receipt[f"public_{path.stem}_sha256"]
            if file_sha256(path) != expected:
                raise ValueError(f"{session}: acquisition or raw cloud changed")
        sim, semantic, native = map(nib.load,(mask,sem,ct))
        crop_origin = nib.affines.apply_affine(native.affine,ct_inputs[case]["offset"])
        if not (np.allclose(semantic.affine[:3,:3],native.affine[:3,:3],atol=1e-5) and
                np.allclose(semantic.affine[:3,3],crop_origin,atol=1e-4)):
            raise ValueError(f"{case}: CT subregion grid is not the recorded native crop")
        volume = np.asarray(sim.dataobj,dtype=np.uint8)
        geometry, medians = anatomy_geometry(volume,sim.affine)
        result["anatomies"][case] = {"assets":inputs,"CT_shape":list(native.shape),"CT_spacing_mm":nib.affines.voxel_sizes(native.affine).tolist(),
             "semantic_shape":list(semantic.shape),"semantic_native_labels":np.unique(np.asarray(semantic.dataobj)).tolist(),
             "observed_mask_geometry":geometry,"raster_home_frame_excluded":True}
        fused,_,_ = public_cloud(source,entry,session)
        raw, r1, r2 = (read_cloud(path) for path in (actor/"A_raw.npz",refs/"R1_raw.npz",refs/"R2_raw.npz"))
        _,reviewed,_,_ = make_supervision(annotations[session],fused,r2,mapping["landmarks"])
        p,usable,boundary,owner = owner_labels(r2,sim,volume,semantic,metrics,raster,cfg)
        f,_,_ = exterior_faces(volume,np.isin(volume,BONE_CODES))
        rotation,translation = map(np.asarray,(metrics["native_to_base_rotation"],metrics["native_to_base_translation_mm"]))
        surface = cKDTree(f@rotation.T+translation)
        raw_labels,fused_labels = [transfer(c,r2,p,usable,boundary,owner,surface,cfg) for c in (raw,fused)]
        conflict = reject_conflicting_voxels(raw,fused,raw_labels,fused_labels,cfg["voxel_mm"])
        review = cap_agreement(fused_labels,reviewed)
        side_labels(raw_labels,sim.affine,medians,cfg["boundary_side_deadband_mm"])
        side_labels(fused_labels,sim.affine,medians,cfg["boundary_side_deadband_mm"])
        summaries = {"raw":summary(raw,raw_labels,[]),"fused":summary(fused,fused_labels,cfg["audit_radii_mm"])}
        label_file = out/"labels"/f"{session}.npz"
        np.savez_compressed(label_file, **{f"{group}_{k}":v for group,values in (("raw",raw_labels),("fused",fused_labels))
                                        for k,v in values.items()})
        dims = {}
        for name,code in CODES.items():
            dims[name] = int(np.sum(r2["level"]==code))
        result["sessions"][session] = {"anatomy":case,"role":role,"frames":v4_row["acquired_frames"],
              "R1_points":len(r1["xyz_mm"]),"R2_points":len(r2["xyz_mm"]),"R2_levels":dims,
              "R2_owner_exterior_agreement":int(usable.sum()),"conflicting_fused_voxels":int(conflict.sum()),
              "historical_caps":v4_row["reviewed_caps"],"cap_concordance":review,"counts":summaries,
              "cloud_sha256":entry["cloud_sha256"],"labels_sha256":file_sha256(label_file)}
        for kind,a,c in (("raw",raw_labels,raw),("fused",fused_labels,fused)):
            for i,name in enumerate(cfg["classes"]):
                for level,code in CODES.items():
                    for side,s in (("L",0),("R",1),("M",2),("unknown",-1)):
                        keep = (a["label"]==i)&(a["level"]==code)&(a["side"]==s)
                        distribution.append({"anatomy":case,"session":session,"role":role,"representation":kind,
                                             "class":name,"level":level,"side":side,"points":int(keep.sum()),
                                             "frames":len(np.unique(c["frame"][keep])),"lanes":len(np.unique(c["lane"][keep]))})
        print(session,[(k,summaries["fused"][str(i)]["points"]) for i,k in enumerate(cfg["classes"])],review,flush=True)
    result["model_a_dependencies_sha256"] = mapping["model_a_dependencies_sha256"]
    for filename,d in (("inventory.json",result),("distribution.json",distribution)):
        path = out/filename
        write_json(path,d)
        write_seal(path)
    with (out/"distribution.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(distribution[0]))
        writer.writeheader()
        writer.writerows(distribution)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","v2","prior","v4","runtime","out"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    audit(args.source,args.v2,args.prior,args.v4,args.runtime,args.out)
