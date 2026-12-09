"""Audit the posterior L5–S1 region in synchronized archived simulator ultrasound."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, read_jsonl
from .stage1_landmark_v5_data import BONE_CODES, sample_semantic
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v11_data import actor, sources
from .stage1_landmark_v138_graph import cohorts
from .stage1_landmark_v144 import ArchiveBank
from .stage1_landmark_v145 import ARCHIVE
from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import SPACING
from .stage1_synchronization import PIXEL_MM

TARGET = (27, 26)
GAPS = (TARGET, (28, 27), (29, 28), (30, 29), (31, 30))
REVIEW = {"s1391", "s1123", "s1372", "s1233", "s0703", "s1267", "s1373"}


def posterior_envelope(volume, level):
    locations = np.column_stack(np.nonzero(volume == level))
    order = np.lexsort((locations[:, 1], locations[:, 2], locations[:, 0]))
    sorted_points = locations[order]
    _, keep = np.unique(sorted_points[:, (0, 2)], axis=0, return_index=True)
    return sorted_points[keep]


def posterior_gap(volume, upper, lower, lamina, midline):
    """Pair opposed posterior cortical margins in native parasagittal slices."""
    pairs = []
    for i in sorted(set(upper[lamina, 0]) & set(lower[:, 0])):
        lateral = (i-midline)*SPACING
        if not 4.5 <= abs(lateral) <= 18.:
            continue
        high = upper[lamina & (upper[:, 0] == i)]
        low = lower[lower[:, 0] == i]
        # The transition must have a caudal laminar margin, a posterior lower
        # cortex, and a non-bone interior on the line joining their margins.
        for a in high[np.argsort(high[:, 2])][:3]:
            options = low[(low[:, 2] < a[2]-1) & (np.abs(low[:, 1]-a[1]) <= 8)]
            distance = np.linalg.norm(options-a, axis=1)
            found = False
            for j in np.argsort(distance):
                if distance[j]*SPACING > 18.:
                    break
                b = options[j]
                between = np.rint(np.linspace(a, b, 13)[2:-2]).astype(int)
                intervening = np.isin(volume[tuple(between.T)], BONE_CODES)
                if np.count_nonzero(~intervening) >= 3 and not np.any(
                        intervening & ~np.isin(volume[tuple(between.T)],
                                              [volume[tuple(a)], volume[tuple(b)]])):
                    pairs.append([a,b])
                    found = True
                    break
            if found:
                break
    if not pairs:
        return np.empty((0,2,3))
    pairs = np.asarray(pairs)
    # A single isolated sagittal slice cannot establish a transition region.
    runs = np.split(pairs, np.flatnonzero(np.diff(pairs[:,0,0])>1)+1)
    kept = [r for r in runs if len(r)>=3]
    return np.concatenate(kept) if kept else np.empty((0,2,3))


def chart_sources(root, sid, bank):
    case = bank.public.parents[2]
    if case.name == "matched":
        inventory = sealed(root/"stage1-model-b-v5-20261204/inventory.json")
        paths = {Path(k).name: (Path(k),v) for k,v in inventory["anatomies"][sid]["assets"].items()}
        label, label_sha = paths["combined_label_map.nii.gz"]
        seg, semantic_sha = paths[f"{sid}.nii.gz"]
        transform, registration_sha = paths["metrics.json"]
        check(transform, registration_sha)
    else:
        package = case/"packages"/sid
        label = package/"combined_label_map.nii.gz"
        manifest = read_json(package/"manifest.json")
        if manifest["case_id"] != sid:
            raise ValueError("Processed asset belongs to another anatomy")
        label_sha = manifest["outputs"][label.name]
        seg = case/"privileged/ct_semantic"/f"{sid}.nii.gz"
        card = seg.parent/f"{sid}.json"
        if card.is_file():
            semantic_sha = sealed(card)["subregion_sha256"]
        elif case.parent.name == "stage1-model-b-v8-1-20261206":
            entry = sealed(case/"anatomy_inventory.json")["anatomies"][sid]
            if not np.allclose(nib.load(seg).affine,entry["crop"]["crop_affine"],atol=1e-4,rtol=0):
                raise ValueError("Legacy subregion archive does not match its registered CT crop")
            semantic_sha = file_sha256(seg)
        else:
            raise ValueError("Missing archived CT subregion receipt")
        transform = case/"privileged/echo"/sid/"metrics.json"
    metrics = read_json(transform)
    if metrics["reference_asset_sha256"] != label_sha:
        raise ValueError("Reference geometry differs from archived registration inputs")
    check(label,label_sha)
    check(seg,semantic_sha)
    return label, seg, transform, metrics, {"label_sha256":label_sha,"subregion_sha256":semantic_sha,
                                             "registration_sha256":file_sha256(transform)}


def reference_regions(volume, image_affine, subtypes, subtype_affine, rotation, translation):
    envelope = {v:posterior_envelope(volume,v) for v in (25,26,27,28,29,30,31)}
    lamina = {}
    for level in range(27,32):
        p = envelope[level]
        sampled = np.zeros(len(p), bool)
        for offset in (0,1):
            q = p+np.array([0,offset,0])
            sampled |= ((volume[tuple(q.T)]==level) &
                        (sample_semantic(q,image_affine,subtypes,np.linalg.inv(subtype_affine))==3))
        lamina[level] = sampled
    midline = float(np.median(envelope[27][:,0]))
    regions = {str(a):posterior_gap(volume,envelope[a],envelope[b],lamina[a],midline)
               for a,b in GAPS}
    world = lambda x: ((x+.5)*SPACING)@rotation.T+translation
    landmarks = {k:world(v) for k,v in regions.items()}
    surfaces = {str(k):world(v) for k,v in envelope.items()}
    return landmarks, surfaces, midline, {str(k):int(v.sum()) for k,v in lamina.items()}


def frame_coverage(chords, origin, rotation, shape):
    if not len(chords):
        return {"plane":False, "fov":False, "near":False, "range":None}, None
    slices = (chords-origin)@rotation
    delta = slices[:,1]-slices[:,0]
    t = np.divide(-slices[:,0,1],delta[:,1],out=np.full(len(slices),.5),where=np.abs(delta[:,1])>1e-9)
    crossing = (slices[:,0,1]*slices[:,1,1]<=0)
    points = slices[:,0]+np.clip(t,0,1)[:,None]*delta
    tangential = np.column_stack((points[:,0]/PIXEL_MM+shape[1]//2,points[:,2]/PIXEL_MM))
    within = ((tangential>=0)&(tangential<=np.array(shape[::-1])-1)).all(axis=1)
    width = np.abs(points[:,1])
    eligible = within & (width<=SPACING/2)
    best = np.argmin(np.where(eligible,width,np.inf)) if np.any(eligible) else np.argmin(width)
    return {"plane":bool(np.any(crossing)), "fov":bool(np.any(crossing&within)),
            "near":bool(np.any(eligible)), "range":float(width.min())}, best


def pose_check(public, private, snapshot, rotation, translation):
    keys = ("session_id","frame_sequence","frame_sha256")
    if any(public[k]!=private[k] for k in keys):
        raise ValueError("Evaluator frame identity differs from synchronized public frame")
    r = np.asarray(snapshot.rotation)@np.asarray(private["human_to_ee_rotation_columns"]).T
    t = np.asarray(snapshot.position_mm)-r@(1e3*np.asarray(private["human_to_ee_position_m"]))
    if not np.allclose(r,rotation,rtol=0,atol=1e-5) or np.linalg.norm(t-translation)>.02:
        raise ValueError("Archived patient registration does not reproduce the pose")
    if public["pixel_resolution_mm"]!=PIXEL_MM:
        raise ValueError("Unexpected raster calibration")


def paired_evidence(ray_xyz, code, subtype, matched, pair, upper, lower):
    if pair is None:
        return [0,0], [0,0]
    a,b = pair
    upper_mask = (code==upper)&(subtype==3)&(np.linalg.norm(ray_xyz-a,axis=1)<=6.)
    lower_mask = (code==lower)&(np.linalg.norm(ray_xyz-b,axis=1)<=6.)
    return [int(upper_mask.sum()),int(lower_mask.sum())], [int((upper_mask&matched).sum()),int((lower_mask&matched).sum())]


def audit_case(root,out,role,sid,source_card,review_development):
    folder = out/"observability"/sid
    if (folder/"inventory.sha256").exists():
        sealed(folder/"inventory.json")
        return
    source = root/"stage1-model-b-v10-1-20261207"
    retrospective = root/"stage1-model-b-v11-1-20261207"
    row,_ = actor(retrospective if role=="retrospective" else source,sources(source),sid)
    bank = ArchiveBank(row)
    if str(bank.public)!=source_card["public"] or row["Model_A"]["checkpoint_sha256"]!=source_card["checkpoint"]:
        raise ValueError("Incompatible archive session")
    label, seg, transform, registration, hashes = chart_sources(root,sid,bank)
    vol, sem = nib.load(label), nib.load(seg)
    volume = np.asarray(vol.dataobj,dtype=np.uint8)
    subtypes = np.asarray(sem.dataobj,dtype=np.uint8)
    rotation = np.array(registration["native_to_base_rotation"])
    translation = np.array(registration["native_to_base_translation_mm"])
    if nib.aff2axcodes(vol.affine)!=("R","A","S") or not np.allclose(nib.affines.voxel_sizes(vol.affine),SPACING,atol=.01):
        raise ValueError("Unexpected processed anatomy axes")
    landmarks, surfaces, midline, lamina = reference_regions(volume,vol.affine,subtypes,sem.affine,rotation,translation)
    private = read_jsonl(bank.public.parent/"privileged/annotations.jsonl")
    ray_path = transform.with_name("R1_raw.npz")
    rays = read_cloud(ray_path)
    pixels = bank.public.parent/"privileged/raw_labels.npz"
    with np.load(pixels,allow_pickle=False) as z:
        raw_labels=z["raw_labels"]
    frames = rays["frame"]
    if not np.array_equal(raw_labels[frames,rays["pixel_row"],rays["pixel_col"]],rays["level"]):
        raise ValueError("Archived first-hit ray ownership differs from registered image pixels")
    voxels = np.floor((rays["xyz_mm"]-translation)@rotation/SPACING).astype(int)
    bounded = ((voxels>=0)&(voxels<volume.shape)).all(1)
    voxels = voxels.clip(0,np.array(volume.shape)-1)
    subpart = sample_semantic(voxels,vol.affine,subtypes,np.linalg.inv(sem.affine))
    subpart[~bounded | (volume[tuple(voxels.T)]!=rays["level"])] = 0
    indexed = {row["frame_sequence"]:i for i,row in bank.commands.items() if row["valid"]}
    rows, review_data = [], {}
    for meta,image,obs in public_frames(bank.public):
        fid = meta["frame_sequence"]
        pose_check(meta,private[fid],obs,rotation,translation)
        if "lane_id" not in meta:
            continue
        station = indexed[fid]
        if station!=meta["raster_waypoint_id"] or bank.commands[station]["lane"]!=meta["lane_id"]:
            raise ValueError("Archived valid station differs from frame provenance")
        basis = np.asarray(obs.rotation)
        origin = np.asarray(obs.image_origin_mm)
        r = np.searchsorted(frames,[fid,fid+1])
        m = np.searchsorted(bank.raw["frame"],[fid,fid+1])
        ray, measured = slice(*r), slice(*m)
        xyz, code = rays["xyz_mm"][ray], rays["level"][ray]
        detected = bank.raw["xyz_mm"][measured]
        matched = cKDTree(detected).query(xyz)[0]<=3. if len(detected) else np.zeros(len(xyz),bool)
        angle = np.degrees(np.arccos(np.clip(abs(basis[:,1]@rotation[:,0]),0.,1.)))
        lateral = float(((np.asarray(obs.contact_mm)-translation)@rotation[:,0])-SPACING*(midline+.5))
        signature = {"frame":fid,"station":station,"lane":meta["lane_id"],"time_s":obs.simulation_time_s,
                     "normal_angle_to_lateral_deg":angle,"lateral_mm":lateral,
                     "origin_mm":origin,"rotation":basis,"probe_mm":obs.position_mm,
                     "pose_image_sha256":obs.frame_hash,"rays":len(xyz),
                     "visible_counts":dict(zip(*[a.tolist() for a in np.unique(code,return_counts=True)]))}
        anchors = {}
        for a,b in GAPS:
            key=str(a)
            coverage,i = frame_coverage(landmarks[key],origin,basis,obs.image_shape)
            pair = landmarks[key][i] if coverage["near"] else None
            first, echo = paired_evidence(xyz,code,subpart[ray],matched,pair,a,b)
            anchors[key] = {**coverage,"first_hits":first,"predicted_echo_hits":echo,"pair":pair}
        rows.append({**signature,"gaps":anchors})
        if review_development:
            review_data[fid] = (image.copy(), bank.raw["pixel_row"][measured], bank.raw["pixel_col"][measured],
                                rays["pixel_row"][ray],rays["pixel_col"][ray],code,subpart[ray])
    if set(indexed)!={x["frame"] for x in rows} or len(private)!=len(rows)+1:
        raise ValueError("Annotated frames and valid acquired stations differ")
    support = landmarks[str(TARGET[0])]
    region = None
    if len(support):
        world = support.reshape(-1,3)
        center = np.median(support.mean(1),axis=0)
        spread = np.maximum(np.quantile(np.abs(world-center),.9,axis=0),SPACING)
        region = {"center_robot_mm":center,"half_extent_robot_mm":spread,"pair_count":len(support),
                  "posterior_pairs_robot_mm":support}
    stamp = {**hashes, "reference_r1_sha256":file_sha256(ray_path),"public_images_sha256":row["acquisition_receipt"]["public_ultrasound_sha256"],
             "public_poses_sha256":row["acquisition_receipt"]["public_frames_sha256"],"model_a_sha256":source_card["checkpoint"],
             "raw_model_a_sha256":sealed(Path(row["actor"])/"actor.json")["files"]["A_raw.npz"],
             "private_pose_sha256":file_sha256(bank.public.parent/"privileged/annotations.jsonl"),
             "private_label_sha256":file_sha256(pixels),
             "station_sha256":file_sha256(bank.public.parent/"raster_commands.jsonl")}
    selected = choose_review(rows, sid in REVIEW)
    if review_development:
        export_review(folder,selected,rows,review_data,surfaces,landmarks)
    counts = {key:sum(r["gaps"]["27"][key] for r in rows) for key in ("plane","fov","near")}
    counts["paired_first_hits"] = sum(min(r["gaps"]["27"]["first_hits"])>=2 for r in rows)
    counts["paired_model_a_hits"] = sum(min(r["gaps"]["27"]["predicted_echo_hits"])>=2 for r in rows)
    receipt(folder/"inventory.json",{"anatomy":sid,"cohort":role,"public":str(bank.public),
             "registered_volume":str(label),"registered_subregions":str(seg),"path_sha256":stamp,
             "valid_stations":len(rows),"attempted_stations":len(bank.commands),"reference_support":region,
             "posterior_label_counts":{k:len(v) for k,v in surfaces.items()}, "posterior_lamina_counts":lamina,
             "orientation_angle_deg":np.quantile([r["normal_angle_to_lateral_deg"] for r in rows],[0,.5,1]),
             "native_lateral_axis_robot":rotation[:,0],"counts":counts,"examples":selected,
             "frames":rows})
    print(role,sid,len(rows),len(support),counts,flush=True)


def choose_review(rows, expanded):
    def strongest(k, candidates):
        def rank(r):
            v=r["gaps"][k]
            return (min(v["predicted_echo_hits"]),min(v["first_hits"]),sum(v["predicted_echo_hits"]),
                    -v["range"],-r["frame"])
        return max(candidates,key=rank) if candidates else None
    eligible = [r for r in rows if r["gaps"]["27"]["near"]]
    preferred = strongest("27",eligible)
    if preferred is None:
        preferred = min(rows,key=lambda r: r["gaps"]["27"]["range"] if r["gaps"]["27"]["range"] is not None else np.inf)
    bins = {"L5–S1 candidate or nearest view":preferred["frame"]}
    if not expanded:
        return bins
    weak = [r for r in eligible if r["frame"]!=preferred["frame"] and
            min(r["gaps"]["27"]["predicted_echo_hits"])<2]
    for desc,selection in (
        ("Geometry eligible, weak echo support",min(weak,key=lambda r: r["gaps"]["27"]["range"]) if weak else None),
        ("L4–L5 comparator",strongest("28",[r for r in rows if r["gaps"]["28"]["near"]])),
        ("Other lumbar comparator",strongest("29",[r for r in rows if r["gaps"]["29"]["near"]])),
        ("Sacrum predominant",max([r for r in rows if not r["gaps"]["27"]["near"]],
             key=lambda r:r["visible_counts"].get(25,0)+r["visible_counts"].get(26,0), default=None)),
        ("Isolated lumbar echo candidate",max([r for r in rows if sum(r["visible_counts"].get(k,0)>0 for k in range(25,32))==1
             and not r["gaps"]["27"]["near"]],key=lambda r:r["rays"],default=None)),
        ("Apparent gap or weak return outside region",min([r for r in rows if not r["gaps"]["27"]["near"]],
             key=lambda r:r["rays"],default=None))):
        if selection is not None:
            bins[desc]=selection["frame"]
    return bins


def export_review(folder,selected,rows,images,surfaces,landmarks):
    index = {r["frame"]:r for r in rows}
    selected_frames = set(selected.values())
    # Keep the same-lane neighbors even when their measured echo is weak.
    for fid in selected.values():
        nearby = [r["frame"] for r in rows if r["lane"]==index[fid]["lane"] and abs(r["frame"]-fid)<=2]
        selected_frames.update(nearby)
    arrays = {}
    for frame in sorted(selected_frames):
        for k,v in zip(("bmode","model_row","model_col","ray_row","ray_col","ray_level","ray_subpart"),
                       images[frame],strict=True):
            arrays[f"{frame}_{k}"]=v
    emit(folder/"evaluator_review.npz",**arrays,
         **{f"surface_{k}":v[::3] for k,v in surfaces.items()},
         **{f"region_{k}":v for k,v in landmarks.items()})


def inventory(root,out,shard,nshards):
    _,_,groups = cohorts(root)
    manifest = sealed(root/ARCHIVE/"replay_inventory.json")
    case_list = sorted((s,k) for k,v in groups.items() for s in v)
    if {s for s,_ in case_list}!=set(manifest) or len(case_list)!=44:
        raise ValueError("Unexpected V14.4 replay scope")
    for sid,role in case_list[shard::nshards]:
        audit_case(root,out,role,sid,manifest[sid],True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("shard",type=int)
    p.add_argument("shards",type=int)
    args=p.parse_args()
    inventory(args.root,args.out,args.shard,args.shards)
