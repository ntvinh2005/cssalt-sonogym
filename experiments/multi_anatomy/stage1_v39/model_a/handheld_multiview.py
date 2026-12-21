"""Handheld-only exploratory re-ranking from separately acquired B-mode support."""
import argparse
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from depth_candidates import acc, distances, fresh_totals, opened, point_array, summarize, write_csv, write_json
from historical_audit import interval
from real import evaluation_module
from within_image import features, select
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed


MIN_BASELINE = 5.
MIN_TILT = np.deg2rad(5.)
MAX_PLANE_DELTA = .75
MIN_IMAGE_DEPTH = 3.
SUPPORT_STRIDE = 10
MAX_EVIDENCE = .75


def verify_matcher(evaluator, tracker):
    raster = evaluator.Raster("handheld")
    target_yx = raster.prediction(np.array([30]), np.array([75]))
    pose = np.eye(4)
    pose[:3, 3] = (33, -143, 551)
    transformed = pose @ raster.calibration
    measured = tracker.world(target_yx, transformed)
    local = (measured-transformed[:3,3]) @ transformed[:3,:3]
    np.testing.assert_allclose(local[0], [*target_yx[0, ::-1], 0], atol=1e-7)
    pixel = (local[0,:2][::-1]-raster.offset*raster.spacing)/raster.scale
    np.testing.assert_allclose(pixel,[30,75],atol=1e-6)
    # A displacement normal to the plane cannot be confused with in-plane echo support.
    shifted = measured + 2*transformed[:3,2]
    check = (shifted-transformed[:3,3]) @ transformed[:3,:3]
    np.testing.assert_allclose(check[0,2],2,atol=1e-7)
    if abs(check[0,2]) <= MAX_PLANE_DELTA:
        raise ValueError("Physical matching failed to reject an out-of-plane point")


def source_features(z, members, source_ids, raster, evaluator):
    raw = []
    for index in source_ids:
        with Image.open(BytesIO(z.read(members[index][1]))) as src:
            raw.append(raster.image(np.array(src.convert("L"))))
    images = np.concatenate(
        [evaluator.Batch(raw[i:i+16]).images[:,0] for i in range(0,len(raw),16)], axis=0).astype(np.float32)
    height = images.shape[1]
    thick = np.pad(images, ((0,0),(8,8),(0,0)), mode="edge")
    echo = np.maximum.reduce([thick[:,i:i+height] for i in (7,8,9)])
    front = np.mean([thick[:,i:i+height] for i in (3,4,5,6)],axis=0)
    shadow = np.mean([thick[:,i:i+height] for i in (12,13,14,15,16)],axis=0)
    contrast = echo-front
    contribution = np.clip(2*contrast+front-shadow,0,MAX_EVIDENCE)
    opaque = (contrast >= .25) & (shadow <= .08)
    prior = np.pad(np.maximum.accumulate(opaque,axis=1),((0,0),(4,0),(0,0)))[:,:height]
    contribution[prior] = 0
    return contribution


def one_frame(frame, stages, admitted, raster, tracker, source_ids, poses, transforms, support):
    active = stages.copy()
    active[:,~admitted] = -1
    rank, columns = np.where(active >= 0)
    bonus = np.zeros_like(stages,dtype=np.float32)
    if not len(rank):
        return bonus, 0, 0
    separate = ((np.abs(source_ids-frame) >= SUPPORT_STRIDE)
                & (np.linalg.norm(poses[source_ids,:3,3]-poses[frame,:3,3],axis=1) >= MIN_BASELINE)
                & (np.abs(transforms[source_ids,:3,2] @ transforms[frame,:3,2]) <= np.cos(MIN_TILT)))
    slots = np.flatnonzero(separate)
    if not len(slots):
        return bonus,0,0
    rows = active[rank,columns]
    measured = tracker.world(raster.prediction(rows,columns), transforms[frame])
    other = transforms[source_ids[slots]]
    local = np.einsum("vpc,vca->vpa",
                      measured-other[:,None,:3,3], other[:,:3,:3])
    depth = local[...,1]
    coords_yx = (local[...,[1,0]]-raster.offset*raster.spacing)/raster.scale
    rr,cc = np.rint(coords_yx).astype(np.int32).transpose(2,0,1)
    rclip = np.clip(rr,0,raster.valid.shape[0]-1)
    cclip = np.clip(cc,0,raster.valid.shape[1]-1)
    yspan = (raster.y1-raster.y0-1)*raster.spacing[0]
    xspan = (raster.x1-raster.x0-1)*raster.spacing[1]
    eligible = ((np.abs(local[...,2]) <= MAX_PLANE_DELTA)
                & (local[...,0] >= 0) & (local[...,0] <= xspan)
                & (depth >= MIN_IMAGE_DEPTH) & (depth <= yspan)
                & (rr==rclip) & (cc==cclip) & raster.valid[rclip,cclip])
    measured_bonus = np.where(eligible, support[slots[:,None],rclip,cclip],0)
    best = measured_bonus.max(axis=0)
    bonus[rank,columns] = best
    return bonus, int(eligible.any(0).sum()), int((best>0).sum())


def run(args):
    start = monotonic()
    evaluator, roster = opened(args)
    base = args.v4/"artifacts/model-a-v4"
    code = args.v4/"experiments/multi_anatomy/stage1_model_a_v4/vendor/cavalcanti_v3.py"
    _, _, tracker, _ = evaluation_module(code,args.external)
    verify_matcher(evaluator,tracker)
    qualification = {r["scan"]: r["tracking"]["status"] for i in range(2)
                     for r in sealed(base/f"cavalcanti_exploratory/shard-{i}.json")["scans"]}
    rows = []
    group = [r for r in roster if r["selection"] == "handheld"]
    assert len(group) == len({r["subject_id"] for r in group}) == 6
    for record in group:
        sid = record["scan_id"]
        cache = args.output/"probabilities"/sid
        raster = evaluator.Raster("handheld")
        has_view = qualification[sid] == "validated"
        if has_view:
            path = args.data/"raw"/f"{sid}.raw.zip"
            if not path.is_file():
                path = args.data/f"{sid}.raw.zip"
            with ZipFile(path) as z:
                poses, seconds, timestamp, name = tracker.read_poses(z,"handheld")
                members, transforms, _, status = tracker.geometry(sid,raster,poses,seconds,timestamp,name,z)
                if status["status"] != "validated":
                    raise RuntimeError("Existing pose qualification was not reproduced")
                source_ids = np.arange(0,len(poses),SUPPORT_STRIDE)
                support = source_features(z,members,source_ids,raster,evaluator)
        prob = np.load(cache/"A.probability.npy",mmap_mode="r")
        with np.load(cache/"A.candidates.npz") as file:
            operational = file["operational"]
            confidence = file["op_confidence"]
            frames = file["frame"]
        totals = {k:fresh_totals() for k in ("operational","continuity_fallback","independent_view")}
        views,cues,candidate_count = 0,0,0
        area = float(raster.valid.sum()*raster.scale**2)
        path = args.data/f"{sid}.labels.zip"
        with ZipFile(path) as z:
            entries = evaluator.file_map(z)
            np.testing.assert_array_equal(frames,[e[0] for e in entries])
            for begin in range(0,len(entries),32):
                selected = entries[begin:begin+32]
                end = begin+len(selected)
                held = operational[begin:end]
                valid = held>=0
                batch = evaluator.Batch([raster.image(evaluator.metaimage(z,x[1])) for x in selected])
                hypotheses,mass,none,_ = features(prob[begin:end],batch.images[:,0],raster.valid,raster.scale)
                fallback = select(hypotheses,mass,none,confidence[begin:end],np.zeros_like(mass),raster.scale,held)
                extra = np.zeros_like(mass)
                if has_view:
                    for i,frame in enumerate(frames[begin:end]):
                        extra[i], loc, cue = one_frame(frame,hypotheses[i],valid[i],raster,tracker,source_ids,
                                                      poses, transforms,support)
                        views += loc
                        cues += cue
                    candidate_count += int(((hypotheses>=0) & valid[:,None]).sum())
                    final = select(hypotheses,mass,none,confidence[begin:end],extra,raster.scale,held)
                else:
                    final = fallback
                for i,x in enumerate(selected):
                    ref,_ = raster.mask(evaluator.metaimage(z,x[2]))
                    if not len(ref):
                        continue
                    tree = cKDTree(ref)
                    for name, stage in zip(totals,(held,fallback,final),strict=True):
                        p = point_array(raster,stage[i,None])
                        a,b = distances(p,ref,tree)
                        acc(totals[name],a,b,p,area)
        for method, value in totals.items():
            rows.append({"subject":record["subject_id"],"scan":sid,"independent_tracking":has_view,
                         "method":method,"geometrically_qualified_candidates":views,
                         "with_positive_Bmode_support":cues,"admitted_candidates":candidate_count,
                         **summarize(value)})
        print("Handheld A2 multiview",has_view,len(entries),views,cues,flush=True)
    write_csv(args.output/"a2_multiview_handheld_by_subject_private.csv",rows)
    comparison = []
    for scope in ("all_with_fallback","valid_tracking_only"):
        filtered = [r for r in rows if scope=="all_with_fallback" or r["independent_tracking"]]
        measures = defaultdict(dict)
        for row in filtered:
            measures[row["method"]][row["subject"]]=row
        for method, cases in measures.items():
            units = sorted(cases)
            d = {"scope":scope,"method":method,"subjects":len(units)}
            for k in ("precision_1mm","recall_1mm","f1_1mm"):
                d[k]=float(np.mean([cases[u][k] for u in units]))
            for baseline in ("operational","continuity_fallback"):
                outcome = interval([cases[u]["f1_1mm"] for u in units],
                                   [measures[baseline][u]["f1_1mm"] for u in units])
                d.update({f"delta_vs_{baseline}":outcome["mean"],
                          f"ci_low_vs_{baseline}":outcome["ci_low"],f"ci_high_vs_{baseline}":outcome["ci_high"]})
            comparison.append(d)
    write_csv(args.output/"a2_multiview_handheld_aggregate.csv",comparison)
    write_json(args.output/"a2_multiview_handheld_contract.json",{
        "in_plane_round_trip": "passed, tolerances at 1e-6 model px and absolute 1e-7 mm",
        "out_of_plane_negative_control": "passed calibrated-plane 2 mm rejection",
        "source_stride": SUPPORT_STRIDE, "min_probe_separation_mm": MIN_BASELINE,
        "min_view_normal_difference_deg": float(np.degrees(MIN_TILT)), "max_plane_offset_mm":MAX_PLANE_DELTA,
        "max_image_evidence_bonus": MAX_EVIDENCE, "wall_seconds": monotonic()-start,
        "protocol": "handheld only; continuity fallback for missing tracking; original admission envelope unchanged"})
    print("Handheld multiview seconds",monotonic()-start,flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("output","root","v4","prior","external","data"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
