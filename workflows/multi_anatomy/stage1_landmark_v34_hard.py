"""Acquire and qualify targeted virtual echoes on original fitting anatomy."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import yaml

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import V3
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v33_capture import jsonl
from .stage1_landmark_v33_information import RASTER, hits, verify_new_echo
from .stage1_landmark_v33_selector import candidates
from .stage1_landmark_v34_observations import detector
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_multilane_motion import supported


def pose_source(source):
    public = Path(source["public"])
    case_dir = public.parents[2]
    folders = sorted((case_dir/"prepared/schedule").glob("*_raster"))
    if len(folders)!=1 or not (folders[0]/"actor_capture.yaml").exists():
        return None
    return folders[0],case_dir


def ranked_targets(data, prior, maximum_per_stratum):
    p = data["probability"]
    geometry = data["xyz_mm"]
    rec = []
    for tag in sorted(set(prior["stratum"])):
        for pos in prior["xyz"][prior["stratum"]==tag][:maximum_per_stratum]:
            rec.append((str(tag),pos,"previously verified ownership"))
    candidate = data["membership"] >= 0
    for part in (0,1):
        ids = np.flatnonzero(candidate & (data["semantic"]==part))
        if not len(ids):
            continue
        xyz = geometry[ids]
        membership = data["membership"][ids]
        depth_candidate = abs(p[ids,0]-p[ids,1]) <= .18
        chosen = []
        for i,j in sorted(cKDTree(xyz).query_pairs(8.)):
            if membership[i]==membership[j] or abs(xyz[i,0]-xyz[j,0])<1.5:
                continue
            pos = (xyz[i]+xyz[j])/2
            if not any(np.linalg.norm(v-pos)<4 for v in chosen):
                chosen.append(pos)
            if len(chosen)>=maximum_per_stratum:
                break
        tag = "neighboring TP" if part==0 else "neighboring SAP"
        rec.extend((tag,v,"out-of-fit instance disagreement") for v in chosen)
        near = xyz[depth_candidate][:maximum_per_stratum]
        rec.extend(("TP/SAP ambiguity",v,"out-of-fit semantic ambiguity") for v in near)
    return rec


def build_plan(root, v33, out,cfg):
    nested = v33/"nested"
    plan = sealed(nested/"plan.json")
    actors = candidates(nested,plan)
    dataset = sealed(root/V3/"dataset.json")
    trained = v33/"dataset/training_records"
    entries = []
    with (v33/"dataset/asset_inventory.csv").open() as f:
        unused = [r for r in csv.DictReader(f) if r["unused_screened_candidate"]=="True"]
    for case in sorted(plan["roles"]["fit"]):
        source = dataset["cases"][case]
        pick = pose_source(source)
        if pick is None or not (trained/f"{case}.npz").exists():
            continue
        original, source_dir = pick
        public = Path(source["public"])
        frames = jsonl(public/"frames.jsonl")
        private = jsonl(public.parent/"privileged/annotations.jsonl")
        if len(frames)!=len(private):
            raise ValueError("Calibration archive frame mismatch")
        xyz = np.asarray([r["calibrated_contact_robot_base_mm"][:2] for r in frames])
        sampled = np.asarray([r["realized_pose_index"][:2] for r in private])
        origins = np.median(xyz - sampled[:,[1,0]]*[-1.5,1.5],axis=0)
        protocol = original/"actor_capture.yaml"
        spec = yaml.safe_load(protocol.read_text())
        raster = spec["raster"]
        card = sealed(trained/f"{case}.json")
        check(trained/f"{case}.npz",card["arrays"])
        original_data = npz(trained/f"{case}.npz")
        actor, data, seal, route = actors[case]
        if case in plan["routes"][route]["fit"]:
            raise ValueError("Hard examples require out-of-fit predictions")
        targets, used = [],set()
        for group,pos,why in ranked_targets(data,original_data,cfg["per_stratum_target_cap"]):
            # Privileged fitting experiment. Coordinates from the reference
            # dataset may guide acquisition without qualifying any new echo.
            x,z = np.rint([(pos[1]-origins[1])/1.5,(origins[0]-pos[0])/1.5]).astype(int).tolist()
            if not supported([x,z],raster["guard_origin_xz"],raster["contact_mask"]):
                continue
            for yaw in (math.pi/2,3*math.pi/4,math.pi):
                key = (x,z,yaw)
                if key in used:
                    continue
                used.add(key)
                targets.append(dict(target=[x,z,yaw],pair=len(targets), view="targeted_fit_only",arm=group,
                                    target_provenance=why))
            if len(targets)>=cfg["frame_cap"]:
                break
        if not targets:
            continue
        raster.update(waypoints=[],direct_pose_targets=targets[:cfg["frame_cap"]])
        spec["sessions"][0]["session_id"] = f"{case}-direct"
        dest = out/"plans"/case/"direct/protocol.yaml"
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(yaml.safe_dump(spec,sort_keys=False))
        digest=file_sha256(dest)
        dest.with_suffix(".sha256").write_text(f"{digest}  protocol.yaml\n")
        entries.append(dict(case=case,role="fit",arm="direct",fit_source=route, actor=seal,
                            requests=len(raster["direct_pose_targets"]),protocol=digest,
                            strata=dict(Counter(v["arm"] for v in targets)),
                            package=str(source_dir/"packages"/case),guidance=str(original/"guidance.yaml")))
        if len(entries)>=cfg["case_cap"]:
            break
    receipt(out/"capture_plan.json",dict(entries=entries, preflight_cases=[],
                method="Privileged fitting-only targeted direct renders. All new labels require observed first cortical ownership.",
                unused_screened_anatomy=unused, new_asset_preparation="Original fitting anatomies reused for the bounded pilot."))


def score_data(root,v33,incoming,out,cfg):
    out.mkdir(parents=True,exist_ok=True)
    plan = sealed(incoming/"capture_plan.json")
    nested = sealed(v33/"nested/plan.json")
    p = candidates(v33/"nested",nested)
    data = sealed(root/V3/"dataset.json")
    rules = json.loads(Path(json.loads(RASTER.read_text())["echo_rule_source"]).read_text())
    previous = v33/"dataset/training_records"
    compare = []
    for e in plan["entries"]:
        case = e["case"]
        if case not in nested["roles"]["fit"]:
            raise ValueError("Targeted capture escaped fitting partition")
        view = incoming/"full"/case/"direct"
        if not (view/"public/direct_ultrasound.npz").exists():
            compare.append(dict(case=case, valid=0, requests=e["requests"], qualified=0))
            continue
        images = npz(view/"public/direct_ultrasound.npz")["ultrasound"]
        public = [v for v in jsonl(view/"public/direct_poses.jsonl") if v["valid"]]
        depth, accepted, checkpoint, fit = detector(images,v33)
        raw = hits(images,public,rules, (depth,accepted,np.zeros_like(accepted)),.5)
        selected, owner, funnel = verify_new_echo(data["cases"][case],view,images,raw,root,rules)
        card,maps,_,route = p[case]
        xyz = raw["xyz"][selected]
        labels,levels,sides = (owner[k] for k in ("label","level","side"))
        if len(xyz):
            distance,near = cKDTree(maps["xyz_mm"]).query(xyz)
            now = maps["probability"][near]
            part = maps["semantic"][near]
            other = np.argsort(-now,axis=1)[:,:2]
            amb = (other<2).all(1) & (abs(now[:,0]-now[:,1])<=.18)
            hard = ((labels<2)&amb) | ((labels<3)&(now[:,3]>=.9)) | ((labels==3)&(now[:,:3].sum(1)>=.08)&(part<3))
            hard &= distance<=2.
        else:
            hard = np.zeros(len(xyz),bool)
        old = npz(previous/f"{case}.npz")
        join_xyz = np.vstack([old["xyz"],xyz[hard]])
        grid = np.rint(join_xyz/1.5).astype(int)
        _,indices = np.unique(grid,axis=0,return_index=True)
        is_new = np.arange(len(join_xyz)) >= len(old["xyz"])
        unique_new = int(np.sum(is_new[indices]))
        identity = np.column_stack([labels, levels, sides])
        _, instance = np.unique(identity,axis=0,return_inverse=True)
        if len(xyz):
            pair = cKDTree(xyz).query_pairs(12,output_type="ndarray")
            i,j = pair.T
            neg = pair[(labels[i]==labels[j]) & np.isin(labels[i],[0,1]) &
                       (abs(levels[i]-levels[j])==1) & (sides[i]==sides[j])]
        else:
            neg = np.empty((0,2),int)
        # Native labels establish ownership during qualification and do not
        # travel with model features; instance numbers are anonymous.
        stamp = emit(out/f"{case}.npz", xyz=xyz,part=labels,instance=instance,
                     frame=raw["frame"][selected],pixel_row=raw["row"][selected],pixel_col=raw["col"][selected],
                     hard=hard, adjacent_negative_pairs=neg)
        verified = len(indices)
        instances = max(len(np.unique(old["instance"][old["instance"]>=0])),len(np.unique(instance[hard])))
        row = dict(case=case,requests=e["requests"],valid=len(public),qualified=len(selected),
                   hard_before_dedup=int(hard.sum()),verified_new_hard=unique_new,old_qualified=len(old["xyz"]),
                   combined_unique_hard=verified, qualified_instances_lower_bound=instances,
                   raw_adjacent_negative_pairs=len(neg),eligible=verified>=64 and instances>=4)
        receipt(out/f"{case}.json",dict(receipt=row,arrays=stamp,qualification=funnel,
                      detector=checkpoint,model_b=card["model_b"],lineage=e["fit_source"],
                      verified_pose_manifest=file_sha256(view/"public/direct_poses.jsonl"),
                      training_split=nested["roles"]["fit"],acquisition="privileged virtual fitting only"))
        compare.append(row)
        print("Targeted capture",row,flush=True)
    write_csv(out/"targeted_supervision.csv",compare)
    eligible = [r["case"] for r in compare if r.get("eligible")]
    receipt(out/"gate.json",dict(eligible=eligible,required=cfg["min_eligible_anatomies"],
                unique_new_hard=sum(r.get("verified_new_hard",0) for r in compare),
                passes=len(eligible)>=cfg["min_eligible_anatomies"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","score"))
    for key in ("root","v33","incoming","out","protocol"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    cfg = json.loads(args.protocol.read_text())["hard"]
    if args.action=="plan":
        build_plan(args.root,args.v33,args.out,cfg)
    else:
        score_data(args.root,args.v33,args.incoming,args.out,cfg)


if __name__=="__main__":
    main()
