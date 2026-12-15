"""Freeze a developmental split and render registered observations by event."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_multilane_motion import supported
from .stage1_landmark_v33_capture import jsonl

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_c_v35/protocol.json")
V17 = "stage1-model-b-v17-20261211"
V15 = "stage1-model-b-v15-4-20261210"
BASES = ("stage1-model-b-v10-1-20261207", "stage1-model-b-v8-1-20261206",
         "stage1-scaled-bone-surface-20261204")


def resolve(root, case):
    folders = [root/BASES[0]/"cases"/case, root/BASES[1]/"dataset", root/BASES[2]]
    for folder in folders:
        for phase in ("raster", "preflight"):
            p = folder/"prepared/schedule"/f"{case}_{phase}"/"actor_capture.yaml"
            if p.is_file():
                check(p,sealed_digest(p))
                plan = yaml.safe_load(p.read_text())
                package = folder/"packages"/case
                if not package.is_dir():
                    inventory=sealed(root/"stage1-model-b-v5-20261204/inventory.json")
                    sources=inventory["anatomies"].get(case,{}).get("assets",{})
                    choices=[]
                    for asset,digest in sources.items():
                        label=Path(asset)
                        if label.name=="combined_label_map.nii.gz" and (label.parent/"manifest.json").is_file():
                            check(label,digest)
                            choices.append(label.parent)
                    if len(choices)!=1:
                        continue
                    package=choices[0]
                return p, package, plan
    return None


def sealed_digest(p):
    return p.with_suffix(".sha256").read_text().split()[0]


def pose_pairs(raster, step, lateral_step, yaw, lane, reverse=False):
    x,z,_ = raster["home_target"]
    x = int(x) + lateral_step
    origin = raster["guard_origin_xz"]
    mask = raster["contact_mask"]
    stations = list(range(origin[1]+2,origin[1]+len(mask[0])-2,step))
    if reverse:
        stations.reverse()
    return [dict(target=[x,k,yaw], lane=lane, direction="CAUDAL" if reverse else "CRANIAL",
                 static_skip_reason=None,
                 lateral_mm=1.5*lateral_step, longitudinal_mm=1.5*(k-z))
            for k in stations if supported([x,k,yaw],origin,mask)]


def calibration(plan, public):
    """Estimate the historical public contact-grid translation from achieved poses."""
    nominal = plan["raster"]["home_target"]
    records = jsonl(public/"frames.jsonl")
    origin = []
    for record in records:
        offset = record.get("planned_home_offset_mm")
        position = record.get("calibrated_contact_robot_base_mm")
        if offset is None or position is None:
            continue
        lattice = [nominal[0]+offset[0]/1.5, nominal[1]+offset[1]/1.5]
        origin.append([position[0]+1.5*lattice[1], position[1]-1.5*lattice[0]])
    return np.median(origin,axis=0) if origin else None


def targets_for_proxy(geometry, origin, raster):
    if origin is None:
        return []
    points=[]
    for code in range(27,32):
        chords=geometry[f"geometry_{code}"]
        if not len(chords):
            continue
        midpoint = chords.mean(axis=1)
        for witness in midpoint[np.linspace(0,len(midpoint)-1,3,dtype=int)]:
            z,x = np.rint((witness[:2]-origin)/[-1.5,1.5]).astype(int)
            for dx,dz,yaw in ((0,0,math.pi),(-2,-1,math.pi-.15),(2,1,math.pi-.30)):
                target=[int(x+dx),int(z+dz),yaw]
                if supported(target,raster["guard_origin_xz"],raster["contact_mask"]):
                    points.append(dict(target=target,lane=4,direction="TARGETED",static_skip_reason=None,
                                       lateral_mm=0,longitudinal_mm=0))
    return points


def build(root, out, cfg):
    base = sealed(root/V17/"plan.json")
    d28 = {k for k,v in base["cases"].items() if v["cohort"]=="D28"}
    all_cases = [sid for role in ("fit","validation","held") for sid in cfg[role]]
    if set(all_cases)!=d28 or len(all_cases)!=len(d28):
        raise ValueError("V35 roles must partition the original D28 development cases")
    cameras = sealed(root/"stage1-model-a-v3-20261211/dataset.json")["cases"]
    entries, missing=[],{}
    for role in ("fit","validation","held"):
        for case in cfg[role]:
            source=resolve(root,case)
            if source is None:
                missing[case]="missing prepared simulator route on the locked archive"
                continue
            script, package, plan=source
            raster=plan["raster"]
            single=pose_pairs(raster,1 if role=="fit" else 2,0,math.pi,0)
            reverse=pose_pairs(raster,2 if role=="fit" else 1,2,math.pi-.07,1,True)
            targets=single+reverse
            if role=="fit":
                targets+=pose_pairs(raster,1,-3,math.pi-.20,2)
                p=root/V15/"annotations"/f"{case}.npz"
                card=sealed(p.with_suffix(".json"))
                check(p,card["arrays_sha256"])
                guided=targets_for_proxy(npz(p),calibration(plan,Path(cameras[case]["public"])),raster)
                unique={tuple(t["target"]) for t in targets}
                targets+= [t for t in guided if tuple(t["target"]) not in unique]
                targets=targets[:cfg["fit_frame_cap"]]
            arms={"direct":targets}
            if case in cfg["robot"]:
                arms["sweep"]=pose_pairs(raster,2,0,math.pi,0)+pose_pairs(raster,3,2,math.pi,1,True)
            for arm,rows in arms.items():
                spec=yaml.safe_load(script.read_text())
                if arm=="direct":
                    seen=set()
                    rows=[r for r in rows if not (tuple(r["target"]) in seen or seen.add(tuple(r["target"])))]
                    virtual=[dict(pair=i,arm="event",view="v35_transverse",sweep=r["lane"],target=r["target"])
                             for i,r in enumerate(rows)]
                    spec["raster"].update(waypoints=[],direct_pose_targets=virtual)
                else:
                    physical=[dict(id=i,**row) for i,row in enumerate(rows)]
                    spec["raster"].update(waypoints=physical,guarded_rotation_step_deg=12,rotation_action_limit=16,
                                          hold_transverse_orientation=True)
                spec["sessions"][0]["session_id"]=f"{case}-{arm}"
                dest=out/"plans"/case/arm/"protocol.yaml"
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_text(yaml.safe_dump(spec,sort_keys=False))
                digest=file_sha256(dest)
                dest.with_suffix(".sha256").write_text(f"{digest}  protocol.yaml\n")
                entries.append(dict(case=case,role=role,arm=arm,package=str(package),
                                    guidance=str(script.with_name("guidance.yaml")),requests=len(rows),protocol=digest,
                                    public_grid=file_sha256(script),
                                    targeted_frames=sum(r["lane"]==4 for r in rows)))
    receipt(out/"capture_plan.json",dict(entries=entries,missing=missing,preflight_cases=cfg["preflight"],
            split={k:cfg[k] for k in ("fit","validation","held")},source_plan=file_sha256(root/V17/"plan.json"),
            actor_inputs="Public contact grid and registered B-mode and probe poses. A/B predictions excluded from C4. "
            "Reference-guided poses only on fitting. D28 is development-exposed."))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    build(args.root,args.out,json.loads(PROTOCOL.read_text()))


if __name__=="__main__":
    main()
