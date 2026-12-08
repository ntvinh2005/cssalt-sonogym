"""Replay a budgeted rescan from synchronized, frame-indexed Model A returns."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.distance import cdist

from run_stage1_confirmation import file_sha256,read_jsonl
from .stage1_landmark_v6_data import check,fusion_membership,sealed
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v12_train import load_joint,prediction
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v13_rules import descriptors,positions,sacral_support
from .stage1_landmark_v131_evaluate import reference_domains
from .stage1_landmark_v134a_rules import key_of,label_groups,propagate
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v138_graph import cohorts,items
from .stage1_landmark_v138_run import config
from .stage1_landmark_v141 import anchor_options,directories,make_variant
from .stage1_landmark_v142 import frozen_pool
from .stage1_landmark_v143 import alternatives,choose as verify_absolute
from .stage1_multilane_clouds import fuse,read_cloud,subset

PILOT={"D28":("s1391","s1123","s0703"),"retrospective":("s1372","s1233")}
BUDGET=32
VOXEL=1.5


def inventory(root,out):
    if not (out/"development.sha256").exists():
        raise PermissionError("Freeze V14.3 before replay")
    archive,_,groups=cohorts(root)
    supply={}
    for role,ids in groups.items():
        for sid,row,_,_,_ in items(root,archive,role,ids):
            public=Path(row["public_acquisition"]) if row.get("public_acquisition") else None
            raw=Path(row["actor"])/"A_raw.npz"
            files={"raw_returns":raw.is_file(),"raw_correspondence":bool(row.get("raw_to_fused_path") and
                Path(row["raw_to_fused_path"]).is_file())}
            for name,path in (("b_mode","public/ultrasound.npz"),("poses","public/frames.jsonl"),
                              ("station_receipts","raster_commands.jsonl"),("capture_summary","summary.json")):
                files[name]=bool(public and (public.parent/path).is_file())
            supply[sid]={"cohort":role,"files":files,"public":str(public),"checkpoint":row["Model_A"]["checkpoint_sha256"],
                         "pilot":sid in PILOT.get(role,())}
    if len(supply)!=44:
        raise ValueError("Archive inventory differs from the exposed cohort")
    receipt(out/"replay_inventory.json",supply)
    print("Archive inventory",len(supply),{k:sum(r["files"][k] for r in supply.values())
                                           for k in next(iter(supply.values()))["files"]},flush=True)


class ArchiveBank:
    """Release returns by requested planned station IDs, including failed attempts."""

    def __init__(self,row):
        self.public=Path(row["public_acquisition"])
        for file,label in (("frames.jsonl","public_frames_sha256"),("ultrasound.npz","public_ultrasound_sha256")):
            check(self.public/file,row["acquisition_receipt"][label])
        folder=Path(row["actor"])
        actor=sealed(folder/"actor.json")
        check(folder/"A_raw.npz",actor["files"]["A_raw.npz"])
        check(folder/"A_fused.npz",row["cloud_sha256"])
        self.raw=read_cloud(folder/"A_raw.npz")
        self.full=read_cloud(folder/"A_fused.npz")
        self.commands={int(q["id"]):q for q in read_jsonl(self.public.parent/"raster_commands.jsonl")}
        self.frames={int(q["frame_sequence"]):q for q in read_jsonl(self.public/"frames.jsonl")}
        self.planned={i:{"lane":r["lane"],"nominal":[r["longitudinal_mm"],r["lateral_mm"]]}
                      for i,r in self.commands.items()}
        acquired=[r["frame_sequence"] for r in self.commands.values() if r["valid"]]
        if len(acquired)!=len(set(acquired)) or not set(self.raw["frame"])<=set(acquired):
            raise ValueError("Synchronized raster frame identities do not cover the Model A bank")
        for f in acquired:
            q=self.frames[f]
            if not q["image_valid"] or "actor_base_to_ee_rotation_columns" not in q or q["pixel_resolution_mm"]<=0:
                raise ValueError("A raster frame has no valid public calibration or pose")

    def reveal(self,stations):
        ids={self.commands[i]["frame_sequence"]:i for i in stations if self.commands[i]["valid"]}
        take=np.flatnonzero(np.isin(self.raw["frame"],list(ids)))
        poses={i:self.frames[f]["calibrated_contact_robot_base_mm"] for f,i in ids.items()}
        return subset(self.raw,take),take,poses


def reconstruct(raw,model,split,setup,method,threshold, *, trace=None):
    cloud=fuse(raw,VOXEL)
    scene={"xyz":cloud["xyz_mm"],"vertex_index":np.arange(len(cloud["xyz_mm"]))}
    pred=prediction(scene,split,model,torch.device("cpu"))
    membership=fusion_membership(raw,cloud,VOXEL)
    visits={"map":membership,"frame":raw["frame"],"lane":raw["lane"]}
    cfg,original,*_=config()
    x=positions(scene["xyz"],original)
    p=pred["probability"].copy()
    p[pred["semantic"]==4]=0
    initial=sacral_support(x,p,original)
    measured={"anchor":initial,"rows":descriptors(x,pred["semantic"],p,pred["membership"],visits,initial,original)}
    n=Numbering(measured,setup["prior"],*config())
    pool=n.verification_pool()
    ranked=raw_order(pool,setup["head"])
    alignments=n.candidates("local")[1]
    frac,policy=setup["policy"]
    base={"numbering":n.apply(ranked,alignments,frac*setup["margin_unit"],policy),
          "selected_raw":ranked[0]["labels"] if ranked else {},
          "raw":[h["labels"] for h in ranked],
          "propagated":[propagate(h,n.by_id,n.prior,n.cfg,n.extent,True) for h in ranked]}
    regions,anchors=anchor_options(x,pred,visits,initial,setup["prior"],original,cfg)
    result=make_variant(n,pool,ranked,base,alignments,anchors,setup) if anchors else base
    full_pool,corrected=frozen_pool({"arms":{"A1":result},"alternatives":anchors},pool,setup,n)
    evidence=alternatives(n,full_pool,result["selected_raw"],corrected)
    if method!="C0":
        h=verify_absolute(evidence,method,threshold)
        if h is not None:
            result["numbering"]=n.apply([h],[],0.,policy,anchor=corrected[h["anchor_index"]],
                                        anchors=[*n.anchors,*corrected[1:]])
            result["selected_raw"]=h["labels"]
    if trace is not None:
        trace.update(raw_anchor=initial, regions=regions, selected_raw=result["selected_raw"],
                     relative_alignments=alignments,
                     selected_anchor=result.get("selected_anchor", 0) if method == "C0"
                     else next((i for i, a in enumerate(corrected) if a == result["numbering"]["anchor"]), 0))
    return cloud,pred,membership,n,result["numbering"],full_pool,evidence,corrected


def request(planned,poses,n,numbering,pool,evidence,anchors,bank_ids):
    """Only planned station coordinates and previously acquired evidence enter selection."""
    x=np.asarray([r["median"] for r in n.rows])
    if not len(x):
        return [],{"trigger":None,"reason":"No measured anatomy from which to localize a request"}
    anchor=numbering["anchor"]
    valid=[r for r in anchors if r["valid"]]
    target=None
    label=None
    if not anchor["valid"] or (len(valid)>1 and np.ptp([r["s"] for r in valid])>14):
        # Request a measured caudal boundary neighborhood even when absolute numbering abstains.
        if anchor.get("s") is not None:
            target=[anchor["s"],anchor.get("lateral",float(np.median(x[:,1])))]
        else:
            target=np.median(x[x[:,0]<=np.quantile(x[:,0],.2)],axis=0)[:2]
        label="A"
    else:
        ambiguous=[(h,r) for h,r in evidence if r["relative_agreement"]>=.75 and
                   r["dominant_fraction"]>=.8 and r["shared_support"]>=.6 and r["groups"]>=2 and
                   (not r["anchors"] or min(p["multi_gain"] for p in r["anchors"])<.6)]
        if ambiguous:
            target=[anchor["s"]+.5*n.prior["gap"],anchor["lateral"]]
            label="B"
        elif len(pool)>1:
            competing=[(h,r) for h,r in evidence if pool[0]["score"]-h["score"]<=.35 and
                       r["shared_support"]>=.60 and r["relative_agreement"]<.75]
            if competing:
                h,_=competing[0]
                a,b=pool[0]["labels"],h["labels"]
                common=sorted(a.keys()&b.keys())
                changed=[i for i in common if any((a[i]==a[j])!=(b[i]==b[j]) for j in common)]
                if changed:
                    target=np.median([n.by_id[i]["median"] for i in changed],axis=0)[:2]
                    label="C"
    if target is None:
        return [],{"trigger":None,"reason":"No localized evidence trigger"}
    ids=sorted(poses)
    design=np.asarray([[1,*planned[i]["nominal"]] for i in ids])
    if np.linalg.matrix_rank(design)<3:
        return [],{"trigger":label,"reason":"Observed station poses cannot localize the request"}
    fit=np.linalg.lstsq(design,np.asarray([poses[i] for i in ids]),rcond=None)[0]
    target=np.asarray([-float(target[0]),float(target[1])])
    options=sorted(bank_ids)
    look=np.asarray([[1,*planned[i]["nominal"]] for i in options])@fit
    existing=np.asarray(list(poses.values()))
    distance=np.linalg.norm(look[:,:2]-target,axis=1)
    diversity=np.minimum(18.,cdist(look[:,:2],existing[:,:2]).min(axis=1))
    order=np.lexsort((options,distance-.35*diversity))
    chosen=[options[i] for i in order[:BUDGET]]
    return chosen,{"trigger":label,"region_robot_xy_mm":target.tolist(),"requested_xyz_mm":look[order[:BUDGET]].tolist()}


def replay(root,out,role,sid):
    archive,inv,groups=cohorts(root)
    if sid not in PILOT.get(role,()) or sid not in groups[role]:
        raise PermissionError("Replay anatomy is outside the frozen pilot")
    lock=sealed(out/"development.json")
    a=next(items(root,archive,role,[sid]))
    _,row,_,_,args=a
    bank=ArchiveBank(row)
    initial_ids=sorted(i for i,r in bank.planned.items() if r["lane"]%3!=1)
    withheld=set(bank.planned)-set(initial_ids)
    initial_raw,initial_index,poses=bank.reveal(initial_ids)
    fold=next((i for i,v in enumerate(inv["folds"]) if sid in v["validation"]),None)
    _,source,_=directories(root,role,fold)
    setup=sealed(source/"S2/configuration.json")
    method=lock["selected"]
    threshold=lock["historical_thresholds"].get(method) if role!="D28" else sealed(
        out/f"fold-{fold}/actor_freeze.json")["thresholds"].get(method)
    model=load_joint(root/"stage1-model-b-v13-9-20261208/models/J-Long/J1/checkpoint.pt",torch.device("cpu"))
    torch.set_num_threads(1)
    dest=out/"replay"/sid
    t=perf_counter()
    d0=reconstruct(initial_raw,model,args[3],setup,method,threshold)
    initial_seconds=perf_counter()-t
    chosen,trace=request(bank.planned,poses,d0[3],d0[4],d0[5],d0[6],d0[7],withheld)
    control=sorted(withheld)[:len(chosen)]
    if len(chosen)!=len(set(chosen)) or not set(chosen)<=withheld:
        raise ValueError("Adaptive request exceeded its unrevealed station bank")
    receipt(dest/"request.json",{"role":role,"initial":initial_ids,"D1":control,"D2":chosen,
              "budget":BUDGET,"initial_valid_contacts":poses,"trigger":trace,
              "planned":bank.planned,"development_sha256":file_sha256(out/"development.json")})
    products={"D0":(d0,initial_index,poses,initial_seconds)}
    for arm,stations in (("D1",control),("D2",chosen),("D3",sorted(withheld))):
        if not stations:
            products[arm]=(d0,initial_index,poses,0.)
            continue
        started=perf_counter()
        raw,ids,observed=bank.reveal(sorted(set(initial_ids)|set(stations)))
        products[arm]=(reconstruct(raw,model,args[3],setup,method,threshold),ids,observed,perf_counter()-started)
    for arm,(product,ids,observed,elapsed) in products.items():
        cloud,pred,index,_,result,*_=product
        levels=maps(pred,result)[0]
        payload=emit(dest/"actor"/f"{arm}.npz",xyz_mm=cloud["xyz_mm"],level=levels,semantic=pred["semantic"],
                     vertex_index=pred["vertex_index"],membership=pred["membership"],raw_index=ids,raw_to_fused=index,
                     frame=cloud["frame"],lane=cloud["lane"])
        receipt(dest/"actor"/f"{arm}.json",{"anchor":result["anchor"],"selected_L5":result["first_level"],
                 "contacts":observed,"model_seconds":elapsed,"sha256":payload})
        if arm in ("D1","D2"):
            extra=np.isin(ids,initial_index,invert=True)
            emit(dest/"actor"/f"{arm}_revealed.npz",xyz_mm=bank.raw["xyz_mm"][ids[extra]],
                 frame=bank.raw["frame"][ids[extra]],lane=bank.raw["lane"][ids[extra]])
    if not np.array_equal(products["D3"][0][0]["xyz_mm"],bank.full["xyz_mm"]):
        raise ValueError("Full replay did not reproduce original Model A fusion positions")
    # References open only after every request and actor map has been sealed.
    ref=reference_data(args)
    full_map=fusion_membership(bank.raw,bank.full,VOXEL)
    q=reference_domains(ref)["target_semantic"][full_map]
    truth=ref["owner"][full_map]
    initial_member=np.zeros(len(q),bool)
    initial_member[initial_index]=True
    before=np.zeros(len(q),bool)
    results={}
    for arm,(product,ids,observed,elapsed) in products.items():
        cloud,pred,index,_,result,*_=product
        actual=maps(pred,result)[0][index]
        correct=q[ids]&(actual==truth[ids])
        if arm=="D0":
            before[ids]=correct
        old=initial_member[ids]
        def counts(mask):
            return {"qualified":int(np.sum(q[ids]&mask)),"correct":int(np.sum(correct&mask)),
                    "assigned":int(np.sum(q[ids]&mask&(actual>0)))}
        first=result["first_level"]
        first_ids=[r["id"] for r in result["clusters"] if r["level"]==5 and r["relative"]==1]
        first_points=q[ids]&np.isin(pred["membership"][index],first_ids)
        right_l5=bool(first==5 and np.any(first_points) and np.mean(truth[ids[first_points]]==5)>=.5)
        results[arm]={"initial":counts(old),"new":counts(~old),"all":counts(np.ones(len(ids),bool)),
            "original_preserved":int(np.sum(correct&before[ids])),"original_damaged":int(before.sum()-np.sum(correct&before[ids])),
            "qualified_voxels":int(len(np.unique(full_map[ids[q[ids]]]))),"vertices":len(cloud["xyz_mm"]),
            "valid_supplement_frames":len(set(observed)-set(poses)),
            "valid_anchor":result["anchor"]["valid"],"anchor_s":result["anchor"].get("s"),
            "anchor_profiles":result["anchor"].get("profiles_agreeing",0),"first_level":first,
            "L5_observed":bool(np.any(q[ids]&(truth[ids]==5))),"correct_L5":right_l5,
            "seconds":elapsed}
        reference=np.zeros(len(cloud["xyz_mm"]),np.int8)
        reference[index[q[ids]]]=truth[ids[q[ids]]]
        emit(dest/"evaluator"/f"{arm}.npz",reference_level=reference,
             stable_raw_indices=ids,raw_reference=truth[ids],qualified=q[ids])
        product[3].clear()
    receipt(dest/"evaluation.json",{"role":role,"matched_attempts":len(chosen),"trigger":trace["trigger"],
                                     "initial_valid_frames":len(poses),"arms":results})
    print("Replay",sid,trace["trigger"],len(chosen),{a:(r["initial"]["correct"],r["new"]["correct"],
          r["valid_supplement_frames"]) for a,r in results.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("inventory","replay"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--role",choices=tuple(PILOT))
    p.add_argument("--anatomy")
    a=p.parse_args()
    if a.stage=="inventory":
        inventory(a.root,a.out)
    else:
        replay(a.root,a.out,a.role,a.anatomy)
