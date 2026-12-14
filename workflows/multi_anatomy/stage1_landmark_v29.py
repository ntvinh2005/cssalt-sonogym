"""Actor-only V29 side, local partition and partial anatomical assignment."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import FOLDS, measured
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v27 import load_scene
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v29_data import legacy, lock, verify_geometry
from .stage1_landmark_v29_geometry import fit_frame, frozen_context, partition, side_labels
from .stage1_landmark_v29_prior import fit
from .stage1_landmark_v29_template import NULL, anchor_positions, choice, decode, describe, register

ARMS = ("A0","A1","A2","A3","A4","A4G","A2P","B1","B2")
MODEL_SOURCE = {"Selected":"V27","JLong":"JLong-V28"}


def labels(pred):
    side = np.where(pred["semantic"]==2,2,pred["side"])
    return np.column_stack((pred["semantic"],pred["level"],side)).astype(np.int16)


def frames(pred, card, prior, cfg):
    out = {}
    for name,bilateral in (("B1",False),("B2",True)):
        frame = fit_frame(pred["xyz_mm"],card["nodes"],card["anchors"],
                          cfg["frame"],bilateral=bilateral,depth_offsets=prior["bilateral_center_offsets"])
        local, uncertainty = frame.project(pred["xyz_mm"])
        side = side_labels(pred["semantic"],local,uncertainty)
        out[name] = frame,local,uncertainty,side
    return out


def source(root, out, v17, plan, phase, model, fold, sid):
    if phase=="fitting":
        folder, card, pred = load_scene(out,plan,"fitting",model,fold,sid)
        return pred,card,{"source":str(folder),"actor_hash":file_sha256(folder/"actor.json"),
                          "landmark":{"status":"fitting, no compatible detector-held prediction"}}
    pred,card,_,_,lineage = legacy(root,out,v17,plan,fold,sid,MODEL_SOURCE[model])
    return pred,card,lineage


def reassign_local(base, groups, moves, pred, side, retained_sacrum):
    result = base.copy()
    for j,m in moves.items():
        _, ix = groups[j]
        if retained_sacrum[ix].any():
            continue
        donor = np.flatnonzero(pred["membership"]==m["target"])
        result[ix,0] = m["part"]
        if pred["membership"][ix[0]]<0:
            levels = np.unique(base[donor,1])
            if len(levels)==1:
                result[ix,1] = levels[0]
        result[ix,2] = 2 if m["part"]==2 else np.where(pred["semantic"][ix]==2,
                                                     -1,side[ix])
    return result


def guarded(units, trial, labels0, labels1, absolute, candidates, cfg):
    chosen = trial["labels"]
    prior = units.prior_identity
    assigned = prior<NULL
    modified = chosen!=prior
    if not absolute:
        return False,"Absolute assignment remains ambiguous or unavailable"
    if np.any(assigned & (chosen==NULL)) or np.any((labels0[:,1]>0)&(labels1[:,1]==0)):
        return False,"Previously assigned support removed"
    if not modified.any() or np.array_equal(labels0,labels1):
        return False,"Same anatomical assignment"
    change = trial["baseline_objective"]["total"]-trial["objective"]["total"]
    if not np.isfinite(change) or change<cfg["solve"]["replacement_margin"]:
        return False,"Insufficient objective improvement at common template"
    if np.any((prior[modified]<NULL)&(chosen[modified]//5!=prior[modified]//5)) and not trial["start"].get("members"):
        return False,"Changed levels lack corroborating structured landmark"
    if trial["start"].get("members"):
        affected = set(units.parents[modified])
        if not affected.intersection(trial["start"]["members"]):
            return False,"Changed units lack direct support from the associated measured landmark group"
    if any(r["start"]["anchor"] is not None and r is not trial and
           r["objective"]["total"]-trial["objective"]["total"]<cfg["solve"]["absolute_margin"] and
           units.weight[(r["labels"]!=chosen)&modified].sum()>.15 for r in candidates):
        return False,"Changed assignment unstable across competing anchors"
    return True,"Affirmative geometric objective and absolute evidence on retained support"


def scene(root,out,v17,plan,phase,model,fold,sid,cfg,frame_choice=None):
    name = "actor" if phase=="held" else "fitting_actor"
    dest = out/name/model/fold/f"{sid}.npz"
    pred,card,lineage = source(root,out,v17,plan,phase,model,fold,sid)
    _,fused,mapping = measured(Path(card["reconstruction_dir"]))
    verify_geometry(pred,fused,mapping)
    prior_path = out/"priors"/f"{fold}.json"
    prior = sealed(prior_path)
    check(out/"method_lock.json",prior["method_lock"])
    started = perf_counter()
    base = labels(pred)
    candidates = frames(pred,card,prior,cfg)
    outputs = {"A0":base,"member_A0":pred["membership"],"vertex_index":pred["vertex_index"]}
    view = {}
    for name,(frame,local,unc,side) in candidates.items():
        outputs[name] = np.column_stack((base[:,:2],side)).astype(np.int16)
        view[name] = frame.describe([float(local[:,0].min()),float(local[:,0].max())])
    if phase=="fitting":
        frame_choice = "B2"
    frame,local,unc,side = candidates[frame_choice]
    outputs.update(local=local,side_uncertainty_mm=unc, A1=outputs[frame_choice])
    groups, partition_index = partition(pred, local, side, cfg["partition"])
    moves = frozen_context(pred,groups,local,side,cfg["partition"])
    reserved = np.zeros(len(side),bool)
    for a in card["anchors"]:
        if a["valid"]:
            reserved[np.asarray(a.get("vertices",[]),int)] = True
    moves = {j:m for j,m in moves.items() if not reserved[groups[j][1]].any() and
             not (pred["semantic"][groups[j][1]]==3).any()}
    outputs["A2P"] = outputs["A1"].copy()
    outputs["A2"] = reassign_local(outputs["A1"],groups,moves,pred,side,reserved)
    outputs["superpoint"] = partition_index
    outputs["member_A2P"] = np.where(pred["membership"]>=0,partition_index,-1)
    outputs["member_A2"] = outputs["member_A2P"].copy()
    for j in moves:
        outputs["member_A2"][groups[j][1]] = j
    # Assign one side per template slot; the point-level coordinate interval remains inspectable.
    original = [(int(r["id"]),np.asarray(r["vertices"],int)) for r in card["nodes"]]
    diagnostics = {}
    for arm,unitspec,context,revisable in (("A3",original,{},False),("A4",groups,moves,True)):
        units = describe(unitspec,pred,local,side,base,context,card,cfg,original=not revisable)
        starts = anchor_positions(card["anchors"],lineage.get("landmark",{}),prior,frame,units,cfg)
        sols = [register(units,prior,start,cfg) for start in starts]
        selected,absolute,reason = choice(sols,units,cfg)
        elected = sols[selected]
        paths = [decode(units,r,outputs["A1"],r["start"]["anchor"] is not None) for r in sols]
        result = decode(units,elected,outputs["A1"],absolute)
        outputs[arm] = result
        outputs[f"pool_{arm}"] = np.stack([*paths, result])
        out_member = np.full(len(side),-1,int)
        for j,(k,ix) in enumerate(zip(elected["labels"],units.vertices,strict=True)):
            if k!=NULL:
                out_member[ix]=j
        outputs[f"member_{arm}"] = out_member
        accept, why = guarded(units,elected,base,result,absolute,sols,cfg)
        diagnostics[arm] = {"selected":selected,"reason":reason,"absolute":absolute,
                            "accepted":accept,"guard":why,"trials":sols,
                            "unit_sizes":[len(x) for x in units.vertices],"original_parents":units.parents}
        if arm=="A4":
            outputs["A4G"] = result if accept else base
            outputs["member_A4G"] = out_member if accept else pred["membership"]
    sha = emit(dest,**outputs)
    receipt(dest.with_suffix(".json"),{"sid":sid,"fold":fold,"phase":phase,"model":model,
        "cohort":plan["cases"][sid]["cohort"],"arrays_sha256":sha,"source":lineage,
        "checkpoint":card["model_b"],"method_lock":file_sha256(out/"method_lock.json"),
        "prior":file_sha256(prior_path),"chosen_frame":frame_choice,"frame_selection":(
            file_sha256(out/"frame_selection.json") if phase=="held" else None),
        "frames":view,"alternatives":diagnostics,"partition_units":len(groups),"local_moves":moves,
        "measured_anchor":card["numbering"]["anchor"],"job":os.getenv("SLURM_JOB_ID"),
        "seconds":perf_counter()-started})
    print(phase,model,sid,len(groups),[(a,d["absolute"],d["accepted"]) for a,d in diagnostics.items()],
          round(perf_counter()-started,2),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("phase",choices=("lock","fit","actor","fit-actors"))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shard",type=int,default=0)
    args = parser.parse_args()
    out,root = args.out,args.root
    v17,plan = upstream(root)
    if len(sealed(out/"baseline_verified.json")["rows"]) != 44:
        raise ValueError("Baseline reproduction must precede actor implementation runs")
    cfg = lock(out)
    if args.phase=="lock":
        return
    if args.phase=="fit":
        for f in (*FOLDS,"final")[args.shard::args.workers]:
            fit(root,out,v17,plan,f,cfg)
        return
    phase = "held" if args.phase=="actor" else "fitting"
    models = cfg["experimental_models"] if phase=="held" else ("Selected",)
    routes = [(m,f,s) for m in models for f,s in phase_cases(plan,phase)]
    picked = sealed(out/"frame_selection.json") if phase=="held" else None
    if picked:
        check(out/"method_lock.json",picked["method_lock"])
    for m,f,s in routes[args.shard::args.workers]:
        scene(root,out,v17,plan,phase,m,f,s,cfg,picked["frames"][f] if picked else None)


if __name__=="__main__":
    main()
