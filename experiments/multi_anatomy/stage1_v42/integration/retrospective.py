"""Paired V42 surface and P2 replay on the frozen tracked retrospective bank."""

import argparse
from collections import defaultdict
from pathlib import Path
import json
import os

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, verified_arrays
from experiments.multi_anatomy.stage1_v40.integration.retrospective_p2.run import (
    SOURCE, V17, apply_p2, domain, inputs, native,
)
from experiments.multi_anatomy.stage1_v41.integration.retention import (
    physical_surface, read_cases, surface_target,
)
from experiments.multi_anatomy.stage1_v42.coordinator.contracts import (
    PROTOCOL, file_hash, real_manifest, role_for, verify,
)
from experiments.multi_anatomy.stage1_v42.coordinator.statistics import paired
from workflows.multi_anatomy.stage1_landmark_v12_train import load_joint
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, raw_cloud
from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse

from depth_candidates import write_csv

HISTORICAL = ("v4_a", "scratch_common", "scratch_001", "v41_replay")
NEW = ("dual_role", "replay", "replay_kl")
FIELDS = ("xyz_mm","vertex_index","semantic","membership","side","level","raw_to_fused")
PARAMS = PROTOCOL["retention"]


def write_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def detector_card(args, name, role, frozen):
    if name == "v4_a":
        return frozen, file_hash(frozen), PARAMS["frozen_threshold"], None
    fold = role["fold"]
    if name in HISTORICAL:
        schedule = "role_specific" if name == "scratch_001" else "common"
        arm = "replay100" if name == "v41_replay" else "scratch"
        path = args.v41 / "data_efficiency/fits" / schedule / "wide" / f"fold{fold:02d}_n7_r0_{arm}"
    else:
        path = args.real / "fits" / name / "seed_41017" / f"fold_{fold:02d}"
    record = path/"complete.json"
    card = json.loads(record.read_text())
    role_for(card,role)
    threshold = float(card["threshold"])
    if not 0 < threshold <= 1:
        raise ValueError("Invalid calibration threshold")
    weight = path/"best.pt"
    expected = card["checkpoint_sha256"]
    verify(weight,expected)
    return weight,expected,threshold,file_hash(record)


def load_model(path, method):
    if method in NEW:
        from experiments.multi_anatomy.stage1_v42.real.lane import load_checkpoint

        return load_checkpoint(path,method,"cuda").eval()
    model = WideSurfaceUNet().cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
    return model


@torch.inference_mode()
def return_predictions(model, name, images, starts):
    out = []
    for at in range(0,len(starts),32):
        data = np.asarray(images[starts[at:at+32]],dtype=np.float32).reshape(-1,1,200,150)
        batch = torch.from_numpy(data).cuda()
        logits = model(batch,PARAMS["simulation_protocol_route"]) if name == "dual_role" else model(batch)
        if logits.shape != (len(batch),201,150):
            raise ValueError("Categorical depth/no-return shape changed")
        out.append([t.cpu().numpy() for t in decode(logits.float().softmax(dim=1),2)])
    decoded = [np.concatenate(chunks) for chunks in zip(*out,strict=True)]
    if not all(np.isfinite(x).all() for x in decoded):
        raise ValueError("Non-finite prediction")
    return decoded


def write_p2(folder, actor, raw, card):
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"prediction.npz",**{k:actor[k] for k in FIELDS})
    np.savez_compressed(folder/"raw.npz",**raw)
    card.update(prediction_sha256=file_hash(folder/"prediction.npz"),raw_sha256=file_hash(folder/"raw.npz"))
    write_json(folder/"complete.json",card)


def evaluate_models(args):
    torch.set_num_threads(1)
    verify(args.root/SOURCE/"dataset.json",PROTOCOL["manifests"]["simulation_tracked_v3"])
    verify(args.v4/"cohort.json",PROTOCOL["manifests"]["simulation_cohort_v4"])
    source,cases,paths,downstream,lineage = inputs(args)
    if len(cases)!=PARAMS["retrospective_anatomies"]:
        raise ValueError("P2 case count changed")
    roster = real_manifest(args.roster)
    roles = {r["fold"]:r for r in roster["folds"]}
    records = read_cases(args,source,cases)
    cfg = configuration()
    if not np.isclose(cfg["voxel_mm"],PARAMS["fusion_mm"]):
        raise ValueError("Historical fusion contract changed")
    joint = load_joint(downstream["model_b"],torch.device("cpu")) if args.phase=="p2" else None
    for method in args.methods:
        slots = [-1] if method == "v4_a" else args.folds
        for slot in slots:
            weight,sha,operating,check_hash=detector_card(args,method,roles.get(slot),paths["v4_a"])
            model=load_model(weight,method)
            for case,(path,images,rays) in records.items():
                starts = (np.linspace(0,len(images)-1,PARAMS["surface_frames_per_anatomy"],dtype=int)
                          if args.phase=="surface" else np.arange(len(images)))
                if len(np.unique(starts)) != len(starts):
                    raise ValueError("Duplicate surface observations")
                base = args.output/args.phase/method/str(slot)/case
                modes = ("fixed_045","real_operating")
                identifiers = source["cases"][case]["files"]
                card = dict(method=method,fold=slot,anatomy=case,checkpoint_sha256=sha,
                            checkpoint_receipt_sha256=check_hash,frames_in_scope=len(starts),
                            source_images_sha256=identifiers["images.npy"],source_rays_sha256=identifiers["rays.npz"],
                            route=PARAMS["simulation_protocol_route"] if method=="dual_role" else None,
                            job=os.environ.get("SLURM_JOB_ID"))
                done=[]
                for mode in modes:
                    saved=base/mode/"complete.json"
                    if saved.exists():
                        record=json.loads(saved.read_text())
                        for key in ("checkpoint_sha256","source_images_sha256","source_rays_sha256","frames_in_scope"):
                            if card[key]!=record[key]:
                                raise ValueError("Previously executed row is from a different comparison")
                        done.append(mode)
                if len(done)==len(modes):
                    continue
                decoded=return_predictions(model,method,images,starts)
                if args.phase=="surface":
                    target=surface_target(args,case,path,images.shape)[starts]
                    base.mkdir(parents=True,exist_ok=True)
                    artifact=base/"predictions.npz"
                    np.savez_compressed(artifact,row=decoded[0],mass=decoded[1],none=decoded[2],index=starts)
                for mode in modes:
                    if mode in done:
                        continue
                    threshold=PARAMS["frozen_threshold"] if mode=="fixed_045" else operating
                    row=dict(**card,policy=mode,threshold=threshold)
                    if args.phase=="surface":
                        (base/mode).mkdir(exist_ok=True)
                        row.update(prediction_sha256=file_hash(artifact))
                        write_json(base/mode/"complete.json",row)
                    elif mode=="real_operating" and threshold==PARAMS["frozen_threshold"]:
                        canonical=base/"fixed_045"
                        path_=canonical/"complete.json"
                        committed=json.loads(path_.read_text())
                        for kind in ("prediction","raw"):
                            verify(canonical/f"{kind}.npz",committed[kind+"_sha256"])
                            row[kind+"_sha256"]=committed[kind+"_sha256"]
                        row["same_prediction_as"]="fixed_045"
                        (base/mode).mkdir(parents=True,exist_ok=True)
                        write_json(base/mode/"complete.json",row)
                    else:
                        raw=raw_cloud(rays,decoded,threshold,cfg,adaptive=False)
                        fused=fuse(raw,PARAMS["fusion_mm"]) if len(raw["xyz_mm"]) else {"xyz_mm":np.empty((0,3),np.float32)}
                        actor, anchor=apply_p2(raw,fused,downstream,joint)
                        row["qualified_anchor"]=bool((anchor or {}).get("anchor",{}).get("valid"))
                        write_p2(base/mode,actor,raw,row)
            print(args.phase,method,slot,len(cases),flush=True)


def scoped_records(args, mode, cases, slots):
    out=[]
    for method in (*HISTORICAL,*NEW):
        required=[-1] if method=="v4_a" else slots
        for f in required:
            for case in cases:
                for policy in ("fixed_045","real_operating"):
                    p=args.output/mode/method/str(f)/case/policy/"complete.json"
                    if not p.is_file():
                        raise FileNotFoundError(p)
                    row=json.loads(p.read_text())
                    if (row["method"],row["fold"],row["anatomy"],row["policy"])!=(method,f,case,policy):
                        raise ValueError("Prediction receipt does not match the requested observation")
                    out.append((p.parent,row))
    return out


def score_surface(args,cases,dataset,records):
    rows=[]
    target_bank={}
    for case,(path,images,_) in records.items():
        at=np.linspace(0,len(images)-1,PARAMS["surface_frames_per_anatomy"],dtype=int)
        target_bank[case] = (at, surface_target(args,case,path,images.shape)[at])
    for folder,card in scoped_records(args,"surface",cases,PARAMS["surface_role_slots"]):
        case=card["anatomy"]
        files=dataset["cases"][case]["files"]
        if (card["source_images_sha256"],card["source_rays_sha256"])!=(files["images.npy"],files["rays.npz"]):
            raise ValueError("Model surface inputs differ from the original")
        p=folder.parent/"predictions.npz"
        verify(p,card["prediction_sha256"])
        x=arrays(p)
        expected,target=target_bank[case]
        np.testing.assert_array_equal(x["index"],expected)
        rows.append(dict(**card,**physical_surface([x["row"],x["mass"],x["none"]],target,card["policy"],card["threshold"])))
    return rows


def score_p2(args,cases,dataset,records):
    references={case:verified_arrays(args.root/V17/"evaluation"/f"{case}.npz","reference_sha256")[0] for case in cases}
    transforms={case:Geometry(args.root,case,dataset["cases"][case],records[case][2]) for case in cases}
    old={}
    rows=[]
    for folder,card in scoped_records(args,"p2",cases,PARAMS["p2_role_slots"]):
        case=card["anatomy"]
        files=dataset["cases"][case]["files"]
        if (card["source_images_sha256"],card["source_rays_sha256"])!=(files["images.npy"],files["rays.npz"]):
            raise ValueError("Model P2 inputs differ from the original")
        if card["frames_in_scope"]!=len(records[case][1]):
            raise ValueError("P2 did not use all tracked frames")
        if "same_prediction_as" in card:
            folder=folder.parent/card["same_prediction_as"]
        predpath,rawpath=folder/"prediction.npz",folder/"raw.npz"
        verify(predpath,card["prediction_sha256"])
        verify(rawpath,card["raw_sha256"])
        ref=references[case]
        lum=ref["part"]<3
        actor,raw=arrays(predpath),arrays(rawpath)
        seen,correct,index=domain(actor,ref)
        if card["method"]=="v4_a":
            old[case]=seen,correct
        old_seen,old_correct=old[case]
        gain=int((correct&~old_correct&lum).sum())
        loss=int((~correct&old_correct&lum).sum())
        joint=int((correct&lum).sum())
        if joint-int((old_correct&lum).sum())!=gain-loss:
            raise ValueError("Paired gain and damage do not explain joint delta")
        shared=seen&old_seen&old_correct&lum
        unnumbered=int((actor["level"][index[seen&lum]]<=0).sum())
        hit,n=native(transforms[case],raw,actor)
        rows.append(dict(**card,joint=joint,den=int(lum.sum()),covered=int((seen&lum).sum()),
                         missing=int((~seen&lum).sum()),unnumbered=unnumbered,
                         full_joint=int(correct.sum()),full_den=len(lum),native_correct=hit,native_den=n,
                         full_gained=int((correct&~old_correct).sum()),full_damaged=int((~correct&old_correct).sum()),
                         raw_points=len(raw["xyz_mm"]),fused_points=len(actor["xyz_mm"]),
                         gained=gain,damaged=loss,retained=int((correct&old_correct&lum).sum()),
                         shared_prior=int(shared.sum()),shared_retained=int((correct&shared).sum()),
                         old_correct=int((old_correct&lum).sum())))
    base=[r for r in rows if r["method"]=="v4_a" and r["policy"]=="fixed_045"]
    if sum(r["joint"] for r in base)!=PARAMS["historical_p2_joint"] or sum(r["den"] for r in base)!=PARAMS["historical_p2_den"]:
        raise ValueError("V4 A P2 historical parity failed")
    return rows


def summarize(rows,mode):
    results = {}
    for policy in ("fixed_045","real_operating"):
        base={r["anatomy"]:r for r in rows if r["policy"]==policy and r["method"]=="v4_a"}
        for method in (*HISTORICAL,*NEW):
            group=[r for r in rows if r["policy"]==policy and r["method"]==method]
            cases=defaultdict(list)
            for row in group:
                cases[row["anatomy"]].append(row)
            if set(cases)!=set(base):
                raise ValueError("P2 aggregate missing paired case")
            metric=(lambda r:r["f1_1mm"]) if mode=="surface" else (lambda r:r["joint"]/r["den"])
            diff=[float(np.mean([metric(r) for r in cases[c]]))-metric(base[c]) for c in sorted(cases)]
            out=dict(paired=paired(diff),macro=float(np.mean([np.mean([metric(r) for r in g]) for g in cases.values()])),
                     matched_cases=len(cases),case_runs=len(group))
            if mode=="p2":
                for field in ("joint","den","full_joint","full_den","native_correct","native_den","missing","unnumbered",
                              "gained","damaged","retained","shared_prior","shared_retained","old_correct",
                              "full_gained","full_damaged","raw_points","fused_points"):
                    out[field]=sum(r[field] for r in group)
            results[policy+"_"+method]=out
    return results


def operating_contrasts(rows):
    bank = {(r["method"],r["policy"],r["fold"],r["anatomy"]):r for r in rows}

    def compare(a,ap,b,bp):
        by_case=defaultdict(list)
        count_delta=0
        fixed_total=0
        for (method,policy,fold,case),row in bank.items():
            if (method,policy)!=(a,ap):
                continue
            other=bank[b,bp,fold,case]
            if row["den"]!=other["den"] or row["source_rays_sha256"]!=other["source_rays_sha256"]:
                raise ValueError("Threshold/replay contrast used different observations")
            by_case[case].append((row["joint"]-other["joint"])/row["den"])
            count_delta+=row["raw_points"]-other["raw_points"]
            fixed_total+=row["joint"]-other["joint"]
        return dict(**paired([float(np.mean(v)) for v in by_case.values()]),
                    pooled_bin_delta=fixed_total,raw_point_delta=count_delta)

    out={method+"_cal_minus_fixed":compare(method,"real_operating",method,"fixed_045")
         for method in (*HISTORICAL,*NEW)}
    for op in ("fixed_045","real_operating"):
        out["replay_kl_minus_replay_"+op]=compare("replay_kl",op,"replay",op)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("surface","p2","grade"))
    for k in ("root","v4","adapt-fit","v41","real","roster","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--methods",nargs="+",choices=(*HISTORICAL,*NEW),default=[*HISTORICAL,*NEW])
    p.add_argument("--folds",nargs="+",type=int)
    args=p.parse_args()
    if args.phase=="grade":
        torch.set_num_threads(1)
        ds,cases,_,_,_=inputs(args)
        records=read_cases(args,ds,cases)
        for mode,scorer in (("surface",score_surface),("p2",score_p2)):
            rows=scorer(args,cases,ds,records)
            write_csv(args.output/(mode+"_per_case.csv"),rows)
            write_json(args.output/(mode+"_summary.json"),summarize(rows,mode))
            if mode=="p2":
                write_json(args.output/"p2_operating_contrasts.json",operating_contrasts(rows))
    else:
        args.folds=args.folds or PARAMS["surface_role_slots" if args.phase=="surface" else "p2_role_slots"]
        evaluate_models(args)


if __name__=="__main__":
    main()
