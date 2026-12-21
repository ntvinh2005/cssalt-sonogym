"""Score the same real outer folds on matched simulator observations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from data import digest
from depth_candidates import acc, distances, fresh_totals, summarize, write_csv
from detector_architectures import NEW
from fit_temporal import TemporalDetector
from prepare_context import OFFSETS
from experiments.multi_anatomy.stage1_v40.integration.retrospective_p2.run import (
    SOURCE, V17, THRESHOLD, apply_p2, domain, inputs, native, save_json,
)
from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, sealed, verified, verified_arrays
from workflows.multi_anatomy.stage1_landmark_v12_train import load_joint
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, raw_cloud
from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse


def fold_models(args, fold, frozen, include_frozen):
    arch_dir = args.runs / "model_a_architectures"
    nested = {r["fold"]:r["architecture"] for r in json.loads((arch_dir/"nested_architecture_private.json").read_text())}
    arch = nested[fold]
    same_ids = []
    planned = {
        "finetune": (args.runs/"data_efficiency/fits/common/wide"/f"fold{fold:02d}_n7_r0_pretrained", WideSurfaceUNet),
        "replay": (args.runs/"data_efficiency/fits/common/wide"/f"fold{fold:02d}_n7_r0_replay100", WideSurfaceUNet),
        "categorical_architecture": (arch_dir/"fits/common"/arch/f"fold{fold:02d}_n7_r0_scratch", NEW[arch]),
        "five_frame": (args.runs/"temporal_detector/fits/native5"/f"fold_{fold:02d}", TemporalDetector),
    }
    if include_frozen:
        yield "V4_A", build(WideSurfaceUNet, frozen, THRESHOLD, digest(frozen))
    slots = []
    for method,(folder,factory) in planned.items():
        receipt = json.loads((folder/"complete.json").read_text())
        role = receipt["fold"] if method == "five_frame" else receipt["split"]
        same_ids.append((role["test"],role["validation"],sorted(role["train"])))
        if role["fold"] != fold or len(role["train"]) != 7 or set(role["train"]) & {role["test"],role["validation"]}:
            raise ValueError("Comparators do not use the same held human population")
        location = folder/"best.pt"
        threshold = receipt.get("threshold",receipt.get("val_selected_threshold"))
        slots.append((method, factory, location, threshold, receipt["checkpoint_sha256"]))
    if any(s != same_ids[0] for s in same_ids):
        raise ValueError("Human outer folds differ")
    for method,factory,location,threshold,sha in slots:
        yield method, build(factory,location,threshold,sha)


def build(factory, location, threshold, sha):
    verified(location,sha)
    model = factory().cuda().eval()
    model.load_state_dict(torch.load(location, weights_only=True, map_location="cuda"))
    return model,float(threshold),sha


@torch.inference_mode()
def inference(model, images, frame, lane, centers):
    values, support = [], 0
    temporal = isinstance(model,TemporalDetector)
    if temporal and (frame is None or lane is None):
        raise ValueError("Temporal transfer requires verified acquisition frame/lane records")
    for idx in np.array_split(centers, max(1,(len(centers)+31)//32)):
        x = torch.as_tensor(np.asarray(images[idx],dtype=np.float32).reshape(-1,1,200,150),device="cuda")
        if temporal:
            neighbor = np.zeros((len(idx),8,200,150),np.float32)
            support_mask = np.zeros((len(idx),8),bool)
            for shift in (-2,-1,1,2):
                column = list(OFFSETS).index(shift)
                offset = idx + shift
                s = offset.clip(0,len(images)-1)
                use = (offset==s) & (lane[idx]==lane[s]) & (frame[s]-frame[idx]==shift)
                neighbor[use,column] = np.asarray(images[s[use]],dtype=np.float32).reshape(-1,200,150)
                support_mask[use,column] = True
            support += int(support_mask.any(1).sum())
            y = model(x,torch.from_numpy(neighbor).cuda(),torch.from_numpy(support_mask).cuda(),
                      torch.zeros((len(idx),8,6),device="cuda"))
        else:
            y = model(x)
        if isinstance(y,tuple):
            y = y[-1]
        values.append([v.cpu().numpy() for v in decode(y.float().softmax(dim=1),2)])
    return [np.concatenate(group) for group in zip(*values,strict=True)],support


def physical_surface(out, labels, policy, operating):
    t = THRESHOLD if policy == "fixed_045" else operating
    total = fresh_totals()
    false_none = n_none = 0
    for truth, row, confidence, none in zip(labels,*out,strict=True):
        has_surface = (truth>=0)&(truth<200)
        marked = np.flatnonzero(has_surface)
        if not len(marked):
            continue
        ref = np.column_stack((truth[marked],marked))*.5
        accepted = (confidence>=t)&(confidence>none)&(truth>=0)
        col = np.flatnonzero(accepted)
        points = np.column_stack((row[col],col))*.5
        pred_d, ref_d = distances(points,ref,cKDTree(ref))
        acc(total,pred_d,ref_d,points,7500.)
        false_none += int((accepted&(truth==200)).sum())
        n_none += int((truth==200).sum())
    return dict(expected_none=n_none, detections_on_none=false_none, **summarize(total))


def read_cases(args, dataset, cases):
    records = {}
    for case in cases:
        path = args.root/SOURCE/"supervision"/case
        meta = dataset["cases"][case]
        names = ("images.npy","rays.npz")
        for name in names:
            verified(path/name,meta["files"][name])
        actor = arrays(path/"rays.npz")
        # The source images and calibrated execution logs must have identical frame ordering.
        images = np.load(path/"images.npy",mmap_mode="r")
        if len(images) != len(actor["frame"]):
            raise ValueError("Tracked simulated frame count mismatch")
        records[case] = (path, images, actor)
    return records


def surface_target(args, case, path, shape):
    bank = args.v4 / "banks" / "held" / case
    pass_seal = sealed(args.v4 / "held_pass.json")
    verified(bank / "seal.json", pass_seal["cases"][case])
    receipt = sealed(bank / "seal.json")
    verify_image = digest(bank / "original.npy")
    if verify_image != receipt["files"]["original.npy"] or verify_image != digest(path / "images.npy"):
        a = np.load(bank / "original.npy", mmap_mode="r")
        b = np.load(path / "images.npy", mmap_mode="r")
        verified(bank / "original.npy", receipt["files"]["original.npy"])
        np.testing.assert_array_equal(a,b)
    label = bank / "targets_original.npy"
    verified(label, receipt["files"]["targets_original.npy"])
    target = np.load(label, mmap_mode="r")
    if target.shape != (shape[0],shape[-1]):
        raise ValueError("Simulation columns do not correspond to images")
    return target


def execute(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    dataset, cases, paths, context, lineage = inputs(args)
    if set(cases) & set(sealed(args.v4/"cohort.json")["fit_28"]):
        raise ValueError("Historical replay and evaluation overlap")
    frozen = paths["v4_a"]
    joint_model = load_joint(context["model_b"],torch.device("cpu")) if args.phase=="p2" else None
    config = configuration()
    records = read_cases(args,dataset,cases)
    if args.phase == "p2":
        actor_path = args.output/"actor"
        actor_path.mkdir(exist_ok=True)
    result, details = [], []
    for fold in args.folds:
        for method,(model,operating,sha) in fold_models(args,fold,frozen,fold == args.folds[0]):
            for case,(path,images,rays) in records.items():
                t = perf_counter()
                if args.phase == "surface":
                    target = surface_target(args, case, path, images.shape)
                    starts = np.linspace(0, len(images)-1, 96, dtype=int)
                else:
                    starts = np.arange(len(images))
                decoded,neighbors = inference(model,images,rays["frame"],rays["lane"],starts)
                card = dict(fold=fold,method=method,anatomy=case,checkpoint_sha256=sha,requested_frames=len(starts),
                            frames_with_context=neighbors,seconds=perf_counter()-t,real_operating=operating)
                if args.phase=="surface":
                    for policy in ("fixed_045","real_operating"):
                        result.append(dict(**card,threshold_policy=policy,**physical_surface(decoded,target[starts],policy,operating)))
                    continue
                raw = raw_cloud(rays,decoded,THRESHOLD,config,adaptive=False)
                fused = fuse(raw,1.5) if len(raw["xyz_mm"]) else {"xyz_mm":np.empty((0,3),np.float32)}
                pred, anchor = apply_p2(raw,fused,context,joint_model)
                pred_file = actor_path/f"{method}-{fold}-{case}.npz"
                raw_file = actor_path/f"{method}-{fold}-{case}-raw.npz"
                np.savez_compressed(pred_file,**{k:pred[k] for k in ("xyz_mm","vertex_index","semantic","membership","side","level","raw_to_fused")})
                np.savez_compressed(raw_file,**raw)
                details.append(dict(**card,point_hash=digest(pred_file),raw_hash=digest(raw_file),
                                    points=str(pred_file),raw=str(raw_file),anchor_valid=bool((anchor or {}).get("anchor",{}).get("valid"))))
            print(args.phase,fold,method,len(records),flush=True)
    if args.phase == "surface":
        write_csv(args.output/"surface_per_anatomy.csv",result)
    else:
        save_json(args.output/"retention_actor.json",dict(folds=args.folds,cohort=cases,lineage=lineage,results=details))


def grade(args):
    receipt = json.loads((args.output/"retention_actor.json").read_text())
    dataset = sealed(args.root/SOURCE/"dataset.json")
    refs, geometries, baseline = {}, {}, {}
    for case in receipt["cohort"]:
        refs[case],_ = verified_arrays(args.root/V17/"evaluation"/f"{case}.npz","reference_sha256")
        rays = args.root/SOURCE/"supervision"/case/"rays.npz"
        verified(rays,dataset["cases"][case]["files"]["rays.npz"])
        geometries[case] = Geometry(args.root,case,dataset["cases"][case],arrays(rays))
    output = []
    for row in receipt["results"]:
        for path,key in ((row["points"],"point_hash"),(row["raw"],"raw_hash")):
            verified(Path(path),row[key])
        case = row["anatomy"]
        reference = refs[case]
        lum = reference["part"] < 3
        actor,raw = arrays(row["points"]),arrays(row["raw"])
        support,correct,_ = domain(actor,reference)
        if row["method"]=="V4_A":
            baseline[case] = (support,correct)
        old_seen,old_good = baseline[case]
        shared = old_good & old_seen & support & lum
        hit,possible = native(geometries[case],raw,actor)
        output.append(dict(fold=row["fold"],method=row["method"],anatomy=case,lumbar_den=int(lum.sum()),
            lumbar_correct=int((correct&lum).sum()),lumbar_matched=int((support&lum).sum()),
            full_den=len(lum),full_correct=int(correct.sum()),native_correct=int(hit),native_den=int(possible),
            gains=int((correct&~old_good&lum).sum()),damage=int((old_good&~correct&lum).sum()),
            shared_correct_retained=int((correct&shared).sum()),shared_prior_correct=int(shared.sum())))
    write_csv(args.output/"p2_per_anatomy.csv",output)
    collected=defaultdict(list)
    for r in output:
        collected[r["method"]].append(r)
    rng = np.random.default_rng(41913)
    cases = receipt["cohort"]
    indices = rng.integers(len(cases),size=(10000,len(cases)))
    results = {}
    for name,rows in collected.items():
        joined = [[r for r in rows if r["anatomy"]==key] for key in cases]
        deltas = np.array([np.mean([(r["gains"]-r["damage"])/r["lumbar_den"] for r in bunch]) for bunch in joined])
        results[name] = dict(anatomies=len(joined),real_folds=len({r["fold"] for r in rows}), evaluated_case_runs=len(rows),
                             joint=sum(r["lumbar_correct"] for r in rows),denominator=sum(r["lumbar_den"] for r in rows),
                             macro_delta=float(deltas.mean()), paired_bootstrap_ci=np.quantile(deltas[indices].mean(1),[.025,.975]).tolist())
    save_json(args.output/"p2_summary.json",results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("surface","p2","grade"))
    for key in ("root","v4","adapt-fit","runs","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--folds",nargs="+",type=int,default=list(range(9)))
    args=parser.parse_args()
    (grade if args.phase == "grade" else execute)(args)


if __name__=="__main__":
    main()
