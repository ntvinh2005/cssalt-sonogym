"""Rebuild the full learned chain on the original 12 held retrospective rasters."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from simulation_adapter import SimulationVerifier
from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, verified, verified_arrays
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import CHANNELS, SHAPE, SPACING, compound
from experiments.multi_anatomy.stage1_v40.global_vertebra.model import GlobalModel
from experiments.multi_anatomy.stage1_v40.global_vertebra.train import decode as decode_centers
from experiments.multi_anatomy.stage1_v40.integration.simulation import group_vertices
from experiments.multi_anatomy.stage1_v40.sacrum_transition.data import projection
from experiments.multi_anatomy.stage1_v40.sacrum_transition.evaluate import associate
from experiments.multi_anatomy.stage1_v40.sacrum_transition.model import AnchorNet
from experiments.multi_anatomy.stage1_v40.sacrum_transition.train import decode as decode_anchor
from workflows.multi_anatomy.stage1_landmark_v6_data import fusion_membership
from workflows.multi_anatomy.stage1_landmark_v12_train import load_joint, prediction
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, raw_cloud
from workflows.multi_anatomy.stage1_model_a_v2_actor import measurement
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse
from .run import SOURCE, V17, compare, domain, inputs, native, save_json
from .verifier import locked_e2

MODE = "complete_a3_b23_c2r_d"


def held_models(args, device):
    c_dir = args.c_root/"c2r"
    census = json.loads((args.c_root/"cache/folds.json").read_text())
    prior = json.loads(args.spacing.read_text())
    indexed = {}
    for group in census:
        k = group["fold"]
        in_fit = set(group["fit"]) | set(group["validation"])
        if in_fit & set(group["test"]):
            raise ValueError("C2R holdout leaked into fit-side roles.")
        c_point = c_dir/f"fold-{k}.pt"
        c_meta = json.loads((c_dir/f"fold-{k}_receipt.json").read_text())
        verified(c_point,c_meta["checkpoint_sha256"])
        c_record = torch.load(c_point,map_location=device,weights_only=True)
        if c_record["fold"] != group or c_meta["fold"] != group or c_record["views"] != 1:
            raise ValueError("C2R fold membership disagrees with frozen manifest.")
        if set(prior[str(k)]["train"]) != set(group["fit"]) or set(prior[str(k)]["test"]) != set(group["test"]):
            raise ValueError("Relative spacing was not estimated independently on fitting anatomies.")
        c = GlobalModel(1).to(device).eval()
        c.load_state_dict(c_record["state"])
        d_run = args.d_root/"transition"/str(k)
        d_meta = json.loads((d_run/"fit.json").read_text())
        d_point = d_run/"checkpoint.pt"
        verified(d_point,d_meta["checkpoint_sha256"])
        ds = d_meta["split"]
        if set(ds["train"]) != set(group["fit"]) or set(ds["validation"]) != set(group["validation"]) or set(ds["test"]) != set(group["test"]):
            raise ValueError("D fold must match the independent C2R fold.")
        d_record = torch.load(d_point,map_location=device,weights_only=True)
        if d_record["meta"]["split"] != ds or d_meta["channels"] != [len(CHANNELS)] * 2:
            raise ValueError("D actor view channels or fitting scope changed.")
        d = AnchorNet(d_meta["channels"],"transition").to(device).eval()
        d.load_state_dict(d_record["state"])
        for case in group["test"]:
            if case in indexed:
                raise ValueError("Multiple held-fold entries.")
            indexed[case] = (k,c,c_record["thresholds"],d,d_meta,prior[str(k)]["spacing_mm"],c_meta["checkpoint_sha256"])
    return indexed


def make_scene(raw, frames, images, context, parts_model, held, device):
    fused = fuse(raw,1.5) if len(raw["xyz_mm"]) else {"xyz_mm":np.empty((0,3),np.float32)}
    xyz = fused["xyz_mm"]
    if not len(xyz):
        integer = np.empty(0,dtype=np.int8)
        return {"xyz_mm":xyz,"semantic":integer,"side":integer,"membership":integer,
                "level":integer,"vertex_index":np.arange(0),"raw_to_fused":np.arange(0)}, {}, {"reason":"no measured cloud"}
    geometry = {"xyz":xyz,"vertex_index":np.arange(len(xyz))}
    p = prediction(geometry,context["decoder"],parts_model,torch.device("cpu"))
    mapping = fusion_membership(raw,fused,1.5)
    _, _, measured = measurement(p,raw,mapping)
    side = np.full(len(xyz),-1,np.int8)
    for row in measured["rows"]:
        side[row["vertices"]] = {None:-1,"L":0,"R":1}[row["side"]]
    middle = (np.quantile(xyz,.005,axis=0)+np.quantile(xyz,.995,axis=0))/2.
    lower = middle - SPACING*(SHAPE - 1)/2.
    views, observed, coverage = compound(images,frames,raw,mapping,p["semantic"],lower)
    x = lower[0] + SPACING*np.arange(len(observed))
    k,c,c_threshold,d,d_meta,spacing,c_sha = held
    valid_t = torch.as_tensor(observed,device=device)[None]
    with torch.inference_mode():
        c_images = torch.as_tensor(views[None,:1].astype(np.float32),device=device)
        c_prob = c(c_images).sigmoid().cpu().numpy()[0]
        d_images = tuple(projection(v)[None].to(device) for v in views)
        d_prob = d(d_images,valid_t).sigmoid().cpu().numpy()[0]
    centers, center_conf, bounds, bounds_conf = decode_centers(c_prob,x,SPACING,observed,c_threshold)
    event = decode_anchor(d_prob,observed,x,{"xyz":xyz},d_meta["threshold"],d_meta["prior_gap_mm"])
    groups, order = group_vertices(xyz,p["semantic"],centers,bounds,spacing,"boundary")
    levels, first, reason = associate(xyz,groups,order,event)
    cloud = {"xyz_mm":xyz,"semantic":p["semantic"],"side":side,"membership":groups,
             "level":levels,"vertex_index":geometry["vertex_index"],"raw_to_fused":mapping}
    traces = {"views":views,"x_mm":x,"c_probability":c_prob,"d_probability":d_prob,
              "centers_mm":centers,"center_confidence":center_conf,"boundaries_mm":bounds,
              "boundary_confidence":bounds_conf,"observed":observed}
    provenance = {"fold":k,"c2r_sha256":c_sha,"transition_sha256":d_meta["checkpoint_sha256"],
                  "groups":len(order),"reason":reason,"event":event,"anchor_group":first,**coverage}
    return cloud,traces,provenance


def actor(args):
    torch.set_num_threads(1)
    lineage, e2 = locked_e2(args)
    e3 = json.loads((args.e3/"actor_lock.json").read_text())
    verified(args.e2/"actor_lock.json",e3["e2_actor_sha256"])
    dataset, cases, paths, context, _ = inputs(args)
    if set(cases) != set(e3["cases"]) or cases != lineage["selected"]:
        raise ValueError("E8 case subset diverges from the locked E2/E3 assays.")
    device = torch.device("cuda")
    detector = WideSurfaceUNet().to(device).eval()
    detector.load_state_dict(torch.load(paths["finetune_fold0"],map_location=device,weights_only=True))
    verifier = SimulationVerifier(args.verifier,"cuda")
    model = load_joint(context["model_b"],torch.device("cpu"))
    models = held_models(args,device)
    folder = args.output/"actor"
    folder.mkdir(parents=True,exist_ok=True)
    stamps = {}
    cfg = configuration()
    for case in cases:
        before = perf_counter()
        source = args.root/SOURCE/"supervision"/case
        for name in ("images.npy","rays.npz"):
            verified(source/name,dataset["cases"][case]["files"][name])
        with np.load(source/"rays.npz",allow_pickle=False) as z:
            frames = {key:z[key] for key in ("frame","lane","origin","basis")}
        images = np.load(source/"images.npy",mmap_mode="r")
        if len(images) != len(frames["frame"]):
            raise ValueError("Calibrated public pose/image alignment differs.")
        candidate = verifier.estimate(detector,images)
        raw = raw_cloud(frames,candidate,verifier.threshold,cfg,adaptive=False)
        cloud,traces,meta = make_scene(raw,frames,images,context,model,models[case],device)
        p,r,t = folder/f"{case}.npz",folder/f"{case}_raw.npz",folder/f"{case}_stages.npz"
        np.savez_compressed(p,**cloud)
        np.savez_compressed(r,**raw)
        np.savez_compressed(t,**traces)
        stamps[case] = {"actor_sha256":digest(p),"raw_sha256":digest(r),"stage_sha256":digest(t),
                        "frames":len(images),"raw":len(raw["xyz_mm"]),"fused":len(cloud["xyz_mm"]),
                        "seconds":perf_counter()-before,**meta}
        print("Full learned",case,len(cloud["xyz_mm"]),meta["reason"],flush=True)
    save_json(args.output/"actor_lock.json",{"cases":stamps,"e2_actor_sha256":digest(args.e2/"actor_lock.json"),
        "e3_actor_sha256":digest(args.e3/"actor_lock.json"),"fold0_adapted_sha256":lineage["adapted_checkpoint_sha256"],
        "verifier_sha256":verifier.checkpoint_sha256,"selector_sha256":digest(args.verifier/"simulation_selector.json")})


def control_rows(run):
    with (run/"per_anatomy.csv").open(newline="") as f:
        return {(r["case"],r["arm"]):r for r in csv.DictReader(f)}


def evaluate(args):
    from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry
    source = json.loads((args.output/"actor_lock.json").read_text())
    verified(args.e2/"actor_lock.json",source["e2_actor_sha256"])
    verified(args.e3/"actor_lock.json",source["e3_actor_sha256"])
    controls = {**control_rows(args.e2), **{k:v for k,v in control_rows(args.e3).items() if k[1]!="v4_a"}}
    dataset, cases, _, _, _ = inputs(args)
    rows = []
    pairs = []
    e2_control = json.loads((args.e2/"actor_lock.json").read_text())
    e3_control = json.loads((args.e3/"actor_lock.json").read_text())
    for case in cases:
        card = source["cases"][case]
        path = args.output/"actor"/f"{case}.npz"
        raw_path = args.output/"actor"/f"{case}_raw.npz"
        verified(path,card["actor_sha256"])
        verified(raw_path,card["raw_sha256"])
        reference,_ = verified_arrays(args.root/V17/"evaluation"/f"{case}.npz","reference_sha256")
        p = arrays(path)
        seen,correct,index = domain(p,reference)
        rays = args.root/SOURCE/"supervision"/case/"rays.npz"
        verified(rays,dataset["cases"][case]["files"]["rays.npz"])
        geometry = Geometry(args.root,case,dataset["cases"][case],arrays(rays))
        observed_correct, observed_denom = native(geometry,arrays(raw_path),p)
        lumbar = reference["part"] < 3
        abstained = int((p["level"][index[lumbar & seen]] <= 0).sum())
        keys = ("lumbar_den","lumbar_matched","lumbar_correct","full_den","full_correct","native_joint","native_den")
        for method in ("v4_a","finetune_fold0","v4_a_b23"):
            control = controls[case,method]
            values = {key:int(control[key]) for key in keys}
            if values["lumbar_den"] != int(lumbar.sum()):
                raise ValueError("Paired reference denominator changed.")
            rows.append({"case":case,"arm":method,**values,"measured_abstentions":None})
            if method == "v4_a_b23":
                base_path = args.e3/"actor"/f"{case}.npz"
                sha = e3_control["cases"][case]["actor_sha256"]
            else:
                base_path = args.e2/method/"actor"/f"{case}.npz"
                sha = e2_control["arms"][method][case]["points_sha256"]
            verified(base_path,sha)
            has, hit, _ = domain(arrays(base_path),reference)
            if (int((has&lumbar).sum()),int((hit&lumbar).sum())) != (values["lumbar_matched"],values["lumbar_correct"]):
                raise ValueError("The comparison actor does not reproduce its sealed score.")
            shared = has & seen & lumbar
            pairs.append(dict(case=case,control=method,
                              gained=int((correct&~hit&lumbar).sum()),damaged=int((~correct&hit&lumbar).sum()),
                              shared_preserved=int((correct&hit&shared).sum()),
                              shared_prior_correct=int((hit&shared).sum()),
                              coverage_gain=int((seen&~has&lumbar).sum()),coverage_loss=int((~seen&has&lumbar).sum())))
        rows.append(dict(case=case,arm=MODE,lumbar_den=int(lumbar.sum()),lumbar_matched=int((lumbar&seen).sum()),
                         lumbar_correct=int((lumbar&correct).sum()),full_den=len(lumbar),full_correct=int(correct.sum()),
                         native_joint=observed_correct,native_den=observed_denom,measured_abstentions=abstained))
    with (args.output/"per_anatomy.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (args.output/"paired_masks_per_anatomy.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=pairs[0].keys())
        writer.writeheader()
        writer.writerows(pairs)
    masks = {name: {k:sum(p[k] for p in pairs if p["control"]==name) for k in tuple(pairs[0])[2:]}
             for name in ("v4_a","finetune_fold0","v4_a_b23")}
    modes = {}
    for arm in sorted({r["arm"] for r in rows}):
        mode = [r for r in rows if r["arm"]==arm]
        modes[arm] = {k:sum(r[k] for r in mode if r[k] is not None)
                      for k in mode[0] if k not in ("case","arm")}
        modes[arm]["anatomy_macro"] = float(np.mean([r["lumbar_correct"]/r["lumbar_den"] for r in mode]))
    result = {"scope":"12 historical retrospective simulations on unchanged fixed bins",
              "anatomies":12,"modes":modes,"paired_masks":masks,
              "association_status":dict(Counter(v["reason"] for v in source["cases"].values())),
              "numbered_scans":sum(v["reason"]=="numbered_from_measured_anchor" for v in source["cases"].values()),
              "paired":{k:compare(rows,MODE,k) for k in ("v4_a","finetune_fold0","v4_a_b23")}}
    save_json(args.output/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("actor","evaluate"))
    for key in ("root","shared","v4","adapt-fit","output","e2","e3","verifier","c-root","d-root","spacing"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    (actor if args.phase=="actor" else evaluate)(args)
