"""Check whether matched real/simulation replay retains P2 joint correctness."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, sealed, verified, verified_arrays
from workflows.multi_anatomy.stage1_landmark_v12_train import load_joint
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, raw_cloud
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse
from .run import SOURCE, THRESHOLD, V17, apply_p2, compare, domain, estimate, inputs, native, save_json

MODE = "replay100_fold1"


def run_inputs(args):
    dataset,cases,_,context,lineage = inputs(args)
    original = json.loads((args.e2/"actor_lock.json").read_text())
    previous = args.e2/"lineage.json"
    verified(previous,original["lineage_sha256"])
    prior = json.loads(previous.read_text())
    if prior["selected"] != cases or prior["pretrained_checkpoint_sha256"] != lineage["pretrained_checkpoint_sha256"]:
        raise ValueError("Paired V4 A scope changed.")
    mark = args.replay_fit/"complete.json"
    fit = json.loads(mark.read_text())
    if (fit["method"] != "replay100" or fit["fold"]["fold"] != 1 or fit["spec"]["simulation"] != 1.0
            or fit["initialization_sha256"] != prior["pretrained_checkpoint_sha256"]
            or fit["real_exposures"] != fit["simulation_exposures"] or fit["simulation_exposures"] <= 0):
        raise ValueError("Expected the verified matched-count lambda=1 replay checkpoint and fold.")
    bank = sealed(args.v4/"cohort.json")["fit_28"]
    if set(bank) & set(cases):
        raise ValueError("Replay simulation training ancestry includes the retrospective comparison.")
    weight = args.replay_fit/"best.pt"
    verified(weight,fit["checkpoint_sha256"])
    return dataset,cases,context,original,weight,digest(mark),len(bank)


def actor(args):
    torch.set_num_threads(1)
    dataset,cases,context,original,weight,mark,fit_count = run_inputs(args)
    detector = WideSurfaceUNet().cuda().eval()
    detector.load_state_dict(torch.load(weight,map_location="cuda",weights_only=True))
    joint = load_joint(context["model_b"],torch.device("cpu"))
    config = configuration()
    destination = args.output/"actor"
    destination.mkdir(parents=True,exist_ok=True)
    costs = {}
    for case in cases:
        start = perf_counter()
        source = args.root/SOURCE/"supervision"/case
        for name in ("images.npy","rays.npz"):
            verified(source/name,dataset["cases"][case]["files"][name])
        with np.load(source/"rays.npz",allow_pickle=False) as z:
            pose = {k:z[k] for k in ("frame","lane","origin","basis")}
        images = np.load(source/"images.npy",mmap_mode="r")
        if len(images) != len(pose["frame"]):
            raise ValueError("Public actor frame poses mismatch.")
        chosen = estimate(detector,images)
        raw = raw_cloud(pose,chosen,THRESHOLD,config,adaptive=False)
        fused = fuse(raw,1.5) if len(raw["xyz_mm"]) else {"xyz_mm":np.empty((0,3),np.float32)}
        pred,result = apply_p2(raw,fused,context,joint)
        out, measurements = destination/f"{case}.npz",destination/f"{case}_raw.npz"
        np.savez_compressed(out,**{k:pred[k] for k in
                            ("xyz_mm","vertex_index","semantic","membership","level","side","raw_to_fused")})
        np.savez_compressed(measurements,**raw)
        costs[case] = {"prediction_sha256":digest(out),"raw_sha256":digest(measurements),
                       "paired_v4_sha256":original["arms"]["v4_a"][case]["points_sha256"],
                       "raw":len(raw["xyz_mm"]),"fused":len(fused["xyz_mm"]),"frames":len(images),
                       "anchor_valid":bool((result or {}).get("anchor",{}).get("valid")),"seconds":perf_counter()-start}
        print("A4 replay + P2",case,len(raw["xyz_mm"]),len(fused["xyz_mm"]),flush=True)
    save_json(args.output/"actor_lock.json",{"cases":costs,"weight_sha256":digest(weight),
        "fit_receipt_sha256":mark,"replay_anatomies":fit_count,"simulation_fit_overlap":0,
        "frozen_threshold":THRESHOLD,"e2_actor_sha256":digest(args.e2/"actor_lock.json")})


def evaluate(args):
    from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry
    dataset,cases,_,_,_,_,_ = run_inputs(args)
    bank = json.loads((args.output/"actor_lock.json").read_text())
    verified(args.e2/"actor_lock.json",bank["e2_actor_sha256"])
    with (args.e2/"per_anatomy.csv").open(newline="") as f:
        frozen_results = {r["case"]:r for r in csv.DictReader(f) if r["arm"]=="v4_a"}
    results = []
    for case in cases:
        record = bank["cases"][case]
        p, raw = args.output/"actor"/f"{case}.npz",args.output/"actor"/f"{case}_raw.npz"
        baseline = args.e2/"v4_a/actor"/f"{case}.npz"
        for f,key in ((p,"prediction_sha256"),(raw,"raw_sha256"),(baseline,"paired_v4_sha256")):
            verified(f,record[key])
        ref,_ = verified_arrays(args.root/V17/"evaluation"/f"{case}.npz","reference_sha256")
        lum = ref["part"] < 3
        actor = arrays(p)
        present, good, idx = domain(actor,ref)
        old_present, old_good, _ = domain(arrays(baseline),ref)
        frozen = frozen_results[case]
        old_float = {key:int(frozen[key]) for key in
                     ("lumbar_den","lumbar_matched","lumbar_correct","abstained_lumbar","full_den","full_correct","native_joint","native_den")}
        assert old_float["lumbar_correct"] == int((old_good&lum).sum())
        assert old_float["lumbar_matched"] == int((old_present&lum).sum())
        shared = old_present & present & old_good & lum
        results.append(dict(case=case,arm="v4_a",**old_float,gained=0,damaged=0,
                            shared_preserved=int((old_good&lum).sum()),shared_prior_correct=int((old_good&lum).sum())))
        rays_path = args.root/SOURCE/"supervision"/case/"rays.npz"
        verified(rays_path,dataset["cases"][case]["files"]["rays.npz"])
        geo = Geometry(args.root,case,dataset["cases"][case],arrays(rays_path))
        native_hit,native_q = native(geo,arrays(raw),actor)
        abstained = int((actor["level"][idx[lum&present]]<=0).sum())
        results.append(dict(case=case,arm=MODE,lumbar_den=int(lum.sum()),lumbar_matched=int((present&lum).sum()),
            lumbar_correct=int((good&lum).sum()),abstained_lumbar=abstained,full_den=len(lum),full_correct=int(good.sum()),
            native_joint=native_hit,native_den=native_q,gained=int((good&~old_good&lum).sum()),
            damaged=int((~good&old_good&lum).sum()),shared_preserved=int((good&shared).sum()),shared_prior_correct=int(shared.sum())))
        print("Replay held score",case,flush=True)
    with (args.output/"per_anatomy.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    modes = {name:{key:sum(r[key] for r in results if r["arm"]==name) for key in tuple(results[0])[2:]}
             for name in ("v4_a",MODE)}
    summary = {"anatomies":12,"scope":"A4 replay100 fold1 with unchanged retrospective P2",
               "frozen_threshold":THRESHOLD,"modes":modes,"paired_vs_frozen_v4":compare(results,MODE,"v4_a")}
    save_json(args.output/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("actor","evaluate"))
    for key in ("root","shared","v4","adapt-fit","output","e2","replay-fit"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    (actor if args.phase=="actor" else evaluate)(args)
