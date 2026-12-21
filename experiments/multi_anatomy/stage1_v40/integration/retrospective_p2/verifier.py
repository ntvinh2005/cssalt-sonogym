"""Apply B2.3 on the sealed E2 retrospective subset, then score frozen P2."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from simulation_adapter import SimulationVerifier
from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, digest, verified, verified_arrays
from workflows.multi_anatomy.stage1_landmark_v12_train import load_joint
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, raw_cloud
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse
from .run import SOURCE, V17, apply_p2, compare, domain, inputs, native, save_json


MODE = "v4_a_b23"


def locked_e2(args):
    summary = json.loads((args.e2/"summary.json").read_text())
    actor = json.loads((args.e2/"actor_lock.json").read_text())
    receipt = args.e2/"lineage.json"
    verified(receipt,actor["lineage_sha256"])
    lineage = json.loads(receipt.read_text())
    if summary["anatomies"] != 12 or not lineage["archived_same_actor_smoke"]["checked"]:
        raise ValueError("E2 did not pass exact actor parity and held-scope validation.")
    return lineage, actor


def actor(args):
    torch.set_num_threads(1)
    old, lock = locked_e2(args)
    dataset, cases, paths, context, fresh = inputs(args)
    if cases != old["selected"] or fresh["pretrained_checkpoint_sha256"] != old["pretrained_checkpoint_sha256"]:
        raise ValueError("E3 does not reproduce the complete E2 case and checkpoint scope.")
    verifier = SimulationVerifier(args.verifier,"cuda")
    detector = WideSurfaceUNet().cuda().eval()
    detector.load_state_dict(torch.load(paths["v4_a"],map_location="cuda",weights_only=True))
    joint = load_joint(context["model_b"],torch.device("cpu"))
    cfg = configuration()
    output = args.output/"actor"
    output.mkdir(parents=True,exist_ok=True)
    records = {}
    for case in cases:
        before = perf_counter()
        folder = args.root/SOURCE/"supervision"/case
        for name in ("rays.npz","images.npy"):
            verified(folder/name,dataset["cases"][case]["files"][name])
        with np.load(folder/"rays.npz",allow_pickle=False) as z:
            poses = {k:z[k] for k in ("frame","lane","origin","basis")}
        images = np.load(folder/"images.npy",mmap_mode="r")
        if len(images) != len(poses["frame"]):
            raise ValueError("Raster and tracked poses are out of alignment.")
        decoded = verifier.estimate(detector,images)
        raw = raw_cloud(poses,decoded,verifier.threshold,cfg,adaptive=False)
        fused = fuse(raw,1.5) if len(raw["xyz_mm"]) else {"xyz_mm":np.empty((0,3),dtype=np.float32)}
        prediction, result = apply_p2(raw,fused,context,joint)
        out, support = output/f"{case}.npz",output/f"{case}_raw.npz"
        np.savez_compressed(out,**{key:prediction[key] for key in
                            ("xyz_mm","vertex_index","semantic","membership","level","side","raw_to_fused")})
        np.savez_compressed(support,**raw)
        records[case] = {"actor_sha256":digest(out),"raw_sha256":digest(support),
                         "paired_v4_actor_sha256":lock["arms"]["v4_a"][case]["points_sha256"],
                         "frames":len(images),"raw":len(raw["xyz_mm"]),"fused":len(fused["xyz_mm"]),
                         "qualified_anchor":bool((result or {}).get("anchor",{}).get("valid")),
                         "seconds":perf_counter()-before}
        print("B2.3 + P2",case,len(raw["xyz_mm"]),len(fused["xyz_mm"]),flush=True)
    save_json(args.output/"actor_lock.json",{"cases":records,"e2_actor_sha256":digest(args.e2/"actor_lock.json"),
        "threshold":verifier.threshold,"selector_sha256":digest(args.verifier/"simulation_selector.json"),
        "verifier_sha256":verifier.checkpoint_sha256,"v4_a_sha256":old["pretrained_checkpoint_sha256"]})


def evaluate(args):
    from workflows.multi_anatomy.stage1_model_a_v2_evaluate import Geometry
    _, lock = locked_e2(args)
    source = json.loads((args.output/"actor_lock.json").read_text())
    verified(args.e2/"actor_lock.json",source["e2_actor_sha256"])
    dataset, cases, _, _, _ = inputs(args)
    if set(cases) != set(source["cases"]):
        raise ValueError("Unexpected measured actor inventory.")
    with (args.e2/"per_anatomy.csv").open(newline="") as stream:
        paired = {(r["case"],r["arm"]):r for r in csv.DictReader(stream)}
    rows = []
    for case in cases:
        card = source["cases"][case]
        path = args.output/"actor"/f"{case}.npz"
        raw_path = args.output/"actor"/f"{case}_raw.npz"
        frozen = args.e2/"v4_a/actor"/f"{case}.npz"
        for f, key in ((path,"actor_sha256"),(raw_path,"raw_sha256"),(frozen,"paired_v4_actor_sha256")):
            verified(f,card[key])
        if card["paired_v4_actor_sha256"] != lock["arms"]["v4_a"][case]["points_sha256"]:
            raise ValueError("Paired frozen V4 prediction differs.")
        reference, _ = verified_arrays(args.root/V17/"evaluation"/f"{case}.npz","reference_sha256")
        lumbar = reference["part"] < 3
        actor = arrays(path)
        seen, correct, _ = domain(actor,reference)
        old_seen, old_correct, _ = domain(arrays(frozen),reference)
        prior = paired[case,"v4_a"]
        denom = int(lumbar.sum())
        old_match, old_hits = int((old_seen&lumbar).sum()),int((old_correct&lumbar).sum())
        if (denom,old_match,old_hits) != tuple(int(prior[k]) for k in ("lumbar_den","lumbar_matched","lumbar_correct")):
            raise ValueError("Paired frozen V4 result cannot be reproduced.")
        rays = args.root/SOURCE/"supervision"/case/"rays.npz"
        verified(rays,dataset["cases"][case]["files"]["rays.npz"])
        geo = Geometry(args.root,case,dataset["cases"][case],arrays(rays))
        n_hits, n_den = native(geo,arrays(raw_path),actor)
        shared_correct = lumbar & seen & old_seen & old_correct
        rows.append({"case":case,"arm":"v4_a","lumbar_den":denom,"lumbar_matched":old_match,
                     "lumbar_correct":old_hits,"full_den":len(lumbar),"full_correct":int(old_correct.sum()),
                     "native_joint":int(prior["native_joint"]),"native_den":int(prior["native_den"]),
                     "gained_vs_v4":0,"damaged_vs_v4":0,"shared_preserved":old_hits,"shared_prior_correct":old_hits})
        rows.append({"case":case,"arm":MODE,"lumbar_den":denom,"lumbar_matched":int((seen&lumbar).sum()),
                     "lumbar_correct":int((correct&lumbar).sum()),"full_den":len(lumbar),"full_correct":int(correct.sum()),
                     "native_joint":n_hits,"native_den":n_den,"gained_vs_v4":int((correct&~old_correct&lumbar).sum()),
                     "damaged_vs_v4":int((~correct&old_correct&lumbar).sum()),
                     "shared_preserved":int((correct&shared_correct).sum()),
                     "shared_prior_correct":int(shared_correct.sum())})
    with (args.output/"per_anatomy.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    totals = {arm:{k:sum(r[k] for r in rows if r["arm"]==arm) for k in list(rows[0])[2:]}
              for arm in ("v4_a",MODE)}
    results = {"anatomies":12,"scope":"Original retrospective V17 subset with frozen V16.4 P2",
               "fold":0,"validation_threshold":source["threshold"],"modes":totals,
               "paired_vs_frozen_v4":compare(rows,MODE,"v4_a")}
    save_json(args.output/"summary.json",results)
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("actor","evaluate"))
    for key in ("root","shared","v4","adapt-fit","output","e2","verifier"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    (actor if args.phase=="actor" else evaluate)(args)
