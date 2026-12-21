"""Explain archive differences without replacing the prospective batch policy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays,verified_arrays
from experiments.multi_anatomy.stage1_v40.integration.retrospective_p2.run import V17,apply_p2,domain,inputs
from experiments.multi_anatomy.stage1_v41.integration.retention import inference,read_cases
from experiments.multi_anatomy.stage1_v42.coordinator.contracts import file_hash,real_manifest,verify
from experiments.multi_anatomy.stage1_v42.integration.retrospective import detector_card,load_model,return_predictions,write_json
from workflows.multi_anatomy.stage1_landmark_v12_train import load_joint
from workflows.multi_anatomy.stage1_model_a_v2 import raw_cloud
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","v4","adapt-fit","v41","roster","output"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    ds,cases,frozen,downstream,_=inputs(args)
    frames=read_cases(args,ds,cases)
    roles={f["fold"]:f for f in real_manifest(args.roster)["folds"]}
    archive=args.v41/"integration"
    old={(int(r["fold"]),r["anatomy"]):r for r in read(archive/"p2_per_anatomy.csv") if r["method"]=="replay"}
    current={(int(r["fold"]),r["anatomy"]):r for r in read(args.output/"p2_per_case.csv")
             if r["method"]=="v41_replay" and r["policy"]=="fixed_045"}
    if set(old)!=set(current):
        raise ValueError("Archive parity cohort and fit roles differ")
    lineage=json.loads((archive/"retention_actor.json").read_text())
    pinned={(r["fold"],r["anatomy"]):r for r in lineage["results"] if r["method"]=="replay"}
    baseline=load_joint(downstream["model_b"],torch.device("cpu"))
    cfg=configuration()
    deviations=[]
    for fold,case in sorted(old):
        original, fresh=old[fold,case],current[fold,case]
        if int(original["lumbar_correct"])==int(fresh["joint"]):
            continue
        path,sha,_,_=detector_card(args,"v41_replay",roles[fold],frozen["v4_a"])
        if sha!=pinned[fold,case]["checkpoint_sha256"] or sha!=fresh["checkpoint_sha256"]:
            raise ValueError("Reused checkpoint changed")
        m=load_model(path,"v41_replay")
        _,images,rays=frames[case]
        old_rawp=archive/"actor"/f"replay-{fold}-{case}-raw.npz"
        verify(old_rawp,pinned[fold,case]["raw_hash"])
        orig_raw=arrays(old_rawp)
        fresh_rawp=args.output/"p2/v41_replay"/str(fold)/case/"fixed_045/raw.npz"
        verify(fresh_rawp,fresh["raw_sha256"])
        fresh_raw=arrays(fresh_rawp)
        codes={
            "v41_array_split": inference(m,images,rays["frame"],rays["lane"],np.arange(len(images)))[0],
            "v42_fixed_batches": return_predictions(m,"v41_replay",images,np.arange(len(images)))
        }
        ref,_=verified_arrays(args.root/V17/"evaluation"/f"{case}.npz","reference_sha256")
        out=dict(checkpoint_sha256=sha,archive_joint=int(original["lumbar_correct"]),v42_joint=int(fresh["joint"]))
        for name,values in codes.items():
            raw=raw_cloud(rays,values,.45,cfg,adaptive=False)
            actor,_=apply_p2(raw,fuse(raw,1.5),downstream,baseline)
            _,correct,_=domain(actor,ref)
            out[name]=dict(admitted=len(raw["frame"]),joint=int((correct&(ref["part"]<3)).sum()),
                exact_archive_coordinates=all(np.array_equal(raw[k],orig_raw[k]) for k in ("frame","pixel_row","pixel_col","xyz_mm")),
                exact_v42_coordinates=all(np.array_equal(raw[k],fresh_raw[k]) for k in ("frame","pixel_row","pixel_col","xyz_mm")))
        deviations.append(out)
    result=dict(scope="post-score archive reproducibility diagnostic with the fixed archive policy",
                planned_comparison_changed=False,paired_case_runs=len(current),different_joint_rows=len(deviations),
                archive_joint=sum(int(r["lumbar_correct"]) for r in old.values()),
                v42_joint=sum(int(r["joint"]) for r in current.values()),
                measured_details=deviations,source_sha256=file_hash(archive/"retention_actor.json"))
    write_json(args.output/"archive_parity.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
