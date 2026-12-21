"""Audit held exclusions, nested architecture choices and raw prediction support."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ARCHS=("residual","shn2","resnet18_fpn")


def read(path):
    return json.loads(path.read_text())


def verify(root, manifest_path):
    dataset=read(manifest_path)
    folds={f["fold"]:f for f in dataset["folds"]}
    choices={r["fold"]:r["architecture"] for r in read(root/"nested_architecture_private.json")}
    screen=read(root/"validation_screen.json")
    assert set(choices)==set(folds)==set(range(9))
    assert screen["fold"]==1
    assert len(screen["models"])==3
    fits=0
    output_scans=0
    for name in ARCHS:
        record=root/"fits/common"/f"screen_{name}"/"fold01_n7_r0_scratch"
        screen_card=read(record/"complete.json")
        assert screen_card["split"]==folds[1] and not screen_card["outer"]
        assert sha256((record/"best.pt").read_bytes()).hexdigest()==screen_card["checkpoint_sha256"]
    for index, split in folds.items():
        qualified=[s for s in dataset["scans"] if s["subject"]==split["test"]]
        promised={s["scan"] for s in qualified}
        val=[]
        for name in ARCHS:
            fit=root/"fits/common"/name/f"fold{index:02d}_n7_r0_scratch"
            card=read(fit/"complete.json")
            assert card["split"]==split and {r["scan"] for r in card["outer"]}==promised
            assert card["updates"]==384 and card["real_exposures"]==6144
            assert sha256((fit/"best.pt").read_bytes()).hexdigest()==card["checkpoint_sha256"]
            val.append((card["validation_f1"],-card["parameters"],name))
            fits+=1
        assert max(val)[2]==choices[index]
        fit=root/"fits/common"/choices[index]/f"fold{index:02d}_n7_r0_scratch"
        for scan in qualified:
            with np.load(fit/f"{scan['scan']}.predictions.npz") as z:
                n=scan["counts"]["positive_frames"]
                assert z["probability"].shape==(n,201,150) and z["frame"].shape==(n,)
                assert (np.diff(z["frame"])>0).all()
            output_scans+=1
    return {"primary_architecture_fits":fits,"validation_only_screen_fits":3,"nested_outer_folds":len(choices),
            "qualified_held_prediction_scans":output_scans,"validated_choice_counts":dict(Counter(choices.values())),
            "matched_real_exposures_per_fit":6144,"matched_updates_per_fit":384,
            "every_nested_choice_matches_own_inner_validation_only":True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifact",type=Path)
    p.add_argument("manifest",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    report=json.dumps(verify(args.artifact,args.manifest),indent=2)+"\n"
    if args.output:
        args.output.write_text(report)
    print(report,end="")


if __name__=="__main__":
    main()
