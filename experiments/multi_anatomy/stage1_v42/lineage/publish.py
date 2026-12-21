"""Publish aggregate, checksum-bound lineage measurements without anatomy mappings."""

import argparse
from collections import Counter
import json
from pathlib import Path

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, verified
from .reconstruct import write
from .semantic import BLOCKS, blocks, roles


def read(path):
    return json.loads(path.read_text())


def measured(root, cases):
    measures={}
    for case in cases:
        d=root/"measured"/case
        order=read(d/"actor.json")
        path=d/"observations.npz"
        verified(path,order["observations_sha256"])
        stamp=read(root/"supervision"/case/"supervision.json")
        if order["observations_sha256"]!=stamp["actor_sha256"]:
            raise ValueError("Qualification and observed geometry disagree")
        measures[case]=dict(order,qualified=stamp["qualified"])
    return measures


def collect(root,folds,observed):
    n_sem=n_e2=n_actor=0
    detector_shas={v["checkpoint_sha256"] for v in observed.values()}
    counts=Counter()
    fits={}
    raw_rollup={k:sum(v[k] for v in observed.values()) for k in ("points","raw","frames","qualified")}
    for fold in folds:
        i=fold["fold"]
        folder=root/f"fold-{i}"
        for card in sorted(folder.glob("semantic/*/fit.json")):
            fit=read(card)
            verified(card.parent/"E3/checkpoint.pt",fit["checkpoint_sha256"])
            if set(fit["fit"]) & (set(fit["held"])|set(fold["test"])|set(fold["validation"])):
                raise ValueError("Published J-Long fit reaches a held anatomy")
            counts["optimizer_updates"]+=fit["updates"]
            n_sem+=1
        for card in sorted(folder.glob("relation/*.json")):
            r=read(card)
            blocked=set(r["excluded"])
            if blocked & set(r["direct_fit"]):
                raise ValueError("Published E2 classifier reaches a held anatomy")
            for case, parents in r["source_ancestry"].items():
                if set(parents["upstream_fit"])&(blocked|{case}):
                    raise ValueError("Published E2 OOF source reaches a held anatomy")
            if r["model"] is not None:
                n_e2+=1
            else:
                counts["explicit_e2_fallbacks"]+=1
            counts["e2_expected_blocks"]+=1
        scope={f"inner-{j}":set(block) for j,block in enumerate(blocks(fold))}
        scope["outer"]=set()
        for name, exclude in scope.items():
            src=folder/name
            stamp=read(src/"ancestry.json")
            if set(stamp["outer_test"])!=set(fold["test"]) or set(stamp["validation"])!=set(fold["validation"]):
                raise ValueError("Published actor fold roles disagree")
            if set(stamp["excluded_source"]) != exclude:
                raise ValueError("Incorrect scope exclusion")
            expected=set(fold["fit"]) if name!="outer" else set(observed)
            if set(stamp["cases"])!=expected:
                raise ValueError("Observed case universe changed")
            for case, receipt in stamp["cases"].items():
                candidate=src/"actor"/f"{case}.npz"
                verified(candidate,receipt["actor_sha256"])
                if set(receipt["upstream_fit"]) & ({case}|exclude|set(fold["test"])|set(fold["validation"])):
                    raise ValueError("A held case enters direct or recursive upstream fitting")
                if receipt["measured_sha256"]!=observed[case]["observations_sha256"]:
                    raise ValueError("Actor uses altered geometry")
                if name=="outer" and case in fold["test"]:
                    counts["outer_test_measured_anchor_valid"]+=int(receipt["anchor_valid"])
                    counts["outer_test_assigned_vertices"]+=receipt["assigned"]
                    counts["outer_test_actor_outputs"]+=1
            n_actor+=len(expected)
        fits[str(i)]={"fitting_arms":len(list(folder.glob("semantic/*/fit.json"))),
                      "inner_sources":BLOCKS,"fold_manifest_sha256":digest(folder/"semantic/plan.json")}
    return dict(detector_checkpoint_sha256=sorted(detector_shas),fit_counts_by_fold=fits,
                measured_totals=raw_rollup,measured_cases=len(observed),semantic_fits=n_sem,
                successfully_refit_e2=n_e2,nested_actor_cases=n_actor,**counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","folds","public"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--detectors",nargs="+",default=["scratch","dual"])
    args=p.parse_args()
    folds=roles(args.folds)
    cases=sorted(c for f in folds for c in f["test"])
    values={d:measured(args.out/d,cases) for d in args.detectors}
    first=values[args.detectors[0]]
    for key, value in values.items():
        for case in first:
            if value[case]["frame_input_sha256"]!=first[case]["frame_input_sha256"] or value[case]["frames"]!=first[case]["frames"]:
                raise ValueError(f"Changed measured image or ray observations for stream {key}")
    summary={d:collect(args.out/d,folds,values[d]) for d in args.detectors}
    source=read(args.out/"inventory.json")
    scratch=read(args.out/"scratch_receipt.json")
    write(args.public,dict(detectors=summary,split_sha256=digest(args.folds),
                           all_detectors_saw_identical_image_and_pose_observations=True,
                           scratch_training_anatomies=len(source["fit"]),scratch_training_updates=scratch["optimizer_updates"],
                           known_history_fingerprint_collisions=source["sampled_ct_or_l5_collision_with_known_prior"],
                           reserved_metadata_only=source["reserve_count"],provider_patient_crosswalk_available=False,
                           ancestor_conclusion="Direct and recursive fit identity exclusions audited; source patient aliases unresolved."))
    print("Published",summary)


if __name__=="__main__":
    main()
