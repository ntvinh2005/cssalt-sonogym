"""Recompute disjoint fixed-domain failure counts for the regenerated incumbents."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import (
    arrays, index_for, score, sealed, verified, verified_arrays,
)
from workflows.multi_anatomy.stage1_landmark_v34_repair import read_map
from .publish import read
from .reconstruct import write
from .semantic import roles


def failures(actor,levels,reference):
    xyz=actor["xyz"]
    match=index_for(xyz,reference) if len(xyz) else np.full(len(reference["xyz"]),-1,dtype=int)
    mask=reference["part"]<3
    if not len(xyz):
        return {"lumbar":int(mask.sum()),"full_den":len(mask),"missing":int(mask.sum()),"part":0,
                "side":0,"unnumbered":0,"wrong_level":0,"correct":0,"full":0},np.zeros(len(mask),bool)
    measured,(part,level,side),good=score(actor,levels,match,reference)
    remaining=mask&measured&part&side
    absent=levels[match.clip(min=0)]<=0
    sizes=dict(lumbar=int(mask.sum()),full_den=len(mask),missing=int((mask&~measured).sum()),
               part=int((mask&measured&~part).sum()),side=int((mask&measured&part&~side).sum()),
               unnumbered=int((remaining&absent).sum()),wrong_level=int((remaining&~absent&~level).sum()),
               correct=int((good&mask).sum()),full=int(good.sum()))
    if sum(sizes[k] for k in ("missing","part","side","unnumbered","wrong_level","correct"))!=sizes["lumbar"]:
        raise ValueError("Error attribution is not exhaustive")
    return sizes,good


def audit(args):
    old_seal=sealed(args.official/"actor_seal.json")["maps"]
    output=[]
    for fold in roles(args.folds):
        for case in sorted(fold["test"]):
            reference,_=verified_arrays(args.reference/f"{case}.npz","reference_sha256")
            # Ref maps are never read by training, reconstruction or candidate generation.
            old,old_card=read_map(Path(old_seal[case]).with_suffix(".npz"))
            fields,baseline=failures({**old,"xyz":old["xyz_mm"]},old["levels"][0],reference)
            output.append(dict(case=case,method="historical_V34",**fields,gain=0,damage=0,
                               shared_preserved=int((baseline&(reference["part"]<3)).sum()),
                               full_gain=0,full_damage=0,full_prior_correct_retained=int(baseline.sum())))
            for detector in args.detectors:
                folder=args.out/detector/f"fold-{fold['fold']}"/"outer"
                seal=read(folder/"ancestry.json")
                signed=seal["cases"][case]
                actor=folder/"actor"/f"{case}.npz"
                verified(actor,signed["actor_sha256"])
                if set(signed["upstream_fit"])&set(fold["test"]):
                    raise ValueError("Upstream model saw a case in this comparison")
                data=arrays(actor)
                fields,correct=failures(data,data["incumbent_levels"],reference)
                lumbar=reference["part"]<3
                gain=int((correct&~baseline&lumbar).sum())
                damage=int((~correct&baseline&lumbar).sum())
                full_gain=int((correct&~baseline).sum())
                full_damage=int((~correct&baseline).sum())
                if fields["full"]-int(baseline.sum())!=full_gain-full_damage:
                    raise ValueError("Full-domain gains and damage violate accounting")
                if fields["correct"]-int((baseline&lumbar).sum()) != gain-damage:
                    raise ValueError("Fixed-mask gains and damage violate accounting")
                output.append(dict(case=case,method=detector,**fields,gain=gain,damage=damage,
                    shared_preserved=int((correct&baseline&lumbar).sum()),
                    full_gain=full_gain,full_damage=full_damage,
                    full_prior_correct_retained=int((correct&baseline).sum())))
    names=["historical_V34",*args.detectors]
    result={}
    for name in names:
        combined=Counter()
        for row in output:
            if row["method"]==name:
                combined.update({k:v for k,v in row.items() if k not in ("case","method")})
        if combined["lumbar"]!=28138 or combined["full_den"]!=82788:
            raise ValueError("Historical denominators changed")
        result[name]=dict(combined)
    if result["historical_V34"]["correct"]!=23272:
        raise ValueError("Historical V34 reproduction changed")
    historical={r["case"]:r for r in output if r["method"]=="historical_V34"}
    for method,fields in result.items():
        deltas=[(r["correct"]-historical[r["case"]]["correct"])/r["lumbar"]
                for r in output if r["method"]==method]
        fields.update(net=fields["gain"]-fields["damage"],full_net=fields["full_gain"]-fields["full_damage"],
                      historical_correct_lumbar_retention=fields["shared_preserved"]/23272.,
                      passed_99pct_historical_lumbar_retention=fields["damage"]<=232,
                      fixed_lumbar_worst_case_regression_pp=float(100*min(deltas)),
                      cases_below_20pct=sum(r["correct"]*5<r["lumbar"] for r in output if r["method"]==method))
    write(args.output,result)
    with args.private_csv.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(json_inspect(result))


def json_inspect(item):
    return {key: {k: v[k] for k in ("correct","full","missing","part","side","unnumbered","wrong_level")}
            for key,v in item.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","folds","reference","official","output","private_csv"):
        p.add_argument("--"+key.replace("_","-"),type=Path,required=True)
    p.add_argument("--detectors",nargs="+",default=["scratch","dual"])
    audit(p.parse_args())


if __name__=="__main__":
    main()
