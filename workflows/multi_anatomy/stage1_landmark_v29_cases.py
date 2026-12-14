"""Diagnose support and relative versus absolute errors after sealed evaluation."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v29_data import BASELINES, legacy
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import fields
from .stage1_landmark_v29_summary import CASE_STUDIES
from .stage1_landmark_v92_evaluate import npz


def conditional_side(archive, z):
    index = archive["fixed_index"]
    native = np.maximum(index,0)
    part,side = archive["fixed_part"],archive["fixed_side"]
    eligible = (part<3) & (index>=0) & (z[native,0]==part)
    s = z[native,2]
    return {"correct_part_side_unresolved":int((eligible&(s<0)).sum()),
            "correct_part_side_reversed":int((eligible&np.isin(s,(0,1))&np.isin(side,(0,1))&(s!=side)).sum()),
            "correct_part_side_midline_disagreement":int((eligible&(s>=0)&(s!=side)&(~np.isin(s,(0,1))|~np.isin(side,(0,1)))).sum()),
            "correct_part_unresolved_without_G0":int((eligible&(s<0)&(archive["member"][native]<0)).sum())}


def numbering(archive, z):
    level = z[:,1]
    native = archive["native_owner"]
    qual = (native>0)&np.isin(archive["native_part"],(0,1,2))
    comparison = qual & (level>0)
    before = level[comparison]
    expected = native[comparison]
    if len(before):
        offsets = range(int(1-before.min()),int(6-before.max()))
        shift = max(offsets,key=lambda a:(np.sum(before+a==expected),-abs(a)))
        shifted = int(np.sum(before+shift==expected))
        x,y = np.unique(np.column_stack((before,expected)),axis=0,return_counts=True)
        relative_pairs = sum(int(na*nb) for (a,na),(b,nb) in combinations(zip(x,y,strict=True),2)
                             if a[1]!=b[1])
        relative_correct = sum(int(na*nb) for (a,na),(b,nb) in combinations(zip(x,y,strict=True),2)
                               if a[1]!=b[1] and a[0]-b[0]==a[1]-b[1])
    else:
        shift,shifted,relative_pairs,relative_correct = 0,0,0,0
    return {"assigned_native_qualified":len(before),"unresolved_native_qualified":int(qual.sum())-len(before),
            "best_legal_uniform_shift":shift,"uniform_shift_native_correct":shifted,
            "different_level_pairs":relative_pairs,"correct_relative_offset_pairs":relative_correct}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    v17,plan=upstream(a.root)
    summary=sealed(a.out/"results"/"summary.json")
    rows = []
    for model in ("Selected","JLong"):
        for fold,sid in phase_cases(plan,"held"):
            data=a.out/"actor"/model/fold/f"{sid}.npz"
            evaluation=a.out/"evaluator"/model/fold/f"{sid}.npz"
            info=sealed(evaluation.with_suffix(".json"))
            check(evaluation,info["arrays_sha256"])
            check(data,info["actor_sha256"])
            x,y=npz(data),npz(evaluation)
            y["member"]=x["member_A0"]
            for arm in ("A0","A1","A2","A3","A4","A4G"):
                hypo=x[arm]
                q=info["scores"][arm]
                d=numbering(y,hypo)
                pi=conditional_side(y,hypo)
                rows.append({"model":model,"sid":sid,"cohort":info["cohort"],"arm":arm,
                       "case_study":sid in CASE_STUDIES or sid in {a for a,_ in summary["worst_primary"]},
                       "previously_unresolved_level_resolved":int(((x["A0"][:,1]==0)&(hypo[:,1]>0)).sum()),
                       "previously_assigned_level_unresolved":int(((x["A0"][:,1]>0)&(hypo[:,1]==0)).sum()),
                       "semantic_changes":int((x["A0"][:,0]!=hypo[:,0]).sum()),
                       "side_changes":int((x["A0"][:,2]!=hypo[:,2]).sum()),
                       "native":q["native"],"native_den":q["native_den"],"reconstruction_loss":q["lumbar_den"]-q["matched"],
                       "part_loss_after_matching":q["matched"]-q["part"],
                       "side_loss_after_correct_part":q["part"]-q["part_side"],
                       "level_loss_after_correct_part_side":q["part_side"]-q["lumbar"],
                       "fixed_joint":q["lumbar"],"fixed_den":q["lumbar_den"],"joint_partition_ceiling":q["partition_oracle"],
                       "joint_candidate_ceiling":q.get("candidate_oracle"),"absolute_status":q.get("anchor_status"),
                       "gained_vs_A0":q["vs_A0"]["lumbar"]["gained"],"damaged_vs_A0":q["vs_A0"]["lumbar"]["damaged"],
                       **d,**pi})
    write_csv(a.out/"results"/"difficult_cases.csv",rows)
    baseline = []
    for fold,sid in phase_cases(plan,"held"):
        ref,_ = reference(v17,sid)
        for name in BASELINES:
            pred,_,_,arm,_ = legacy(a.root,a.out,v17,plan,fold,sid,name)
            lookup = {"fixed_index":ref[f"{arm}_fixed_index"],"fixed_part":ref["part"],
                      "fixed_side":ref["side"],"member":pred["membership"]}
            observed = fields(pred["semantic"],pred["level"],pred["side"])
            side = conditional_side(lookup,observed)
            baseline.append({"sid":sid,"fold":fold,"cohort":plan["cases"][sid]["cohort"],"baseline":name,**side})
    write_csv(a.out/"results"/"baseline_side.csv",baseline)
    print("Diagnostic rows",len(rows),"baseline side rows",len(baseline),flush=True)


if __name__=="__main__":
    main()
