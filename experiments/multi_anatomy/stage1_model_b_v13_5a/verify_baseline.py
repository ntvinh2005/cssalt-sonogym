"""Reproduce archived point, exact Oracle and matched-pool counts from measured inputs."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v13_data import reference_data
from workflows.multi_anatomy.stage1_landmark_v13_evaluate import maps
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import conditioned, perfect_mask, whole_case_oracle
from workflows.multi_anatomy.stage1_landmark_v134b_data import development, historical


def verify(source, folder, items):
    archive=sealed(folder/"configuration.json")
    freeze=sealed(folder/"actor_freeze.json")
    pages=sealed(folder/"evaluation.json")["cases"]
    result={}
    for item,ref in items:
        sid=item[0]
        if ref is None:
            ref=reference_data(item[-1])
        actor=folder/"actor"/f"{sid}.json"
        check(actor,freeze["actors"][sid])
        actor=sealed(actor)
        result[sid]={}
        for arm in ("JH","R2"):
            cloud=item[3][arm]
            mask=perfect_mask(cloud,ref)
            archived=pages[sid][arm]
            p=folder/"evaluator"/sid/f"{arm}.npz"
            check(p,archived["oracle_mask"]["sha256"])
            with np.load(p,allow_pickle=False) as data:
                for key,actual in (("vertex_index",mask.indices),("target_qualified",mask.target),
                                   ("oracle_correct_mask",mask.mask),("oracle_level",mask.levels)):
                    if not np.array_equal(actual,data[key]):
                        raise ValueError(f"Archived Oracle array differs {sid}/{arm}/{key}")
            current=actor[arm]
            values={}
            for method in ("T4","T4 statistical","T5") if arm=="JH" else ("H0","T1"):
                absolute=maps(cloud,current["rules"][method])[0]
                d=conditioned(absolute,ref,mask)
                found=(d["correct_in_oracle"]+d["outside_oracle_correct"],
                       int((mask.target & (absolute>0)).sum()),d["qualified"])
                before=archived["scores"][method]["domains"]["target_semantic"]
                if found!=tuple(before[k] for k in ("correct","assigned","qualified")):
                    raise ValueError(f"Archived metrics differ {sid}/{arm}/{method}")
                values[method]={"correct":found[0],"assigned":found[1],"qualified":found[2],
                                "correct_within_oracle":d["correct_in_oracle"]}
            pool=whole_case_oracle(cloud,current["candidate_pools"]["after"],ref,mask)["best"]
            if pool["target_correct"]!=archived["pool"]["after"]["best"]["target_correct"]:
                raise ValueError(f"Archived Candidate-Pool Oracle differs {sid}/{arm}")
            choices=archive["choices"][arm]
            head=archive["heads"][arm][choices["learned"]] if "learned" in choices else None
            trace={}
            if head and current["verifier_ranking"]["statistical"]:
                pool_sorted=current["verifier_ranking"]["statistical"]
                matrix=np.asarray([r["features"] for r in pool_sorted])
                logits=matrix@np.asarray(head["coefficients"])
                if not np.allclose(expit(logits),[r["score"] for r in pool_sorted]):
                    raise ValueError(f"Archived statistical ranking scores differ {sid}/{arm}")
                deterministic=current["verifier_ranking"]["deterministic"]
                if len(logits)>1 and len(deterministic)>1:
                    trace={"top_logit":float(logits[0]),"raw_gap":float(logits[0]-logits[1]),
                           "sigmoid_gap":float(expit(logits[0])-expit(logits[1])),
                           "deterministic_gap":deterministic[0]["score"]-deterministic[1]["score"],
                           "max_coefficient":float(np.max(np.abs(head["coefficients"]))),
                           "n_candidates":len(logits)}
            result[sid][arm]={"rules":values,"perfect":int(mask.mask.sum()),"pool":pool["target_correct"],
                              "geometry_sha256":file_sha256(p),"rank_scale":trace}
        print("Verified archived measured arrays and Oracle masks",sid,flush=True)
    return result


def run(root,source,out):
    inv=sealed(source/"inventory.json")
    cases={}
    for i,fold in enumerate(inv["folds"]):
        cases.update(verify(source,source/f"fold-{i}",development(root,source,fold["validation"],references=True)))
    cohorts={"development":cases}
    for role in ("calibration","retrospective"):
        cohorts[role]=verify(source,source/"locked"/role,((i,None) for i in historical(root,source,role)))
    receipt(out/"baseline_verified.json",cohorts)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","source","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    run(args.root,args.source,args.out)
