"""Compare nested sets of already sealed whole-anatomy hypotheses."""

import argparse
from pathlib import Path

from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v13_data import ARMS, reference_data
from workflows.multi_anatomy.stage1_landmark_v134a_rules import key_of
from workflows.multi_anatomy.stage1_landmark_v134b_data import historical
from workflows.multi_anatomy.stage1_landmark_v134b_priors import level_counts
from workflows.multi_anatomy.stage1_landmark_v134b_run import scores_from_counts


def best_map(pool, counts):
    seen={}
    for h in pool:
        key=key_of(h)
        if key not in seen:
            seen[key]={**h,"correct":scores_from_counts(h["labels"],counts)[0]}
    best=max(seen.values(),key=lambda h:h["correct"],default={"correct":0,"source":None})
    return {"correct":best["correct"],"source":best["source"],"unique_candidates":len(seen)}


def compare(folder, sid, hist, actors):
    p=folder/"actor"/f"{sid}.json"
    check(p,actors[sid])
    cases=sealed(p)
    output={}
    for arm,case in cases.items():
        pool=case["candidate_pools"]
        baseline=[h for h in pool["before"] if h["source"]=="track-first"]
        changes=[h for h in pool["local"] if h["source"] in
                 ("local ordinal alignment","independent ordinal alignment")]
        counts=hist[arm]
        output[arm]={k:best_map(v,counts) for k,v in (
            ("old_ordinal",baseline),("with_local_ordinal",baseline+changes),
            ("verifier_pool",pool["after"]),("all_sealed",[*pool["before"],*pool["local"],*pool["after"]]))}
    return output


def audit(root,out):
    inventory=sealed(out/"inventory.json")
    final=sealed(out/"locked/configuration.json")
    check(out/"development.json",final["development_sha256"])
    runs={}
    evidence=sealed(out/"evidence.json")
    development={}
    for i,f in enumerate(inventory["folds"]):
        folder=out/f"fold-{i}"
        actors=sealed(folder/"actor_freeze.json")["actors"]
        for sid in f["validation"]:
            p=out/"fitting_evidence"/f"{sid}.json"
            check(p,evidence["anatomies"][sid]["fitting_evidence"])
            development[sid]=compare(folder,sid,sealed(p)["counts"],actors)
    runs["development"]=development
    for role in ("calibration","retrospective"):
        folder=out/"locked"/role
        stamp=sealed(folder/"actor_freeze.json")
        check(folder/"configuration.json",stamp["configuration_sha256"])
        cases={}
        for item in historical(root,out,role):
            sid=item[0]
            ref=reference_data(item[-1])
            hist={arm:{str(k):v for k,v in level_counts(item[3][arm],ref).items()} for arm in ARMS}
            cases[sid]=compare(folder,sid,hist,stamp["actors"])
        runs[role]=cases
    receipt(out/"matched_pool_audit.json",{"cohorts":runs,"selection_sha256":file_sha256(out/"locked/configuration.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    audit(a.root,a.out)
