"""Seal controlled anatomical association results before retrospective comparison."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_data import ARMS
from .stage1_landmark_v13_rules import descriptors as frozen_descriptors
from .stage1_landmark_v131_run import cluster_score, original_case
from .stage1_landmark_v132_evaluate import compare, engineering, measure, paired_targets
from .stage1_landmark_v132_rules import descriptors, tracks
from .stage1_landmark_v132_run import (
    check_counts, context, parameters, perfect_levels, relative_oracle, score_case, start_oracle, write_csv,
)
from .stage1_landmark_v133_data import PROTOCOL, archive, archived_case, scenes
from .stage1_landmark_v133_evaluate import association_context, score, summary
from .stage1_landmark_v133_rules import solve_arm

CORE=("C1","C2","C3","C4")
ABLATIONS=tuple(f"C1/{m}" for m in ("longitudinal","lateral","3d","extent","neighbor"))
METHODS=("B0","B3","Anchor",*CORE,"C4/best",*ABLATIONS)


def state(root,out):
    old,original,fit,_=parameters(root)
    return read_json(PROTOCOL),old,original,fit,sealed(out/"priors.json")


def source_check(out):
    lineage=sealed(out/"source_manifest.json")
    for path,digest in lineage["sha256"].items():
        check(Path(path),digest)
    relations=sealed(out/"priors.json")
    if set(relations["fitting_anatomies"])!=set(lineage["roles"]["fitting"]):
        raise ValueError("Fitting relation IDs disagree with the source manifest")
    for path,digest in relations["sources"].items():
        check(Path(path),digest)


def case_inputs(item,root,cfg,old,original,fit,allowed=ARMS):
    existing=archived_case(root,item[0])
    prepared=context(item,root,old,original,fit)
    parent=root/"stage1-model-b-v13-1-20261207"
    path=parent/"actor"/f"{item[0]}.json"
    check(path,sealed(parent/"actor_freeze.json")["actors"][item[0]])
    archived_anchors=sealed(path)
    inputs={}
    for arm in allowed:
        d=prepared[arm]
        source=existing[arm]["rules"]
        archived={"B0":source["B4"],"B3":source["B3"],"Anchor":source["B0"]}
        raw_anchor=archived["Anchor"]["anchor"]
        # V13.1's actor artifacts preserve S0 separately from the archived B1 corrected edge.
        original_anchor=archived_anchors[arm]["rules"]["B0"]["anchor"]
        options=[{**d["anchor"],"source":"S1"},{**original_anchor,"source":"Original"}]
        if not np.isclose(d["anchor"].get("s") or 0,raw_anchor.get("s") or 0):
            raise ValueError("The successful S1 edge changed")
        inputs[arm]={**d, "archived":archived,"anchor_hypotheses":options,
                     "geometry_cache":(tracks(d["rows"],fit["prior"],old),{})}
    return inputs


def infer(case,old,cfg,prior,priors,name,margin,details=True):
    if name in case["archived"]:
        return case["archived"][name]
    arm,_,mode=name.partition("/")
    best=mode=="best"
    mode="extent" if mode in ("","best","calibrated") else mode
    result=solve_arm(case["rows"],case["anchor"],prior,old,cfg,priors,arm,mode=mode,margin=margin,
                    best=best,shared=case["geometry_cache"],details=details)
    return {**result,"anchor_candidates":case["anchor_hypotheses"]}


def rank(rows,baseline,preservation,cfg):
    targets=[r["domains"]["target_semantic"] for r in rows]
    base=[r["domains"]["target_semantic"] for r in baseline]
    total=sum(x["qualified"] for x in targets)
    correct=sum(x["correct"] for x in targets)
    base_correct=sum(x["correct"] for x in base)
    worst=min(x["correct"]/x["qualified"] for x in targets)
    base_worst=min(x["correct"]/x["qualified"] for x in base)
    damaged=sum(x["previously_correct_damaged"] for x in preservation)
    strict=sum(r["numbered_50"] for r in rows)
    high=sum(r["numbered_75"] for r in rows)
    allowed=(engineering(rows)["pass"] and damaged<=cfg["max_calibration_correct_damage"]*base_correct
             and strict>=sum(r["numbered_50"] for r in baseline) and high>=sum(r["numbered_75"] for r in baseline)
             and (correct-base_correct>=cfg["minimum_calibration_correct_gain"]*total
                  or (worst-base_worst>=cfg["minimum_calibration_worst_gain"] and correct>=base_correct)))
    severe=sum(x["correct"]/x["qualified"]<.20 for x in targets)
    return (allowed,-severe,worst,correct,-damaged,strict,high)


def selection(cases,cfg,omit=None):
    known=[r for sid,r in cases.items() if sid!=omit]
    baseline=[r["B0"] for r in known]
    ranked=[]
    for method in CORE:
        for margin in cfg["margin_grid"]:
            key=f"{method}@{margin}"
            rows=[r[key] for r in known]
            ranked.append((rank([r["score"] for r in rows],baseline,[r["preservation"] for r in rows],cfg),
                           method,margin))
    ranking,candidate,margin=max(ranked)
    candidate_key=candidate if margin==cfg["margin_grid"][0] else f"{candidate}/calibrated"
    return {"arm":"R2","method":candidate_key if ranking[0] else "B0","candidate_arm":"R2",
            "candidate_method":candidate_key,"candidate_core_method":candidate,
            "margin":margin,"comparison_margin":cfg["margin_grid"][0],"rank":ranking}


def hashes():
    path=Path(__file__).parent
    files=[PROTOCOL,*[path/f"stage1_landmark_v133_{n}.py" for n in ("data","priors","rules","run","evaluate")],
           path/"stage1_landmark_v132_rules.py"]
    return {str(f):file_sha256(f) for f in files}


def select(root,out):
    source_check(out)
    cfg,old,original,fit,priors=state(root,out)
    cases={}
    for item in scenes(root,"calibration"):
        _,_,ref,reference=score_case(item,original)
        case=case_inputs(item,root,cfg,old,original,fit,("R2",))["R2"]
        actor=item[3]["R2"]
        base=cluster_score(actor,ref)
        prior=fit["prior"]
        aux=association_context(case["rows"],actor,ref,prior,old)
        scores={"B0":score(actor,case["archived"]["B0"],ref,base,reference,aux)}
        for method in CORE:
            for margin in cfg["margin_grid"]:
                result=infer(case,old,cfg,prior,priors,method,margin)
                scores[f"{method}@{margin}"]={"score":score(actor,result,ref,base,reference,aux),
                    "preservation":compare(actor,case["archived"]["B0"],result,ref,base)}
        cases[item[0]]=scores
        print("Calibration",item[0],flush=True)
    decision=selection(cases,cfg)
    names=("source_manifest","priors","relation_discrimination","calibration")
    previous=out/"selection_before_margin_matching.json"
    if previous.is_file():
        archived=sealed(previous)
        if (archived["candidate_method"],archived["margin"])!=(decision["candidate_core_method"],decision["margin"]):
            raise ValueError("The control-margin correction changed the calibration candidate")
        names+=("selection_before_margin_matching",)
    receipt(out/"calibration.json",{"cases":cases,"leave_one_calibration_out":{
        sid:selection(cases,cfg,sid) for sid in cases}})
    lock={**decision,"code":hashes(),"inputs":{n:file_sha256(out/f"{n}.json") for n in names},
          "selection_rule":"Promote only with engineering gates, preserved structure counts and correct assignments, and a bounded accuracy gain on R2 calibration. Rank by severe-case count, worst anatomy, correct vertices, preservation and structures."}
    receipt(out/"selection.json",lock)
    print("Selected",decision,flush=True)


def frozen(root,out):
    lock=sealed(out/"selection.json")
    for path,digest in lock["code"].items():
        check(Path(path),digest)
    for n,digest in lock["inputs"].items():
        check(out/f"{n}.json",digest)
    return lock,state(root,out)


def comparison_methods(lock):
    return tuple(dict.fromkeys((*METHODS, lock["candidate_method"])))


def seal_actors(root,out):
    lock,(cfg,old,original,fit,priors)=frozen(root,out)
    stamps={}
    for role in ("calibration","retrospective"):
        for item in scenes(root,role):
            sid=item[0]
            cases=case_inputs(item,root,cfg,old,original,fit)
            output={arm:{"descriptors":case["rows"],
                         "rules":{m:infer(case,old,cfg,fit["prior"],priors,m,
                                     lock["margin"] if m==lock["candidate_method"] else lock["comparison_margin"])
                                  for m in comparison_methods(lock)}}
                    for arm,case in cases.items()}
            path=out/"actor"/f"{sid}.json"
            receipt(path,output)
            stamps[sid]=file_sha256(path)
            print("Actor sealed",role,sid,flush=True)
    receipt(out/"actor_freeze.json",{"actors":stamps,"selection_sha256":file_sha256(out/"selection.json")})


def interventions(x,visits,actor,item,ref,reference,original,prior,old,cfg,priors,method,margin,aux):
    # The Oracle interventions compare the calibration-designated new actor even when B0 is retained.
    raw=item["rules"][method]
    method=method.split("/")[0]
    rows=item["descriptors"]
    anchor=raw["anchor"]
    reference_anchor={**reference,"source":"Reference edge","uncertainty_mm":0.}
    start=start_oracle(x,ref,prior)
    groups=relative_oracle(rows,actor,ref)
    truth=ref["truth"]
    qualified=truth>=0
    sem=actor["semantic"].copy()
    sem[qualified]=ref["part"][qualified]
    pp=actor["probability"].copy()
    pp[qualified]=0
    pp[np.flatnonzero(qualified),sem[qualified]]=1
    clean={**actor,"semantic":sem,"probability":pp,"membership":np.where(qualified,truth,-1)}
    clean_rows=descriptors(frozen_descriptors(x,sem,pp,clean["membership"],visits,anchor,original),prior,old)
    def run(current_rows,current_anchor,**kwargs):
        return solve_arm(current_rows,current_anchor,prior,old,cfg,priors,method,margin=margin,details=False,**kwargs)

    association_arm="C3" if method=="C2" else method
    results={
        "A":(actor,run(rows,reference_anchor)),
        "Start":(actor,run(rows,anchor,start=start)),
        "Relative":(actor,run(rows,anchor,oracle_nodes=groups)),
        "A+Relative":(actor,run(rows,reference_anchor,oracle_nodes=groups)),
        "Start+Relative":(actor,run(rows,anchor,oracle_nodes=groups,start=start)),
        "C":(clean,run(clean_rows,anchor)),
        "Compatibility":(actor,solve_arm(rows,anchor,prior,old,cfg,priors,association_arm,margin=margin,
                                         oracle_owners=aux[0],details=False)),
        "Perfect":(actor,perfect_levels(raw,actor,ref)),
    }
    if method=="C2":
        results["Compatibility control"]=(actor,solve_arm(rows,anchor,prior,old,cfg,priors,association_arm,
                                         margin=margin,details=False))
    return {k:{"numbering":r,"score":measure(cloud,r,ref,cluster_score(cloud,ref),reference),
               "reference_membership":cloud is clean} for k,(cloud,r) in results.items()}


def evaluate(root,out):
    lock,(cfg,old,original,fit,priors)=frozen(root,out)
    permission=sealed(out/"actor_freeze.json")
    check(out/"selection.json",permission["selection_sha256"])
    prior=fit["prior"]
    methods=comparison_methods(lock)
    cases,transitions,oracles={},{},{}
    for role in ("calibration","retrospective"):
        cases[role]={}
        for item in scenes(root,role):
            sid=item[0]
            loc=out/"actor"/f"{sid}.json"
            check(loc,permission["actors"][sid])
            payload=sealed(loc)
            x,visits,ref,reference=score_case(item,original)
            scores,revisions,offline={},{},{}
            for arm,arm_data in payload.items():
                actor=item[3][arm]
                base=cluster_score(actor,ref)
                context=association_context(arm_data["descriptors"],actor,ref,prior,old)
                predictions=arm_data["rules"]
                scores[arm]={method:score(actor,predictions[method],ref,base,reference,context) for method in methods}
                revisions[arm]={name:compare(actor,predictions["B0"],predictions[name],ref,base)
                                for name in dict.fromkeys((*CORE,"C4/best",lock["candidate_method"]))}
                revisions[arm]["C3->C4"]=compare(actor,predictions["C3"],predictions["C4"],ref,base)
                if arm==lock["candidate_arm"]:
                    offline[arm]=interventions(x,visits,actor,arm_data,ref,reference,original,
                                                prior,old,cfg,priors,lock["candidate_method"],lock["margin"],context)
            cases[role][sid]=scores
            transitions[sid]=revisions
            oracles[sid]=offline
            print("Evaluated",role,sid,flush=True)
        check_counts(role,cases[role])
    summaries={role:{arm:{m:summary([r[arm][m] for r in cohort.values()])
                          for m in methods} for arm in ARMS} for role,cohort in cases.items()}
    held=cases["retrospective"]
    prev=summaries["retrospective"]["R2"]["B0"]
    d=prev["domains"]["target_semantic"]
    if (d["correct"],d["assigned"],d["qualified"],prev["structures"]["numbered_50"],
        prev["structures"]["numbered_75"])!=(9830,12294,14083,166,152):
        raise ValueError("V13.2 R2/B4 did not reproduce")
    intervals={arm:{m:paired_targets({sid:d[arm][m] for sid,d in held.items()},
                   {sid:d[arm]["B0"] for sid,d in held.items()},**cfg["bootstrap"]) for m in dict.fromkeys((*CORE,lock["candidate_method"]))} for arm in ARMS}
    receipt(out/"retrospective.json",{"cases":cases,"summary":summaries,"preservation":transitions,"paired":intervals})
    receipt(out/"evaluator_oracles.json",oracles)
    write_csv(out,cases)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("select","seal_actors","evaluate"))
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    globals()[args.phase](args.root,args.out)
