"""Seal anatomy-level cross-validation and evaluate the locked numbering candidate."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_data import ARMS, reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_evaluate import reference_domains
from .stage1_landmark_v131_run import case_context, cluster_score, qualified_anchor
from .stage1_landmark_v133_evaluate import association_context
from .stage1_landmark_v134a_evaluate import (
    export_mask, paired_targets, perfect_mask, preservation, score, summary, whole_case_oracle,
)
from .stage1_landmark_v134a_rules import archived_hypothesis
from .stage1_landmark_v134b_data import PROTOCOL, archive, development, fold_members, historical
from .stage1_landmark_v134b_priors import LEGACY, ORDINAL, ORIGINAL, fit, geometry, read_cache
from .stage1_landmark_v134b_rules import METHODS, Numbering, fit_ranker, reorder

MODES = ("H0", "C4 archived", "B5 archived", "T1 D16", "T1 ordinary", "T1 best", *METHODS)


def config():
    return tuple(read_json(path) for path in (LEGACY, ORIGINAL, ORDINAL, PROTOCOL))


def code_hashes():
    folder=Path(__file__).parent
    return {str(p):file_sha256(p) for p in (PROTOCOL,LEGACY,ORDINAL,ORIGINAL,
        *[f for f in sorted(folder.glob("stage1_landmark_v13*.py")) if not f.stem.endswith("_review")])}


def scoped_fit(out, ids, validation, old):
    if set(ids) & set(validation):
        raise ValueError("Fitting list contains validation anatomy")
    data=read_cache(out,ids,with_reference=True)
    return fit(data,ids,old)


def candidate_summary(result):
    return {k: result[k] for k in ("id","source","labels","score","features")} | {
        "sources": result.get("sources",[result["source"]]), "evidence": result.get("evidence",{})}


def scores_from_counts(labels, counts):
    correct=assigned=0
    for cid,level in labels.items():
        if level and (hist:=counts.get(str(cid))) is not None:
            correct+=hist[level]
            assigned+=sum(hist)
    return correct,assigned


def label_map(result):
    return {r["id"]:r["level"] for r in result["clusters"]}


def hypothesis_metrics(candidates, evidence, arm):
    q=evidence["qualified_targets"]
    return [{**h,"utility":scores_from_counts(h["labels"],evidence["counts"][arm])[0]/q}
            for h in candidates] if q else []


def prepare_inner(out, folder, fold, index, cfg):
    old,original,ord_cfg,protocol=cfg
    held=fold["validation"]
    inner=fold["fit"]
    inputs=read_cache(out,inner+held)
    saved=folder/"actor_hypotheses.json"
    if saved.is_file() and saved.with_suffix(".sha256").is_file():
        priors=sealed(folder/"priors.json")
        if priors["fit"]!=inner or priors["validation"]!=held:
            raise ValueError("Saved hypothesis generation used a different split")
        stats=priors["features"]
        verify=sealed(saved)
        if set(verify)!=set(inputs):
            raise ValueError("Saved hypotheses differ from the authorized anatomy IDs")
    else:
        stats=scoped_fit(out,inner,held,old)
        receipt(folder/"priors.json", {"fit": inner, "validation": held, "features": stats})
        verify={}
        for sid, record in inputs.items():
            verify[sid]={}
            for arm in ARMS:
                numberer=Numbering(record[arm],stats[arm],old,original,ord_cfg,protocol)
                verify[sid][arm]=[candidate_summary(h) for h in numberer.verification_pool()]
                numberer.clear()
        receipt(saved,verify)
    evidence=read_cache(out,inner,with_reference=True)
    training={(sid,arm):hypothesis_metrics(verify[sid][arm],evidence[sid][1],arm) for sid in inner for arm in ARMS}
    heads={str(p):fit_ranker(training,p) for p in protocol["ranker_penalties"]}
    qualification={}
    policies = tuple(product(protocol["confidence_margins"],protocol["propagation_policies"]))
    for sid in held:
        qualification[sid]={}
        for arm in ARMS:
            numberer=Numbering(inputs[sid][arm],stats[arm],old,original,ord_cfg,protocol)
            aligned=[]
            pool=verify[sid][arm]
            results={}
            for name, head in {"manual":None,**heads}.items():
                if name!="manual" and head is None:
                    continue
                ranked=reorder(pool,head)
                results[name]={f"{m}/{p}":label_map(numberer.apply(ranked,aligned,m,p)) for m,p in policies}
                if head is not None:
                    # Compare removing each feature from the same fitted linear score.
                    results[name+"/ablations"]={feature: key_of_top(reorder(pool,{**head,"coefficients":
                        [0. if i==j else w for i,w in enumerate(head["coefficients"])]}))
                        for j,feature in enumerate(head["features"])}
            numberer.clear()
            qualification[sid][arm]=results
    payload = folder/"actor_policies.json"
    receipt(payload,qualification)
    evidence.update(read_cache(out,held,with_reference=True))
    reports={}
    examples={}
    for sid in held:
        reports[sid]={}
        for arm in ARMS:
            ref=evidence[sid][1]
            counts,q=ref["counts"][arm],ref["qualified_targets"]
            candidates=hypothesis_metrics(verify[sid][arm],ref,arm)
            examples[f"{sid}/{arm}"]=candidates
            results={}
            for name, choices in qualification[sid][arm].items():
                if name.endswith("/ablations"):
                    results[name]={k:scores_from_counts(dict(v),counts)[0] for k,v in choices.items()}
                    continue
                ordered=reorder(candidates,heads.get(name))
                ranking=[r["utility"] for r in ordered]
                rank_stat=kendalltau(np.arange(len(ranking)),ranking).statistic if len(set(ranking))>1 else None
                results[name]={"top_correct_fraction":ranking[0] if ranking else 0.,
                    "pool_best_fraction":max(ranking,default=0.),
                    "kendall_rank_correlation":-float(rank_stat) if rank_stat is not None else None,
                    "policies":{k:dict(zip(("correct","assigned"),scores_from_counts(v,counts))) |
                               {"qualified":q} for k,v in choices.items()}}
            reports[sid][arm]=results
    receipt(folder/"ranking.json",{"heads":heads,"validation_scores":reports,"examples":examples,
        "actors_sha256":file_sha256(payload),"priors_sha256":file_sha256(folder/"priors.json")})
    print("Inner split frozen and scored", index, len(inner), len(held), flush=True)
    return reports, examples


def key_of_top(pool):
    return sorted(pool[0]["labels"].items()) if pool else []


def pick_policy(rows, protocol):
    ranked=[]
    for name in ("manual",*map(str,protocol["ranker_penalties"])):
        for m,p in product(protocol["confidence_margins"],protocol["propagation_policies"]):
            key=f"{m}/{p}"
            available=[row[name]["policies"][key] for row in rows if name in row]
            if len(available)!=len(rows) or not available:
                continue
            overall=[r["correct"]/r["qualified"] for r in available]
            complete=sum(not r["assigned"] for r in available)
            severe=sum(x<.20 for x in overall)
            corr=sum(r["correct"] for r in available)
            assigned=sum(r["assigned"] for r in available)
            priority=(-severe,-complete,float(np.mean(overall)),corr/max(assigned,1),
                      corr,-abs(m-.025),name=="manual",p=="cautious")
            ranked.append((priority,name,m,p))
    _,name,margin,policy=max(ranked)
    return {"ranker":name,"margin":margin,"propagation":policy}


def render_candidates(numberer, d16, historically, head, learned, chosen):
    rules = {m:numberer.infer(m) for m in ("F0","T0","T1","T2","T3","T4")}
    rules["T4 statistical"]=numberer.infer("T4 statistical",learned)
    rules["T5"]=numberer.infer("T5",head,chosen["margin"],chosen["propagation"])
    rules["T5 best"]=numberer.infer("T5",head,chosen["margin"],chosen["propagation"],best=True)
    rules["T1 ordinary"]=numberer.infer("T1",policy="ordinary")
    rules["T1 best"]=numberer.infer("T1",best=True)
    rules["T1 D16"]=d16.infer("T1")
    rules.update(historically)
    old, old_paths=numberer.candidates("longitudinal")
    new, new_paths=numberer.candidates("local")
    initial=[*old,archived_hypothesis("anchor",numberer.anchor_map()),archived_hypothesis("F0",rules["F0"])]
    local = [*new, archived_hypothesis("anchor",numberer.anchor_map()),
             archived_hypothesis("F0",rules["F0"]),archived_hypothesis("T3",rules["T3"])]
    pool = [*numberer.verification_pool(), *numberer.candidates("3d")[0],
            *(archived_hypothesis(name,rules[name]) for name in METHODS)]
    # The original candidate pool was evaluated both before and after propagation.
    initial.extend(archived_hypothesis(name,rules[name]) for name in ("T0","T1","T1 best","T1 ordinary"))
    packs={name:[{"id":f"{name}:{i}","source":h["source"],"labels":h["labels"]} for i,h in enumerate(group)]
           for name,group in (("before",initial),("local",local),("after",pool))}
    ranked = {name:[candidate_summary(h) for h in reorder(numberer.verification_pool(),model)]
              for name,model in (("deterministic",None),("statistical",learned))}
    return {"descriptors":numberer.rows,"rules":rules,"candidate_pools":packs,"verifier_ranking":ranked,
            "groups": {name:[p for proposal in paths for p in proposal["positions"]]
                       for name,paths in (("before",old_paths),("local",new_paths),("after",new_paths),
                                           ("3d",numberer.candidates("3d")[1]))}}


def number_cases(root,out,folder,inputs,stats,d16,settings,heads,choices,historical_role=None):
    old, original, ord_cfg, protocol=settings
    past=archive(root)
    archive_lock=sealed(past/"actor_freeze.json") if historical_role else None
    if not historical_role:
        legacy_prior=sealed(root/"stage1-model-b-v13-1-20261207"/"fitting_statistics.json")
    hashes={}
    for sid, empirical in inputs.items():
        actor_path=folder/"actor"/f"{sid}.json"
        output={}
        archived=None
        if historical_role:
            p=past/"actor"/f"{sid}.json"
            check(p,archive_lock["actors"][sid])
            archived=sealed(p)
        for arm in ARMS:
            row=empirical[arm]
            args=(old,original,ord_cfg,protocol)
            numberer=Numbering(row,stats[arm],*args)
            comparator=Numbering(row,d16[arm],*args)
            if archived:
                source=archived[arm]["rules"]
                comparison={"H0":source["B0"],"C4 archived":source["C4"],"B5 archived":source["B5"]}
            else:
                bias=legacy_prior["bias"].get(arm,legacy_prior["bias"]["J0"])
                replay=Numbering(row,{**stats[arm],"prior":legacy_prior["prior"],"bias":bias},*args)
                comparison={"H0":replay.f0()}
                replay.clear()
            chosen=choices[arm]["policy"]
            output[arm]=render_candidates(numberer,comparator,comparison,
                              heads[arm].get(chosen["ranker"]),heads[arm].get(choices[arm]["learned"]),chosen)
            numberer.clear()
            comparator.clear()
        receipt(actor_path,output)
        hashes[sid]=file_sha256(actor_path)
        print("Sealed outer actor",sid,flush=True)
    receipt(folder/"actor_freeze.json",{"actors":hashes,"configuration_sha256":file_sha256(folder/"configuration.json")})


def group_evidence(groups, owners):
    intended={level:{int(c) for c,v in owners.items() if v==level} for level in range(1,6)}
    result={}
    for level,wanted in intended.items():
        subsets={frozenset(p["members"]) & wanted for p in groups
                 if ({owners[str(c)] for c in p["members"] if str(c) in owners} == {level})}
        result[str(level)]={"qualified":len(wanted),"clean_max":max(map(len,subsets),default=0),
                            "clean_groups_at_least_two":sum(len(g)>=2 for g in subsets)}
    return result


def evaluate_cases(root,out,folder,items,settings):
    old,original,_,_=settings
    seal=sealed(folder/"actor_freeze.json")
    check(folder/"configuration.json",seal["configuration_sha256"])
    config_value=sealed(folder/"configuration.json")
    cases={}
    for item, passed_reference in items:
        sid=item[0]
        path=folder/"actor"/f"{sid}.json"
        check(path,seal["actors"][sid])
        payload=sealed(path)
        reference=passed_reference if passed_reference is not None else reference_data(item[-1])
        xyz,_=case_context(item,original)
        ref_edge=qualified_anchor(xyz,reference,original)
        results={}
        for arm,data in payload.items():
            cloud=item[3][arm]
            mask=perfect_mask(cloud,reference)
            mask_receipt=export_mask(folder/"evaluator"/sid/f"{arm}.npz",mask)
            base=cluster_score(cloud,reference)
            prior=config_value["priors"][arm]["prior"]
            ctx=association_context(data["descriptors"],cloud,reference,prior,old)
            rules=data["rules"]
            scored={}
            for name,v in rules.items():
                key="before" if name in ("T0","T1","T1 best","T1 ordinary") else "3d" if name=="T2" else "after"
                audit={**v,"group_hypotheses":data["groups"][key],
                       "retained_path_nodes":list(range(len(data["groups"][key])))}
                scored[name]=score(cloud,audit,reference,base,ref_edge,mask,ctx if name.startswith("T") else None)
            trials={name:preservation(cloud,rules["T1"],v,reference,base,
                                      before_score=scored["T1"],after_score=scored[name])
                    for name,v in rules.items() if name!="T1"}
            pool={}
            for name, proposals in data["candidate_pools"].items():
                examined=whole_case_oracle(cloud,proposals,reference,mask)
                pool[name]={"best":examined["best"],"unique_candidates":examined["unique_candidates"],
                    "alignment":group_evidence(data["groups"][name],
                                               {str(k):v for k,v in ctx[0].items()})}
            ranking={}
            q=mask.target.sum()
            for name,hypotheses in data["verifier_ranking"].items():
                result=whole_case_oracle(cloud,hypotheses,reference,mask)
                utilities=[r["target_correct"] for r in result["candidates"] if "target_correct" in r]
                top=utilities[0] if utilities else 0
                best=result["best"]["target_correct"] if result["best"] else 0
                relation=kendalltau(np.arange(len(utilities)),utilities).statistic if len(set(utilities))>1 else None
                ranking[name]={"correct":top,"best":best,"regret":best-top,"qualified":int(q),
                    "kendall":-float(relation) if relation is not None else None}
            results[arm]={"scores":scored,"preservation":trials,"pool":pool,"oracle_mask":mask_receipt,
                          "ranking":ranking}
        cases[sid]=results
        print("Scored sealed actor",sid,flush=True)
    if set(cases)!=set(seal["actors"]):
        raise ValueError("Evaluator cohort does not match the actor freeze")
    receipt(folder/"evaluation.json",{"cases":cases,"actors_sha256":file_sha256(folder/"actor_freeze.json")})
    return cases


def fold_run(root,out,index):
    settings=config()
    old,_,_,protocol=settings
    inventory=sealed(out/"inventory.json")
    fold=inventory["folds"][index]
    folder=out/f"fold-{index}"
    training,held=fold["fit"],fold["validation"]
    inner=fold_members(training,inventory["groups"],protocol["fold_seed"]+index+1,protocol["inner_folds"])
    stats=scoped_fit(out,training,held,old)
    smaller=scoped_fit(out,sorted(set(training)&set(inventory["groups"]["D16"])),held,old)
    inner_reports, examples = {}, {}
    for i,group in enumerate(inner):
        sub=folder/f"inner-{i}"
        if (sub/"ranking.json").exists():
            fits=sealed(sub/"priors.json")
            previous=sealed(sub/"ranking.json")
            if fits["fit"]!=group["fit"] or fits["validation"]!=group["validation"]:
                raise ValueError("Previous inner receipts use a different fold")
            check(sub/"priors.json",previous["priors_sha256"])
            check(sub/"actor_policies.json",previous["actors_sha256"])
            reports, trials=previous["validation_scores"],previous["examples"]
        else:
            reports,trials=prepare_inner(out,sub,group,i,settings)
        inner_reports.update(reports)
        examples.update(trials)
    if set(inner_reports)!=set(training):
        raise ValueError("Inner calibration did not cover outer fitting anatomy exactly")
    choices,heads={},{}
    for arm in ARMS:
        rows=[row[arm] for row in inner_reports.values()]
        choice=pick_policy(rows,protocol)
        penalties=protocol["ranker_penalties"]
        learned=max(penalties,key=lambda p:np.mean([t[str(p)]["top_correct_fraction"] for t in rows
                     if str(p) in t]) if all(str(p) in t for t in rows) else -1)
        training_examples={(sid,arm):examples[f"{sid}/{arm}"] for sid in training}
        heads[arm]={str(p):fit_ranker(training_examples,p) for p in penalties}
        choices[arm]={"policy":choice,"learned":str(learned)}
    receipt(folder/"configuration.json",{"fold":index,"fit":training,"validation":held,
        "priors":stats,"D16_only_priors":smaller,"code":code_hashes(),"choices":choices,
        "heads":heads,"inner_receipts":[file_sha256(folder/f"inner-{i}"/"ranking.json") for i in range(len(inner))],
        "out_of_fold_ranker_examples":examples,"inventory_sha256":file_sha256(out/"inventory.json")})
    number_cases(root,out,folder,read_cache(out,held),stats,smaller,settings,heads,choices)
    evaluate_cases(root,out,folder,development(root,out,held,references=True),settings)


def reconcile(root,out):
    past=archive(root)
    original=past/"b2-b3-propagation"
    prior=sealed(original/"actor_freeze.json")
    check(Path("experiments/multi_anatomy/stage1_model_b_v13_4b/replay_54593288.py"),prior["analysis_sha256"])
    copied=sealed(out/"replay/actor_freeze.json")
    if prior!=copied:
        raise ValueError("54593288 actor freeze did not reproduce exactly")
    replay=sealed(out/"replay/results.json")
    if replay!=sealed(original/"results.json"):
        raise ValueError("54593288 numerical results did not reproduce exactly")
    historic=sealed(past/"actor_freeze.json")
    checks={role:{} for role in ("calibration","retrospective")}
    for role in checks:
        for item in historical(root,out,role):
            sid=item[0]
            a,b=(past/"actor"/f"{sid}.json",out/"replay/actor"/f"{sid}.json")
            check(a,historic["actors"][sid])
            check(b,copied["actors"][sid])
            before,after=sealed(a),sealed(b)
            ref=reference_data(item[-1])
            qualified=reference_domains(ref)["target_semantic"]
            samples={}
            for name in ("B2","B3"):
                cloud=item[3]["R2"]
                initial=maps(cloud,before["R2"]["rules"][name])[0]
                applied=maps(cloud,after["R2"][name])[0]
                truth=ref["owner"]
                withdrew=cloud["vertex_index"][qualified & (initial>0) & (applied==0)]
                wrong=cloud["vertex_index"][qualified & (initial>0) & (initial!=truth) & (applied==0)]
                samples[name]={"removed_vertex_indices":withdrew,"removed_wrong_vertex_indices":wrong,
                    "counts": {stage:{"qualified":int(qualified.sum()),
                                      "correct":int((qualified & (labels==truth)).sum()),
                                      "assigned":int((qualified & (labels>0)).sum())}
                               for stage,labels in (("before",initial),("after",applied))}}
            checks[role][sid]=samples
    removed=sum(len(v["B2"]["removed_vertex_indices"]) for v in checks["retrospective"].values())
    wrong=sum(len(v["B2"]["removed_wrong_vertex_indices"]) for v in checks["retrospective"].values())
    if (removed,wrong)!=(101,101):
        raise ValueError("Historical B2 assignment accounting differs")
    receipt(out/"reconciliation.json",{"source_code_sha256":prior["analysis_sha256"],"replay_exact":True,
            "B2_removed":removed,"B2_removed_wrong":wrong,"cases":checks})


def summaries(cases, ids):
    return {arm:{name:summary([cases[sid][arm]["scores"][name] for sid in ids])
                       for name in cases[ids[0]][arm]["scores"]} for arm in ARMS}


def eligible(cases, ids, arm, method, row, base):
    rel=row["reliability"]
    prev=base["reliability"]
    structures=row["structures"]
    initial=base["structures"]
    damage=sum(cases[sid][arm]["preservation"].get(method,{}).get("previously_correct_damaged",0) for sid in ids)
    tolerated=.01*base["domains"]["target_semantic"]["correct"]
    rate=row["engineering"]["rates"]["global_shift_rate"]["numerator"]
    old_rate=base["engineering"]["rates"]["global_shift_rate"]["numerator"]
    return (rel["below_20"]<=prev["below_20"] and rel["complete_abstention"]<=prev["complete_abstention"]
            and damage<=tolerated and structures["numbered_50"]>=initial["numbered_50"]
            and structures["numbered_75"]>=initial["numbered_75"] and rate<=old_rate)


def selection_score(row):
    target=row["domains"]["target_semantic"]
    return (row["engineering"]["pass"],target["overall_accuracy_anatomy_macro"],
            target["overall_accuracy"],row["reliability"]["min"],row["reliability"]["median"],
            row["oracle_conditioned"]["oracle_conditioned_accuracy"],target["assigned_accuracy"],
            target["assignment_coverage"],row["structures"]["numbered_50"])


def select(root,out):
    settings=config()
    old,_,_,protocol=settings
    inventory=sealed(out/"inventory.json")
    inputs={}
    partitions=[]
    cases={}
    for index,f in enumerate(inventory["folds"]):
        folder=out/f"fold-{index}"
        config_path=folder/"configuration.json"
        v=sealed(config_path)
        check(out/"inventory.json",v["inventory_sha256"])
        for path, digest in v["code"].items():
            check(Path(path),digest)
        frozen=sealed(folder/"actor_freeze.json")
        check(config_path,frozen["configuration_sha256"])
        scores=sealed(folder/"evaluation.json")
        check(folder/"actor_freeze.json",scores["actors_sha256"])
        if set(cases)&set(scores["cases"]) or set(scores["cases"])!=set(f["validation"]):
            raise ValueError("The validation score does not respect cross-validation membership")
        cases.update(scores["cases"])
        inputs[str(config_path)]=file_sha256(config_path)
        inputs[str(folder/"evaluation.json")]=file_sha256(folder/"evaluation.json")
        partitions.append(v)
    ids=sorted(cases)
    if set(ids)!=set(inventory["groups"]["D16"]+inventory["groups"]["D12-Graph"]):
        raise ValueError("The out-of-fold cohort does not cover exactly D28")
    aggregated=summaries(cases,ids)
    rank=[]
    for arm in ARMS:
        for m in ("T1","T2","T3","T4","T4 statistical","T5"):
            row=aggregated[arm][m]
            qualifies=eligible(cases,ids,arm,m,row,aggregated[arm]["T1"])
            rank.append((qualifies,selection_score(row),arm,m))
    valid,priority,selected_arm,selected_method=max(rank)
    if not valid:
        raise RuntimeError("Matched T1 should remain eligible by construction")
    heads, choices={},{}
    for arm in ARMS:
        examples={}
        for partition in partitions:
            for sid in partition["fit"]:
                example=partition["out_of_fold_ranker_examples"][f"{sid}/{arm}"]
                examples.setdefault((sid,arm),[]).extend(example)
        learned=Counter(row["choices"][arm]["learned"] for row in partitions)
        common=max(learned,key=lambda p:(learned[p],-float(p)))
        policies=[row["choices"][arm]["policy"] for row in partitions]
        keys=Counter((p["ranker"],p["margin"],p["propagation"]) for p in policies)
        chosen=max(keys,key=lambda k:(keys[k],-abs(k[1]-.025),k[0]=="manual",k[2]=="cautious",k))
        choices[arm]={"policy":{"ranker":chosen[0],"margin":chosen[1],"propagation":chosen[2]},"learned":common}
        heads[arm]={str(p):fit_ranker(examples,p) for p in protocol["ranker_penalties"]}
    stats=scoped_fit(out,ids,(),old)
    d16=scoped_fit(out,inventory["groups"]["D16"],(),old)
    intervals={arm:{m:paired_targets({sid:cases[sid][arm]["scores"][m] for sid in ids},
                        {sid:cases[sid][arm]["scores"]["T1"] for sid in ids},**protocol["bootstrap"])
                     for m in ("T1 D16","T2","T3","T4","T4 statistical","T5")} for arm in ARMS}
    receipt(out/"development.json",{"cases":cases,"summary":aggregated,"intervals":intervals,
        "strata":{k:summaries(cases,inventory["groups"][k]) for k in ("D16","D12-Graph")},
        "folds":{str(i):summaries(cases,p["validation"]) for i,p in enumerate(partitions)}})
    hold=out/"locked"
    receipt(hold/"configuration.json",{"fit":ids,"priors":stats,"D16_only_priors":d16,
            "arm":selected_arm,"method":selected_method,"heads":heads,"choices":choices,
            "qualified_for_engineering":priority[0],"code":code_hashes(),"ranking":sorted(rank,reverse=True),
            "development_sha256":file_sha256(out/"development.json"),"input_sha256":inputs,
            "reference":"H0 pending independent confirmation"})
    print("Frozen D28 selection",selected_arm,selected_method,priority,flush=True)


def evaluate_locked(root,out):
    settings=config()
    _,original,_,_=settings
    hold=out/"locked"
    selected=sealed(hold/"configuration.json")
    check(out/"development.json",selected["development_sha256"])
    for path,digest in {**selected["code"],**selected["input_sha256"]}.items():
        check(Path(path),digest)
    for role in ("calibration","retrospective"):
        path=hold/role
        receipt(path/"configuration.json",selected)
        items=list(historical(root,out,role))
        cases={item[0]:geometry(item,original)[1] for item in items}
        number_cases(root,out,path,cases,selected["priors"],selected["D16_only_priors"],settings,
                     selected["heads"],selected["choices"],historical_role=role)
    # Seal both evaluation cohorts before reading either set of reference arrays.
    scores={}
    for role in ("calibration","retrospective"):
        folder=hold/role
        cases=evaluate_cases(root,out,folder,((item,None) for item in historical(root,out,role)),settings)
        only=list(cases)
        scores[role]={"summary":summaries(cases,only),"cases":cases}
        cfg=settings[-1]["bootstrap"]
        arm,m=selected["arm"],selected["method"]
        scores[role]["selected_vs_archived_R2"]=paired_targets(
            {sid:cases[sid][arm]["scores"][m] for sid in only},
            {sid:cases[sid]["R2"]["scores"]["H0"] for sid in only},**cfg)
    receipt(out/"historical_evaluation.json",scores)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("reconcile","fold","select","evaluate_locked"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--index",type=int,choices=range(4))
    args=p.parse_args()
    phases={"reconcile":reconcile,"fold":lambda root,out:fold_run(root,out,args.index),
            "select":select,"evaluate_locked":evaluate_locked}
    phases[args.phase](args.root,args.out)
