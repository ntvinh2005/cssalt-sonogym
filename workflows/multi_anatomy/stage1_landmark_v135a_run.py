"""Run sealed V13.5-A augmentation comparisons on the frozen V13.4-B folds."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v131_run import case_context, cluster_score, qualified_anchor
from .stage1_landmark_v133_evaluate import association_context
from .stage1_landmark_v134a_evaluate import export_mask, paired_targets, perfect_mask, preservation, score, summary
from .stage1_landmark_v134b_data import development, fold_members, historical
from .stage1_landmark_v134b_priors import geometry, read_cache
from .stage1_landmark_v134a_rules import ranked_pool
from .stage1_landmark_v134b_rules import Numbering, features, reorder
from .stage1_landmark_v134b_run import (
    candidate_summary, config, eligible, group_evidence, label_map, scores_from_counts, selection_score,
)
from .stage1_landmark_v135a_priors import discriminate, fit_augmented
from .stage1_landmark_v135a_rank import (
    altered, confidence_trials, differences, fit, raw_order, scale_diagnostics, scale_for, with_utilities,
)
from .stage1_landmark_v135a_synthetic import limits, variant

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v13_5a/protocol.json")


def settings():
    return read_json(PROTOCOL)


def seal_hash(path):
    sealed(path)
    return file_sha256(path)


def audited_archive(source, out):
    inventory = sealed(source/"inventory.json")
    roles = inventory["groups"]
    ids = set(roles["D16"]+roles["D12-Graph"])
    union = set()
    paths = [source/"inventory.json", source/"evidence.json", source/"development.json",
             source/"historical_evaluation.json", source/"locked/configuration.json", source/"matched_pool_audit.json"]
    for i, fold in enumerate(inventory["folds"]):
        train, valid = set(fold["fit"]), set(fold["validation"])
        if len(train)!=21 or len(valid)!=7 or train&valid or train|valid!=ids or valid&union:
            raise ValueError("Frozen outer folds differ from D28")
        union.update(valid)
        folder = source/f"fold-{i}"
        conf = sealed(folder/"configuration.json")
        freeze = sealed(folder/"actor_freeze.json")
        check(folder/"configuration.json", freeze["configuration_sha256"])
        check(source/"inventory.json", conf["inventory_sha256"])
        check(folder/"actor_freeze.json", sealed(folder/"evaluation.json")["actors_sha256"])
        paths.extend(folder/f for f in ("configuration.json","actor_freeze.json","evaluation.json"))
        for sid, digest in freeze["actors"].items():
            check(folder/"actor"/f"{sid}.json", digest)
    if union!=ids:
        raise ValueError("Outer validation must contain all development parents")
    for role in ("calibration","retrospective"):
        folder=source/"locked"/role
        freeze=sealed(folder/"actor_freeze.json")
        check(folder/"configuration.json",freeze["configuration_sha256"])
        check(folder/"actor_freeze.json",sealed(folder/"evaluation.json")["actors_sha256"])
        paths.extend(folder/f for f in ("configuration.json","actor_freeze.json","evaluation.json"))
        for sid,digest in freeze["actors"].items():
            check(folder/"actor"/f"{sid}.json",digest)
    old = sealed(source/"historical_evaluation.json")
    main = {}
    for role, block in old.items():
        sealed_cases = sealed(source/"locked"/role/"evaluation.json")["cases"]
        main[role]={}
        for arm, method in (("JH","T4"),("JH","T4 statistical"),("JH","T5"),("R2","T1"),("R2","H0")):
            rows = [c[arm]["scores"][method] for c in sealed_cases.values()]
            reproduced=summary(rows)
            old_summary = block["summary"][arm][method]
            for key in ("domains","oracle_conditioned","structures","engineering"):
                if reproduced[key]!=old_summary[key]:
                    raise ValueError(f"Historical baseline {arm}/{method} changed in {key}")
            main[role][f"{arm}/{method}"]=reproduced
    receipt(out/"archive.json", {"source":str(source),"hashes":{str(p.relative_to(source)):seal_hash(p) for p in paths},
                               "historical":main,"folds":inventory["folds"]})


def variants(records, arm, split, cfg):
    span = limits(records,arm)
    result = {sid:[] for sid in records}
    for sid,(actor,ref) in records.items():
        for j in range(max(cfg["budgets"])):
            item=variant(actor,ref,arm,sid,j,cfg["seed"],span,role="fit",split=split)
            if item[-1]["plausible_anatomy"]:
                result[sid].append(item)
    return result,span


def specs(arm, cfg):
    rules = {"S0":(0,False,False,False),"S2":(0,False,False,False)}
    budgets = cfg["budgets"] if arm=="JH" else cfg["budgets"][-1:]
    types = (1,3,4,5,6) if arm=="JH" else (1,5,6)
    for k,s in product(budgets, types):
        rules[f"S{s}-K{k}"] = (k,s in (1,6),s in (3,5,6),s in (4,5,6))
    return rules


def scene_pool(measured, stats, cfgs, synthetic=False):
    old,original,ord_cfg,protocol = cfgs
    if synthetic:
        ord_cfg={**ord_cfg,"ordinal_alignment_beam":5,"ordinal_alignment_hypotheses":5,
                 "ordinal_track_beam_per_span":2,"ordinal_track_hypotheses":4}
    numberer=Numbering(measured,stats,old,original,ord_cfg,protocol)
    if not synthetic:
        return numberer, numberer.verification_pool()
    # Use the existing track-first proposals with smaller search settings on synthetic scenes.
    raw, _ = numberer.candidates("longitudinal")
    pool = ranked_pool(raw, numberer.by_id, numberer.tracks, numberer.anchor, numberer.prior,
                       numberer.cfg, numberer.priors, numberer.extent)
    for h in pool:
        first=max(h["labels"].values())
        ids={i for i,l in h["labels"].items() if l==first}
        starts={max(other["labels"].values()) for other in pool if ids & {
            i for i,l in other["labels"].items() if l==max(other["labels"].values())}}
        h["features"]=features(h,(len(starts)-1)/4)
    return numberer,pool


def split_trials(source, folder, train, valid, arm, split, stats, cfg, cfgs, train_pools, validation_pools,
                 *, compute_trials=True, requested=None):
    if set(train)&set(valid):
        raise ValueError("A held parent was requested for training")
    payload=folder/"train.json"
    rule_specs=specs(arm,cfg)
    if requested:
        rule_specs={k:v for k,v in rule_specs.items() if k in requested}
    if payload.with_suffix(".sha256").exists():
        cached=sealed(payload)
        if cached["parent_fit"]!=train or cached["parent_validation"]!=valid or cached["scope"]!=split or cached["settings"]!=cfg:
            raise ValueError("The saved training receipt differs from the current experiment")
        prior={int(k):v for k,v in cached["priors"].items()}
        fits=cached["heads"]
    else:
        fit_data=read_cache(source,train,with_reference=True)
        variants_by_parent,bounds=variants(fit_data,arm,split,cfg)
        needed_budgets=sorted({k for k,aug,_,_ in rule_specs.values() if aug})
        prior={0:stats}
        prior_audit={}
        for k in needed_budgets:
            prior[k],prior_audit[k]=fit_augmented(stats,
                [v for vs in variants_by_parent.values() for v in vs if v[-1]["index"]<k],arm,cfgs[0],
                cfg["prior_synthetic_weight"])
        fits={}
        plain={}
        budget_max=max(rule[0] for rule in rule_specs.values())
        saved_aug={k:{} for k in needed_budgets}
        for sid,(actor,ref) in fit_data.items():
            n=Numbering(actor[arm],stats,*cfgs)
            natural=train_pools[sid] if train_pools is not None else n.verification_pool()
            utility=with_utilities(natural,ref,arm)
            wrong=with_utilities(altered(n,reorder(natural)),ref,arm) if any(v[3] for v in rule_specs.values()) else []
            origin=differences(utility,cap=96)
            n.clear()
            observation=[]
            synthetic_modes={}
            for sample in variants_by_parent[sid]:
                measured,sref,meta=sample
                j=meta["index"]
                if j>=budget_max or not any(v[2] for v in rule_specs.values()):
                    continue
                n, p=scene_pool(measured,stats,cfgs,synthetic=True)
                u=with_utilities(p,sref,arm)
                c=with_utilities(altered(n,reorder(p)),sref,arm) if any(v[3] for v in rule_specs.values()) else []
                observation.append((j,differences(u),differences(u,c)))
                n.clear()
            plain[sid]=(origin,utility,wrong,observation)
            for k in needed_budgets:
                if not any(v==(k,True,True,True) for v in rule_specs.values()):
                    continue
                n,p=scene_pool(actor[arm],prior[k],cfgs)
                u=with_utilities(p,ref,arm)
                c=with_utilities(altered(n,reorder(p)),ref,arm)
                n.clear()
                # S6 changes the anatomical distributions used for the measured candidate examples.
                # It shares the synthetic descriptor examples with S5.
                saved_aug[k][sid]=(differences(u,cap=96),u,c,observation)
        for method,(k,aug,obs,hard) in rule_specs.items():
            if method in ("S0",) or method.startswith("S1-"):
                continue
            training=saved_aug[k] if aug else plain
            vals=(0.,) if method=="S2" else cfg["synthetic_weights"]
            groups={}
            for sid,(original,u,c,observations) in training.items():
                row={"real":[original]}
                if obs:
                    row["observations"]=[a for j,a,b in observations if j<k]
                if hard:
                    row["hard"]=[differences(u,c[:k]),*[b for j,a,b in observations if obs and j<k]]
                groups[sid]=row
            fits[method]={}
            options=product(cfg["penalties"],vals) if requested is None else [requested[method]["training"]]
            for pen,weight in options:
                head=fit(groups,pen,weight)
                head["margin_unit"]=scale_for([r[1] for r in training.values()],head)
                fits[method][f"{pen}/{weight}"]=head
        print("Fit ranking inputs",split,arm,len(train),flush=True)
        meta=[v[-1] for rows in variants_by_parent.values() for v in rows]
        receipt(payload,{"parent_fit":train,"parent_validation":valid,"scope":split,
            "bounds":bounds,"variants":meta,"rejected_by_plausibility":len(train)*max(cfg["budgets"])-len(meta),
            "settings":cfg,"priors":prior,"priors_audit":prior_audit,"heads":fits})
    outputs={}
    if compute_trials:
        held=read_cache(source,valid)
        for sid, actor in held.items():
            outputs[sid]={}
            for k in {x[0] if x[1] else 0 for x in rule_specs.values()}:
                n=Numbering(actor[arm],prior[k],*cfgs)
                pool=validation_pools[sid] if validation_pools is not None and not k else n.verification_pool()
                for method,(b,aug,*_) in rule_specs.items():
                    if (b if aug else 0)!=k or method not in fits:
                        continue
                    outputs[sid][method]={}
                    for key,head in fits[method].items():
                        ranked=raw_order(pool,head)
                        scores={f"{margin}/{prop}":label_map(mapped)
                                for (margin,prop),mapped in confidence_trials(n,ranked,head["margin_unit"],cfg)}
                        outputs[sid][method][key]={"raw":ranked[0]["labels"] if ranked else {},
                                                   "predictions":scores}
                n.clear()
    if compute_trials:
        receipt(folder/"inner_actor.json",outputs)
    return prior,fits,outputs


def choose(inner, cfg):
    scores=defaultdict(list)
    for sid,(output, ref, arm) in inner.items():
        counts, q=ref["counts"][arm],ref["qualified_targets"]
        for arm_method, variants in output.items():
            for train_choice,row in variants.items():
                raw= scores_from_counts(row["raw"],counts)[0]
                for confidence,labels in row["predictions"].items():
                    c,a=scores_from_counts(labels,counts)
                    scores[arm_method,train_choice,confidence].append((c,q,a,raw))
    decisions={}
    for method in sorted({k[0] for k in scores}):
        table={}
        for (_,choice,conf),values in [(k,v) for k,v in scores.items() if k[0]==method]:
            c,q,a,r=np.asarray(values).T
            macro=float(np.mean(c/np.maximum(q,1)))
            quality=(int(sum(a==0)),int(sum(c<.2*q)))
            key=(int(sum(a==0)==0),-quality[1],macro,float(sum(c)/max(1,sum(a))),int(sum(c)),int(sum(r)))
            table[choice,conf]={"key":list(key),"correct":int(sum(c)),"qualified":int(sum(q)),
                                "assigned":int(sum(a)),"raw":int(sum(r)),"abstentions":quality[0]}
        choice,conf=max(table,key=lambda item:tuple(table[item]["key"]))
        decisions[method]={"training":tuple(map(float,choice.split("/"))),"key":choice,
            "confidence":conf,"trials":{f"{a}/{b}":v for (a,b),v in table.items()}}
    return decisions


def actor_case(measured, arm, priors, heads, choices, archive, cfg, cfgs):
    rules={k:archive["rules"][k] for k in ("H0","T1","T4","T4 statistical","T5")}
    domains={}
    for k, stats in priors.items():
        n, pool=scene_pool(measured,stats,cfgs)
        _, alignments=n.candidates("local")
        groups=[p for proposal in alignments for p in proposal["positions"]]
        det=reorder(pool)
        if k==0:
            rules["S0"]=n.apply(det,alignments,n.cfg["comparison_margin"],"cautious")
            if label_map(rules["S0"])!=label_map(rules["T4"]):
                raise ValueError("Unaugmented T4 did not replay exactly")
        else:
            rules[f"S1-K{k}"]=n.apply(det,alignments,n.cfg["comparison_margin"],"cautious")
        ranking={}
        for method,(budget,augmented,*_) in specs(arm,cfg).items():
            if (budget if augmented else 0)!=k or method not in choices:
                continue
            picked=choices[method]
            head=heads[method][picked["key"]]
            ranked=raw_order(pool,head)
            fraction,policy=picked["confidence"].split("/")
            margin=float(fraction)*head["margin_unit"]
            rules[method]=n.apply(ranked,alignments,margin,policy)
            rules[method+" best"]=n.apply(ranked,alignments,margin,policy,best=True)
            base=n.apply(ranked,alignments,margin,None)
            ranking[method]={"ordered":[candidate_summary(h) for h in ranked],
                "no_propagation":label_map(base),"scale":scale_diagnostics(ranked)}
        domains[k]={"pool":[candidate_summary(h) for h in pool],"groups":groups,
                    "deterministic":[candidate_summary(h) for h in det],"ranking":ranking}
        descriptor=n.rows if k==0 else descriptor
        n.clear()
    return {"rules":rules,"domains":domains,"descriptors":descriptor}


def exact_score(folder, items, cfgs):
    freeze=sealed(folder/"actor_freeze.json")
    check(folder/"configuration.json",freeze["configuration_sha256"])
    config_value=sealed(folder/"configuration.json")
    results={}
    for item,ref in items:
        sid=item[0]
        p=folder/"actor"/f"{sid}.json"
        check(p,freeze["actors"][sid])
        payload=sealed(p)
        if ref is None:
            ref=reference_data(item[-1])
        xyz,_=case_context(item,cfgs[1])
        edge=qualified_anchor(xyz,ref,cfgs[1])
        case={}
        for arm,data in payload.items():
            cloud=item[3][arm]
            oracle=perfect_mask(cloud,ref)
            stamp=export_mask(folder/"evaluator"/sid/f"{arm}.npz",oracle)
            reference=cluster_score(cloud,ref)
            domain_scores={}
            methods=data["rules"]
            fitref=read_cache(Path(config_value["archive"]),[sid],with_reference=True)[sid][1] if "fold" in config_value else None
            scores={name:score(cloud,row,ref,reference,edge,oracle) for name,row in methods.items()}
            preserve={name:preservation(cloud,methods["T1"],row,ref,reference,before_score=scores["T1"],after_score=scores[name])
                      for name,row in methods.items() if name!="T1"}
            for k,component in data["domains"].items():
                counts = {str(i):v for i,v in level_histograms(cloud,ref).items()}
                pool=component["pool"]
                values={h["id"]:scores_from_counts(h["labels"],counts)[0] for h in pool}
                best=max(values,key=values.get) if values else None
                rank={}
                for method,row in {"deterministic":{"ordered":component["deterministic"],"scale":None},
                                   **component["ranking"]}.items():
                    positions=row["ordered"]
                    top=values[positions[0]["id"]] if positions else 0
                    emitted=scores[method]["domains"]["target_semantic"]["correct"] if method in scores else None
                    no_prop=scores_from_counts(row["no_propagation"],counts)[0] if "no_propagation" in row else None
                    best_val=values[best] if best is not None else 0
                    rank[method]={"raw_correct":top,"regret":best_val-top, "no_propagation":no_prop,
                                  "emitted":emitted,"scale":row["scale"]}
                prior=config_value["priors"][arm][k]
                ctx=association_context(data["descriptors"],cloud,ref,prior["prior"],cfgs[0])
                domain_scores[k]={"perfect":int(oracle.mask.sum()),"pool_best":values[best] if best is not None else 0,
                    "pool_best_labels":next((h["labels"] for h in pool if h["id"]==best),{}),
                    "candidate_count":len(pool),
                    "clean_groups":group_evidence(component["groups"],{str(i):v for i,v in ctx[0].items()}),
                    "ranking":rank}
                if fitref is not None:
                    from .stage1_landmark_v134b_priors import read_cache as cache
                    m=cache(Path(config_value["archive"]),[sid])[sid][arm]
                    domain_scores[k]["relation_discrimination"]=discriminate(m,fitref,arm,prior,cfgs[0])
            case[arm]={"scores":scores,"preservation":preserve,"domain_analysis":domain_scores,"exact_mask":stamp}
        results[sid]=case
    receipt(folder/"evaluation.json",{"cases":results,"actor_freeze_sha256":file_sha256(folder/"actor_freeze.json")})
    return results


def level_histograms(cloud, ref):
    from .stage1_landmark_v134b_priors import level_counts
    return level_counts(cloud,ref)


def stress_score(result, ref, arm):
    labels=label_map(result)
    counts=ref["counts"][arm]
    c,a=scores_from_counts(labels,counts)
    q=ref["qualified_targets"]
    offsets=Counter()
    for cid,level in labels.items():
        if level:
            for target,count in enumerate(counts.get(str(cid),[])):
                if count:
                    offsets[level-target]+=count
    association=[(labels.get(int(i)),level) for i,level in ref["owners"][arm].items()
                 if labels.get(int(i)) is not None]
    correct_pairs=[(p==r)==(x==y) for j,(p,x) in enumerate(association) for r,y in association[j+1:]]
    l5_support=sum(v[5] for v in counts.values())
    first={r["id"] for r in result["clusters"] if r["relative"]==1 and r["level"]==5}
    l5_matched=sum(counts.get(str(i),[0]*6)[5] for i in first)
    return {"correct":c,"assigned":a,"qualified":q,"complete_abstention":a==0,
            "correct_l5":bool(first and l5_matched>0),"eligible_l5":bool(l5_support),
            "dominant_shift":max(offsets,key=offsets.get) if offsets and a else None,
            "offset_counts":dict(offsets),"relative_pairs_correct":sum(correct_pairs),
            "relative_pairs_total":len(correct_pairs)}


def stress(folder, sid, arm, measured, ref, settings, cfgs, bounds, priors, choices, heads, baseline):
    categories=settings["stress"]
    rows={}
    options=set(settings["robustness_settings"])
    for i,tag in enumerate(categories):
        shape,truth,meta=variant({arm:measured},ref,arm,sid,i,settings["seed"]+701,bounds,
                                 role="stress",split=folder.name,kind=tag)
        candidates={}
        for k,prior in priors.items():
            if k not in (0,max(priors)):
                continue
            numberer,pool=scene_pool(shape,prior,cfgs)
            method="S0" if not k else f"S1-K{k}"
            candidates[method]=numberer.apply(reorder(pool),[],numberer.cfg["comparison_margin"],"cautious")
            for name,(budget,aug,*_) in specs(arm,settings).items():
                if name not in options or (budget if aug else 0)!=k or name not in choices:
                    continue
                picked=choices[name]
                head=heads[name][picked["key"]]
                frac,policy=picked["confidence"].split("/")
                candidates[name]=numberer.apply(raw_order(pool,head),[],float(frac)*head["margin_unit"],policy)
            numberer.clear()
        observed={name:stress_score(r,truth,arm) for name,r in candidates.items()}
        for name,row in observed.items():
            # Re-score the unchanged parent map on the retained synthetic support.
            old=baseline[name]
            parent={**old,"clusters":[]}
            old_ids={r["id"]:r for r in old["clusters"]}
            for i,original in meta["lineage"].items():
                if original in old_ids:
                    parent["clusters"].append({**old_ids[original],"id":int(i)})
            row["parent_correct_on_retained"]=stress_score(parent,truth,arm)["correct"]
        rows[tag]={"manifest":meta,"scores":observed}
    return rows


def read_inner(source, fold_id, i, fold, arm):
    old=source/f"fold-{fold_id}"/f"inner-{i}"
    priors=sealed(old/"priors.json")
    if priors["fit"]!=fold["fit"] or priors["validation"]!=fold["validation"]:
        raise ValueError("Archived inner ancestry differs from the current frozen fold")
    hypotheses=sealed(old/"actor_hypotheses.json")
    extract=lambda ids:{sid:hypotheses[sid][arm] for sid in ids}
    return priors["features"][arm],extract(fold["fit"]),extract(fold["validation"])


def fold_run(root, source, out, index):
    cfg= settings()
    cfgs=config()
    inventory=sealed(source/"inventory.json")
    fold=inventory["folds"][index]
    prior_folder=source/f"fold-{index}"
    archive=sealed(prior_folder/"configuration.json")
    core=out/f"fold-{index}"
    if (core/"evaluation.sha256").is_file() and (core/"stress.sha256").is_file():
        sealed(core/"evaluation.json")
        sealed(core/"stress.json")
        return
    inner=fold_members(fold["fit"],inventory["groups"],cfgs[3]["fold_seed"]+index+1,cfgs[3]["inner_folds"])
    choices, heads, stats, stress_bounds={},{},{},{}
    for arm in cfg["representations"]:
        inner_trials={}
        fold_train={}
        for i,sub in enumerate(inner):
            where=core/arm/f"inner-{i}"
            p,t,v=read_inner(source,index,i,sub,arm)
            fold_train.update(v)
            if (where/"inner_actor.sha256").exists():
                receipt_value=sealed(where/"train.json")
                if receipt_value["parent_fit"]!=sub["fit"] or receipt_value["parent_validation"]!=sub["validation"]:
                    raise ValueError("A resumed inner fit has a different ancestry")
                trials=sealed(where/"inner_actor.json")
            else:
                _,_,trials=split_trials(source,where,sub["fit"],sub["validation"],arm,
                                        f"outer-{index}/inner-{i}",p,cfg,cfgs,t,v)
            val=read_cache(source,sub["validation"],with_reference=True)
            inner_trials.update({sid:(trials[sid],val[sid][1],arm) for sid in sub["validation"]})
            print("Sealed inner predictions",index,arm,i,flush=True)
        choices[arm]=choose(inner_trials,cfg)
        stats[arm],heads[arm],_=split_trials(source,core/arm/"outer",fold["fit"],fold["validation"],arm,
              f"outer-{index}/refit",archive["priors"][arm],cfg,cfgs,fold_train,None,compute_trials=False)
        stress_bounds[arm]=sealed(core/arm/"outer/train.json")["bounds"]
    hashes={str(p):file_sha256(p) for p in (PROTOCOL,*sorted(Path(__file__).parent.glob("stage1_landmark_v135a_*.py")))}
    configuration={"fold":index,"fit":fold["fit"],"validation":fold["validation"],"archive":str(source),
                   "priors":stats,"choices":choices,"heads":heads,"hashes":hashes,
                   "source_inventory_sha256":file_sha256(source/"inventory.json")}
    receipt(core/"configuration.json",configuration)
    actors={}
    for sid,case in read_cache(source,fold["validation"]).items():
        original_path=prior_folder/"actor"/f"{sid}.json"
        check(original_path,sealed(prior_folder/"actor_freeze.json")["actors"][sid])
        baseline=sealed(original_path)
        actor={arm:actor_case(case[arm],arm,stats[arm],heads[arm],choices[arm],baseline[arm],cfg,cfgs)
               for arm in cfg["representations"]}
        path=core/"actor"/f"{sid}.json"
        receipt(path,actor)
        actors[sid]=file_sha256(path)
    receipt(core/"actor_freeze.json",{"actors":actors,"configuration_sha256":file_sha256(core/"configuration.json")})
    exact_score(core,development(root,source,fold["validation"],references=True),cfgs)
    measured=read_cache(source,fold["validation"],with_reference=True)
    perturbations={}
    for sid,(actor,ref) in measured.items():
        baseline=sealed(core/"actor"/f"{sid}.json")
        perturbations[sid]={arm:stress(core,sid,arm,actor[arm],ref,cfg,cfgs,stress_bounds[arm],
            stats[arm],choices[arm],heads[arm],baseline[arm]["rules"]) for arm in cfg["representations"]}
    receipt(core/"stress.json",{"source_actor":file_sha256(core/"actor_freeze.json"),"stress":perturbations})
    print("Scored outer fold and held-parent stress",index,flush=True)


def analyze(out, fold_count):
    cfg=settings()
    cases={}
    observed_stress={}
    folds=[]
    for i in range(fold_count):
        core=out/f"fold-{i}"
        f=sealed(core/"configuration.json")
        result=sealed(core/"evaluation.json")
        check(core/"actor_freeze.json",result["actor_freeze_sha256"])
        if set(cases)&set(f["validation"]):
            raise ValueError("Development observations are present in multiple held folds")
        cases.update(result["cases"])
        check(core/"actor_freeze.json",sealed(core/"stress.json")["source_actor"])
        observed_stress.update(sealed(core/"stress.json")["stress"])
        folds.append({"configuration_sha256":file_sha256(core/"configuration.json"),
                      "evidence_sha256":file_sha256(core/"evaluation.json")})
    ids=list(cases)
    rows={}
    qualified=[]
    considered=[]
    for arm in cfg["representations"]:
        arm_rows={}
        for name in cases[ids[0]][arm]["scores"]:
            series={sid:cases[sid][arm]["scores"][name] for sid in ids}
            base={sid:cases[sid][arm]["scores"]["S0"] for sid in ids}
            totals=summary(series)
            baseline=summary(cases[sid][arm]["scores"]["T1"] for sid in ids)
            guarded=eligible(cases,ids,arm,name,totals,baseline)
            delta=None if name=="S0" else paired_targets(series,base,**cfg["bootstrap"])
            damage=sum(cases[sid][arm]["preservation"].get(name,{}).get("previously_correct_damaged",0) for sid in ids)
            arm_rows[name]={"summary":totals,"preservation_guard":guarded,"damage_vs_T1":damage,"paired_vs_S0":delta}
            if name.startswith("S") and not name.endswith(" best"):
                key=(*selection_score(totals),arm=="JH")
                considered.append((key,arm,name))
                if guarded:
                    qualified.append((key,arm,name))
        rows[arm]=arm_rows
    _,arm,method=max(qualified or considered)
    value={"selection":{"arm":arm,"method":method,"preservation_guard_met":bool(qualified)},
           "methods":rows,"cases":cases,"folds":folds}
    receipt(out/"development.json",value)
    receipt(out/"synthetic_stress.json",{"cases":observed_stress,"development_sha256":file_sha256(out/"development.json")})
    return value


def historical_run(root, source, out):
    cfg=settings()
    cfgs=config()
    rows=analyze(out,4)
    pick=rows["selection"]
    arm,method=pick["arm"],pick["method"]
    archive=sealed(source/"locked/configuration.json")
    all_train=archive["fitting_ids"] if "fitting_ids" in archive else sorted(
        {sid for fold in sealed(source/"inventory.json")["folds"] for sid in fold["fit"]})
    choices={}
    head={}
    priors={0:archive["priors"][arm]}
    _,aug,_,_=specs(arm,cfg)[method]
    if method!="S0" and not method.startswith("S1-"):
        modes=[sealed(out/f"fold-{i}"/"configuration.json")["choices"][arm][method] for i in range(4)]
        packed=Counter((x["key"],x["confidence"]) for x in modes)
        key,conf=min(packed,key=lambda x:(-packed[x],x))
        choices[method]={"key":key,"confidence":conf,"training":tuple(map(float,key.split("/")))}
    if method!="S0":
        train_pool={}
        for i in range(4):
            for sid,digest in sealed(source/f"fold-{i}"/"actor_freeze.json")["actors"].items():
                p=source/f"fold-{i}"/"actor"/f"{sid}.json"
                check(p,digest)
                train_pool[sid]=sealed(p)[arm]["verifier_ranking"]["deterministic"]
        priors,head,_=split_trials(source,out/"locked"/"refit",all_train,[],arm,
              "full-D28-refit",priors[0],cfg,cfgs,train_pool,None,
              compute_trials=False,requested={method:choices.get(method)})
    locked={"selection":pick,"archive":str(source),"priors":{arm:priors},"settings":cfg,"choices":choices,
            "heads":head,"development_sha256":file_sha256(out/"development.json")}
    receipt(out/"locked/configuration.json",locked)
    cohorts={}
    for role in ("calibration","retrospective"):
        core=out/"locked"/role
        roster=list(historical(root,source,role))
        actors={}
        for item in roster:
            sid=item[0]
            prior_actor=source/"locked"/role/"actor"/f"{sid}.json"
            check(prior_actor,sealed(source/"locked"/role/"actor_freeze.json")["actors"][sid])
            baseline=sealed(prior_actor)[arm]
            _,measured=geometry(item,cfgs[1])
            prediction=actor_case(measured[arm],arm,priors,head,choices,baseline,cfg,cfgs)
            path=core/"actor"/f"{sid}.json"
            receipt(path,{arm:prediction})
            actors[sid]=file_sha256(path)
        receipt(core/"configuration.json",locked)
        receipt(core/"actor_freeze.json",{"actors":actors,"configuration_sha256":file_sha256(core/"configuration.json")})
        cases=exact_score(core,((i,None) for i in roster),cfgs)
        reference=sealed(source/"locked"/role/"evaluation.json")["cases"]
        chosen={sid:c[arm]["scores"][method] for sid,c in cases.items()}
        fixed={sid:c["R2"]["scores"]["H0"] for sid,c in reference.items()}
        cohorts[role]={"cases":cases,"selected_summary":summary(chosen), "R2/H0":summary(fixed),
                       "paired":paired_targets(chosen,fixed,**cfg["bootstrap"])}
    receipt(out/"historical.json",cohorts)
    print("Scored locked historical development-exposed cohorts",pick,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("audit","fold","historical"))
    p.add_argument("root",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--index",type=int,choices=range(4),default=0)
    a=p.parse_args()
    if a.stage=="audit":
        audited_archive(a.source,a.out)
    elif a.stage=="fold":
        fold_run(a.root,a.source,a.out,a.index)
    else:
        historical_run(a.root,a.source,a.out)
