"""Audit, train and evaluate cross-fitted rankers on the V13.6 expanded pool."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v131_run import case_context, cluster_score, qualified_anchor
from .stage1_landmark_v134a_evaluate import export_mask, paired_targets, perfect_mask, preservation, score, summary
from .stage1_landmark_v134a_rules import key_of, propagate
from .stage1_landmark_v134b_data import development, fold_members, historical
from .stage1_landmark_v134b_priors import geometry, level_counts, qualified_owners, read_cache
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v134b_run import config, eligible, label_map, scores_from_counts, selection_score
from .stage1_landmark_v135a_rank import altered, raw_order
from .stage1_landmark_v135a_run import read_inner, scene_pool
from .stage1_landmark_v135a_synthetic import variant
from .stage1_landmark_v136_run import (
    METHOD, archive_actor, choice, frozen_emit, generate, group_sets, inner_models, mode_policy,
    number, pair_counts, relative_record, parameters as archived_parameters,
)
from .stage1_landmark_v136_solver import absolute, evidence, solve
from .stage1_landmark_v136b_rank import calibrated_candidate, consistent, head, preference_rows, signature_set, source

PROTOCOL=Path("experiments/multi_anatomy/stage1_model_b_v13_6b/protocol.json")
CASES_DEV=("s1029","s1123","s1373","s1391")
CASES_HIST=("s0344","s0963","s0965","s1233","s1287","s1372","s1383","s1387","s1404")


def settings():
    return read_json(PROTOCOL)


def ancestry(v134,v135,v136,out):
    inv=sealed(v134/"inventory.json")
    archived=sealed(v136/"retrain_gate.json")
    if archived["authorized"]:
        raise ValueError("Expected the unchanged V13.6 historical false gate")
    for i,f in enumerate(inv["folds"]):
        old=v136/"frozen"/f"fold-{i}"
        setup=sealed(old/"configuration.json")
        check(v134/"inventory.json",setup["inventory_sha256"])
        if setup["split"]!=f or setup["protocol_sha256"]!=file_sha256(Path("experiments/multi_anatomy/stage1_model_b_v13_6/protocol.json")):
            raise ValueError("Changed historical solver settings or data split")
        check(old/"evaluation.json",archived["fold_evaluations"][i])
        check(v135/f"fold-{i}"/"actor_freeze.json",setup["source_actor_sha256"])
    receipt(out/"authorization.json",{"scope":settings()["authorization"],"base":settings()["base"],
        "historical_gate":archived,"historical_gate_sha256":file_sha256(v136/"retrain_gate.json"),
        "inventory_sha256":file_sha256(v134/"inventory.json"),"protocol_sha256":file_sha256(PROTOCOL),
        "no_new_candidates_measured":True,"synthetic_training_scope":"existing K50 manifest, at most four sampled descendants per parent"})
    print("Preserved V13.6 G4 historical gate. V13.6-B authorized for R2 and JH.",flush=True)


def source_cached(folder, name):
    p=folder/f"{name}.json"
    return sealed(p) if p.with_suffix(".sha256").exists() else None


def training_pool(raw,prior,path,old):
    cache=source_cached(path.parent,path.stem)
    n=Numbering(raw,prior,*config())
    if cache is None:
        other,bundle=generate(raw,prior,old,[])
        other.clear()
        receipt(path,bundle)
    else:
        bundle=cache
    payload=consistent(n,bundle["pools"])
    n.clear()
    return payload,bundle["partitions"]


def truth(ref,arm):
    return ref["qualified_targets"],ref["counts"][arm]


def synthetic_rows(item,ref,arm,sid,manifest,prior,frozen,cfg):
    categories=cfg["synthetic_categories"]
    by_kind={}
    for d in manifest["variants"]:
        if d["parent"]==sid and d["kind"] in categories:
            by_kind.setdefault(d["kind"],d)
    result={}
    for kind,d in sorted(by_kind.items()):
        raw,synthetic_ref,metadata=variant(item,ref,arm,sid,d["index"],manifest["settings"]["seed"],
                    manifest["bounds"],role="fit",split=d["split"],kind=kind)
        if json_value(metadata)!=d:
            raise ValueError("Synthetic descendant differs from the archived K50 manifest")
        oldn,old=scene_pool(raw,prior,config(),synthetic=True)
        n=Numbering(raw,prior,*config())
        conf=archived_parameters()
        partitions,_=solve(evidence(n,conf),conf)
        admitted,_=absolute(partitions,n,conf)
        archive={"old":old,"global":admitted,"expanded":[*old,*admitted]}
        natural=consistent(n,archive)
        controls=altered(n,raw_order(natural,frozen))
        recomputed=consistent(n,archive,controls)
        features,audit=preference_rows(recomputed,truth(synthetic_ref,arm),frozen,cfg)
        result[str(d["index"])]={"pairs":features.tolist(),"audit":audit,"seed":d["seed"],"kind":kind,
                                 "hypotheses":len(recomputed)}
        oldn.clear()
        n.clear()
    return result


def records_from(rows,synthetic):
    return {sid:{"real":[np.asarray(v["pairs"],dtype=float).reshape(-1,9)],
                "synthetic":[np.asarray(s["pairs"],dtype=float).reshape(-1,9) for s in v["synthetic"].values()]
                            if synthetic else []} for sid,v in rows.items()}


def get_head(rows,penalty,amount):
    return head(records_from(rows,bool(amount)),penalty,amount,[v["pool"] for v in rows.values()])


def policies(cfg):
    return [{"retain":True}, *({"margin":m,"override":r} for m in cfg["confidence_margins"] for r in cfg["override_margins"])]


def metrics_for(pred,base,counts,q):
    outcome=label_map(pred)
    old=label_map(base)
    correct,assigned=scores_from_counts(outcome,counts)
    base_correct,base_assigned=scores_from_counts(old,counts)
    damaged=sum(counts[str(k)][v] for k,v in old.items() if v and outcome.get(k)!=v and str(k) in counts)
    return correct,assigned,q,damaged,base_correct,base_assigned


def validation(n,pool,parts,frozen,pick,archives,new_heads,ref,arm,cfg):
    q,counts=truth(ref,arm)
    b=frozen_emit(n,archives,frozen,pick,[])
    old=raw_order(archives,frozen)
    old_map=old[0]["labels"] if old else {}
    scores={}
    for label,model in new_heads.items():
        ranked=raw_order(pool,model)
        raw=ranked[0]["labels"] if ranked else {}
        scores[label]={"raw":scores_from_counts(raw,counts)[0],"qualified":q,"policy":[]}
        for policy in policies(cfg):
            result,_=calibrated_candidate(n,ranked,b,old_map,parts,model,policy)
            scores[label]["policy"].append(metrics_for(result,b,counts,q))
    return scores


def choose_hyperparameters(groups,cfg):
    values={}
    for sid,scene in groups.items():
        for title, met in scene.items():
            values.setdefault(title,[]).append((sid,met))
    heads={}
    for name,labels in (("E3",[k for k in values if k.endswith("/0.0")]),
                        ("E4",[k for k in values if not k.endswith("/0.0")])):
        heads[name]=max(labels,key=lambda k:(np.mean([v["raw"]/v["qualified"] for _,v in values[k]]),-float(k.split("/")[0]),
                                            -float(k.split("/")[1])))
    policy={}
    for arm,key in heads.items():
        priority=[]
        observations=values[key]
        for i,s in enumerate(policies(cfg)):
            c,a,q,loss,base,bassign=np.asarray([m["policy"][i] for _,m in observations]).T
            permit=(sum(loss)<=cfg["guard_correct_damage"]*sum(base) and sum(c<.2*q)<=sum(base<.2*q)
                    and sum(a==0)<=sum(bassign==0))
            priority.append({"policy":s,"raw":sum(v["raw"] for _,v in observations),"qualified":int(sum(q)),
                             "correct":int(sum(c)),"baseline":int(sum(base)),"damage":int(sum(loss)),
                             "priority":[bool(permit),float(np.mean(c/q)),int(sum(c)),-int(sum(loss))]})
        policy[arm]={"parameters":key,"choice":max(priority,key=lambda d:tuple(d["priority"])),"frontier":priority}
    return policy


def inner_fit(v134,v135,v136,out,index,arm):
    cfg=settings()
    fixed=v136/"frozen"/f"fold-{index}"/arm
    original_pick=choice(v135/f"fold-{index}",arm)[2]
    original=v135/f"fold-{index}"/arm
    refs_all={}
    stats_by_parent={}
    training={}
    selections={}
    specs=[(p,w) for p,w in product(cfg["penalties"],[0.,*cfg["synthetic_weights"]])]
    for i,(split,(prior,fit_old,val_old),frozen) in enumerate(inner_models(v134,v135,index,arm)):
        folder=out/"inner"/str(i)
        result=source_cached(folder,"records")
        if result is None:
            r=read_cache(v134,split["fit"]+split["validation"])
            global_cache=fixed/"inner"/str(i)
            pools={}
            partitions={}
            archives={}
            for sid in r:
                legacy=(fit_old if sid in fit_old else val_old)[sid]
                got=source_cached(global_cache,sid)
                path=folder/"generated"/f"{sid}.json"
                if got is not None:
                    actual=Numbering(r[sid][arm],prior,*config())
                    values,part=consistent(actual,got["pools"]),got["partitions"]
                    actual.clear()
                else:
                    values,part=training_pool(r[sid][arm],prior,path,legacy)
                pools[sid]=values
                partitions[sid]=part
                archives[sid]=legacy
            refs=read_cache(v134,split["fit"]+split["validation"],with_reference=True)
            synth=sealed(original/f"inner-{i}"/"train.json")
            if synth["parent_fit"]!=split["fit"] or synth["parent_validation"]!=split["validation"]:
                raise ValueError("Original K50 synthetic manifest does not match the inner parent split")
            batches={}
            held={}
            for sid in split["fit"]+split["validation"]:
                ref=refs[sid][1]
                matrix,audit=preference_rows(pools[sid],truth(ref,arm),frozen,cfg)
                rec={"pairs":matrix.tolist(),"audit":audit,"pool":pools[sid],"synthetic":{}}
                if sid in split["fit"]:
                    rec["synthetic"]=synthetic_rows(r[sid],ref,arm,sid,synth,prior,frozen,cfg)
                    batches[sid]=rec
                else:
                    held[sid]=rec
            heads={f"{p}/{w}":get_head(batches,p,w) for p,w in specs}
            evaluation={}
            for sid in split["validation"]:
                m=Numbering(r[sid][arm],prior,*config())
                evaluation[sid]=validation(m,pools[sid],partitions[sid],frozen,original_pick,archives[sid],
                                            heads,refs[sid][1],arm,cfg)
                m.clear()
            result={"split":split,"heads":heads,"fitting":batches,"held":held,"validation":evaluation,
                    "source_priors_sha256":file_sha256(v134/f"fold-{index}"/f"inner-{i}/priors.json")}
            receipt(folder/"records.json",result)
        if result["split"]!=split:
            raise ValueError("Cannot use receipts from a different inner split")
        selections.update(result["validation"])
        training.update(result["held"])
        stats_by_parent.update({sid:(prior,frozen) for sid in split["validation"]})
        refs_all.update(read_cache(v134,split["validation"],with_reference=True))
        print("Completed grouped inner comparison",index,arm,i,flush=True)
    picked=choose_hyperparameters(selections,cfg)
    for j, sidset in enumerate([sealed(out/"inner"/str(i)/"records.json")["split"]["validation"] for i in range(3)]):
        for key,v in picked.items():
            raw=[selections[s][v["parameters"]] for s in sidset]
            v.setdefault("split_raw_macro",[]).append(float(np.mean([m["raw"]/m["qualified"] for m in raw])))
    cross=source_cached(out,"crossfit")
    if cross is None:
        manifest=sealed(original/"outer/train.json")
        if set(manifest["parent_fit"])!=set(training):
            raise ValueError("Outer-training synthetic ancestry differs from cross-fitted parents")
        for sid,(measured,ref) in refs_all.items():
            prior,frozen=stats_by_parent[sid]
            training[sid]["synthetic"]=synthetic_rows(measured,ref,arm,sid,manifest,prior,frozen,cfg)
        cross={"records":training,"choices":picked,"parents":sorted(training)}
        receipt(out/"crossfit.json",cross)
    chosen_heads={name:get_head(cross["records"],*map(float,row["parameters"].split("/"))) for name,row in picked.items()}
    use_synthetic=(sum(a>b for a,b in zip(picked["E4"]["split_raw_macro"],picked["E3"]["split_raw_macro"],strict=True))>=2 and
                   picked["E4"]["choice"]["priority"][0] and
                   picked["E4"]["choice"]["correct"]>picked["E3"]["choice"]["correct"])
    selected="E4" if use_synthetic else "E3"
    result={"heads":chosen_heads,"choices":picked,"override_head":selected}
    receipt(out/"heads.json",result)
    return result


def actor_number(raw,prior,bundle,frozen,pick,fitted,policy_override=None):
    n=Numbering(raw,prior,*config())
    pools=bundle["pools"]
    parts=bundle["partitions"]
    for historic,which in (("G0","old"),("G1","global"),("G2","expanded")):
        replay=frozen_emit(n,pools[which],frozen,pick,parts if historic!="G0" else [])
        if label_map(replay)!=label_map(bundle["rules"][historic]):
            raise ValueError(f"Archived V13.6 {historic} output did not replay")
    new=consistent(n,pools)
    archive_by_key={key_of(h):h for h in pools["expanded"]}
    differences={}
    for h in new:
        old=archive_by_key[key_of(h)]
        x=np.abs(np.asarray(old["features"])-np.asarray(h["features"]))
        differences[h["id"]]=x.tolist()
    head3=fitted["heads"]["E3"]
    head4=fitted["heads"]["E4"]
    rankings={"E0":raw_order(pools["old"],frozen),"E1":raw_order(pools["expanded"],frozen),
              "E2":raw_order(new,frozen),"E3":raw_order(new,head3),"E4":raw_order(new,head4)}
    old=bundle["rules"]
    rules={"H0":old["H0"],"T1":old["T1"],"E0":old["G0"],"E1":old["G2"],
           "E2":frozen_emit(n,new,frozen,pick,parts),
           "E3":frozen_emit(n,new,head3,{"confidence":"0.0/cautious"},parts),
           "E4":frozen_emit(n,new,head4,{"confidence":"0.0/cautious"},parts)}
    no_prop={"E0":bundle["filtered_without_propagation"]["G0"],"E1":bundle["filtered_without_propagation"]["G2"]}
    unit,_=pick["confidence"].split("/")
    no_prop.update({name:label_map(n.apply(rankings[name],[],float(unit)*frozen["margin_unit"] if name=="E2" else 0.,None))
                    for name in ("E2","E3","E4")})
    actions={}
    front={}
    chosen_head=fitted["override_head"] if policy_override is None else policy_override["head"]
    for title,order in (("E3",rankings["E3"]),("E4",rankings["E4"])):
        head_value=fitted["heads"][title]
        pref=fitted["choices"][title]["choice"]["policy"] if policy_override is None else policy_override["policies"][title]
        actual,name=calibrated_candidate(n,order,rules["E0"],bundle["raw"]["G0"],parts,head_value,pref)
        actions[title]={"action":name,"chosen_policy":pref}
        front[title]=[label_map(calibrated_candidate(n,order,rules["E0"],bundle["raw"]["G0"],
                        parts,head_value,pol)[0]) for pol in policies(settings())]
        if title==chosen_head:
            rankings["E5"]=order
            rules["E5"]=actual
            no_prop["E5"]=no_prop["E0"] if name=="retained" else label_map(
                n.apply(order,[],pref["margin"]*head_value["margin_unit"],None))
    archive_view=lambda order:[{"labels":h["labels"],"score":h["score"],
                                "source":h["source"],"provenance":h.get("provenance",[])}
                               for h in order]
    answer={"rules":rules,"prior_g1":old["G1"],"prior_g3":old["G3"],"candidates":new,
            "pool":pools,"propagated_candidates":bundle["propagated_candidates"],
            "rankings":{key:archive_view(order) for key,order in rankings.items()},
            "no_propagation":no_prop,"descriptors":bundle["descriptors"],
            "actions":actions,"override_head":chosen_head,"frontier":front,
            "feature_difference":differences,"historical_reference_assembly":bundle.get("comparison_assembly"),
            "anchor_admissions":Counter(x["absolute_status"] for x in bundle["absolute_trace"])}
    n.clear()
    return answer


def candidate_shift(labels,counts):
    errors=Counter()
    total=0
    for k,level in labels.items():
        if not level:
            continue
        hist=counts.get(str(k),[])
        for observed,weight in enumerate(hist):
            if weight and observed:
                errors[level-observed]+=weight
                total+=weight
    return next((int(diff) for diff,n in errors.items() if diff and n>=.65*total),0)


def evaluate(folder,items,previous=None):
    freeze=sealed(folder/"actor_freeze.json")
    check(folder/"configuration.json",freeze["configuration_sha256"])
    earlier=sealed(previous/"evaluation.json")["cases"] if previous else {}
    result={}
    cfg=config()
    for item,ref in items:
        sid=item[0]
        p=folder/"actor"/f"{sid}.json"
        check(p,freeze["actors"][sid])
        record=sealed(p)
        if ref is None:
            ref=reference_data(item[-1])
        xyz,_=case_context(item,cfg[1])
        edge=qualified_anchor(xyz,ref,cfg[1])
        result[sid]={}
        for arm,row in record.items():
            cloud=item[3][arm]
            exact=perfect_mask(cloud,ref)
            saved=export_mask(folder/"evaluator"/sid/f"{arm}.npz",exact)
            old=earlier.get(sid,{}).get(arm)
            if old:
                path=Path(old["oracle_mask"]["path"])
                check(path,old["oracle_mask"]["sha256"])
                with np.load(path,allow_pickle=False) as before:
                    for key,expected in (("vertex_index",exact.indices),("oracle_correct_mask",exact.mask),
                                         ("target_qualified",exact.target),("oracle_level",exact.levels)):
                        if not np.array_equal(before[key],expected):
                            raise ValueError(f"Frozen Oracle input differs on {sid}/{arm}/{key}")
            base=cluster_score(cloud,ref)
            current={name:score(cloud,view,ref,base,edge,exact) for name,view in row["rules"].items()}
            if old:
                for new,before in (("E0","G0"),("E1","G2")):
                    if json_value(current[new]["domains"])!=old["scores"][before]["domains"]:
                        raise ValueError(f"Archived {before} point-domain replay differs")
                for key,method in (("prior_g1","G1"),("prior_g3","G3")):
                    reproduced=score(cloud,row[key],ref,base,edge,exact)
                    if json_value(reproduced["domains"])!=old["scores"][method]["domains"]:
                        raise ValueError(f"Archived {method} point-domain replay differs")
            changes={name:preservation(cloud,row["rules"]["E0"],view,ref,base,before_score=current["E0"],
                                        after_score=current[name])
                     for name,view in row["rules"].items() if name!="E0"}
            owner=qualified_owners(cloud,row["descriptors"],ref)
            counts={str(k):v for k,v in level_counts(cloud,ref).items()}
            q=int(exact.target.sum())
            pool_oracles={}
            for key,candidates in row["pool"].items():
                raw=max((scores_from_counts(h["labels"],counts)[0] for h in candidates),default=0)
                prop=max((scores_from_counts(h,counts)[0] for h in row["propagated_candidates"][key]),default=0)
                pool_oracles[key]={"raw_best":raw,"propagated_best":prop,"count":len(candidates)}
                if old and pool_oracles[key]!= {k:old["pools"][key][k] for k in ("raw_best","propagated_best","count")}:
                    raise ValueError(f"Oracle ceiling or frozen pool membership differs on {sid}/{arm}/{key}")
            utility={key_of(h):scores_from_counts(h["labels"],counts)[0] for h in row["candidates"]}
            audit={"features":[],"ranking":{}}
            archive={key_of(h):h for h in row["pool"]["expanded"]}
            frozen_scores={key_of(h):h["score"] for h in row["rankings"]["E1"]}
            for h in row["candidates"]:
                key=key_of(h)
                audit["features"].append({"kind":source(h),"sources":h["provenance"],
                    "features_archived":archive[key]["features"],"features_recomputed":h["features"],
                    "frozen_score":frozen_scores[key],"utility":utility[key]/q,
                    "shift":candidate_shift(h["labels"],counts),"pairs":pair_counts(h["labels"],owner)})
            l3={k for k,v in owner.items() if v==3}
            for name,ranked in row["rankings"].items():
                raw=ranked[0]["labels"] if ranked else {}
                pool="old" if name=="E0" else "expanded"
                raw_correct=scores_from_counts(raw,counts)[0]
                filtered=scores_from_counts(row["no_propagation"][name],counts)[0]
                final_correct=current[name]["domains"]["target_semantic"]["correct"]
                all_ranked=[]
                for i,h in enumerate(ranked,1):
                    labels=h["labels"]
                    group=group_sets(labels).get(3,set())&owner.keys()
                    clean=bool(group and group<=l3)
                    all_ranked.append({"rank":i,"correct":scores_from_counts(labels,counts)[0],
                        "source":source(h) if h["provenance"] else h["source"],"score":h["score"],
                        "clean_l3":sorted(group) if clean else [],"complete_l3":bool(clean and group==l3)})
                audit["ranking"][name]={"raw_correct":raw_correct,"raw_regret":pool_oracles[pool]["raw_best"]-raw_correct,
                       "after_confidence":filtered,"propagation_delta":final_correct-filtered,
                       "pairs":pair_counts(raw,owner),"best_candidate_rank":max(all_ranked,key=lambda h:h["correct"],
                                                                             default={"rank":None})["rank"],
                       "ranked_clean_l3":[h for h in all_ranked if h["clean_l3"]],
                       "top":all_ranked[0] if all_ranked else None}
                if old and name in ("E0","E1") and raw_correct!=old["rank"]["G0" if name=="E0" else "G2"]["raw_correct"]:
                    raise ValueError("Archived raw ranking does not reproduce")
            caudal={}
            initial=label_map(row["rules"]["E0"])
            for name,rule in row["rules"].items():
                assigned=label_map(rule)
                caudal[name]={str(l):{
                    "formerly_correct":sum(counts.get(str(k),[0]*6)[l] for k,v in initial.items() if v==l),
                    "preserved":sum(counts.get(str(k),[0]*6)[l] for k,v in initial.items()
                                    if v==l and assigned.get(k)==l),
                    "correct":sum(counts.get(str(k),[0]*6)[l] for k,v in assigned.items() if v==l)} for l in (4,5)}
            frontier={method:[metrics_for({"clusters":[{"id":int(k),"level":v} for k,v in label.items()]},
                            row["rules"]["E0"],counts,q) for label in paths] for method,paths in row["frontier"].items()}
            result[sid][arm]={"scores":current,"preservation":changes,"pools":pool_oracles,"oracle":saved,
                              "audit":audit,"frontier":frontier,"actions":row["actions"],"caudal":caudal,
                              "override_head":row["override_head"],"anchor_admissions":row["anchor_admissions"]}
        print("Verified exact measured pool and ranking",sid,flush=True)
    receipt(folder/"evaluation.json",{"cases":result,"actor_freeze_sha256":file_sha256(folder/"actor_freeze.json")})
    return result


def fold_run(v134,v135,v136,out,index):
    authorization=sealed(out/"authorization.json")
    check(v136/"retrain_gate.json",authorization["historical_gate_sha256"])
    inv=sealed(v134/"inventory.json")
    split=inv["folds"][index]
    old=v136/"frozen"/f"fold-{index}"
    folder=out/f"fold-{index}"
    if (folder/"evaluation.sha256").exists():
        return sealed(folder/"evaluation.json")
    models={arm:inner_fit(v134,v135,v136,folder/arm,index,arm) for arm in settings()["arms"]}
    receipt(folder/"configuration.json",{"split":split,"protocol_sha256":file_sha256(PROTOCOL),
                                "authorization_sha256":file_sha256(out/"authorization.json"),
                                "fitted_heads":models,"upstream_frozen_sha256":file_sha256(old/"actor_freeze.json")})
    actors={}
    for sid,raw in read_cache(v134,split["validation"]).items():
        upstream=archive_actor(old,sid)
        out_actor={}
        for arm in settings()["arms"]:
            prior,frozen,pick=choice(v135/f"fold-{index}",arm)
            out_actor[arm]=actor_number(raw[arm],prior,upstream[arm],frozen,pick,models[arm])
        path=folder/"actor"/f"{sid}.json"
        receipt(path,out_actor)
        actors[sid]=file_sha256(path)
    receipt(folder/"actor_freeze.json",{"actors":actors,"configuration_sha256":file_sha256(folder/"configuration.json")})
    return evaluate(folder,development(v134.parent,v134,split["validation"],references=True),old)



def read_folds(out):
    cases={}
    for i in range(4):
        path=out/f"fold-{i}"
        report=sealed(path/"evaluation.json")
        check(path/"actor_freeze.json",report["actor_freeze_sha256"])
        if set(cases)&set(report["cases"]):
            raise ValueError("A measured anatomy was scored twice")
        cases.update(report["cases"])
    if len(cases)!=28:
        raise ValueError("D28 measurement cohort is incomplete")
    return cases


def all_scores(cases,arm):
    ids=list(cases)
    baseline={sid:r[arm]["scores"]["E0"] for sid,r in cases.items()}
    all_values={}
    for name in cases[ids[0]][arm]["scores"]:
        per_case={sid:r[arm]["scores"][name] for sid,r in cases.items()}
        values=summary(per_case)
        changes=Counter()
        for sid in ids:
            changes.update({k:v for k,v in cases[sid][arm]["preservation"].get(name,{}).items() if isinstance(v,int)})
        all_values[name]={"summary":values,"guard":eligible(cases,ids,arm,name,values,summary(baseline)),
                          "changes":dict(changes),
                          "paired_vs_E0":paired_targets(per_case,baseline,**settings()["bootstrap"]) if name!="E0" else None}
    return all_values


def development_choice(cases):
    results={arm:all_scores(cases,arm) for arm in settings()["arms"]}
    selections={}
    preferred=[]
    for arm,table in results.items():
        measured={sid:c[arm]["scores"]["E3"] for sid,c in cases.items()}
        synthetic={sid:c[arm]["scores"]["E4"] for sid,c in cases.items()}
        effect=paired_targets(synthetic,measured,**settings()["bootstrap"])["target_overall"]
        synthetic_supported=effect["micro_95_interval"][0]>0.
        candidates=["E3","E4","E5"] if synthetic_supported else ["E3","E5"]
        baseline=table["E0"]["summary"]["domains"]["target_semantic"]
        passing=[]
        for k in candidates:
            s=table[k]["summary"]
            d=s["domains"]["target_semantic"]
            if (table[k]["guard"] and d["overall_accuracy"]>baseline["overall_accuracy"] and
                    d["overall_accuracy_anatomy_macro"]>baseline["overall_accuracy_anatomy_macro"]):
                passing.append(k)
        best=max(passing,key=lambda k:selection_score(table[k]["summary"])) if passing else None
        alternative=[k for k in candidates if k!="E5" or any(
            c[arm]["actions"][c[arm]["override_head"]]["action"]!="retained" for c in cases.values())]
        diagnostic=max(alternative,key=lambda k:selection_score(table[k]["summary"]))
        if best:
            preferred.append((selection_score(table[best]["summary"]),arm,best))
        selections[arm]={"qualified":best,"diagnostic":diagnostic,
                         "synthetic_vs_measured":effect,"prefer_measured_only":not synthetic_supported}
    _,arm,method=max(preferred) if preferred else (None,"R2","E0")
    return {"cases":cases,"summaries":results,"by_representation":selections,"selection":{"arm":arm,"method":method}}


def refit_all(v134,v135,out,arm):
    cases={}
    hyper=[]
    for i in range(4):
        path=out/f"fold-{i}"/arm
        h=sealed(path/"heads.json")
        cross=sealed(path/"crossfit.json")["records"]
        for sid,record in cross.items():
            if sid not in cases:
                cases[sid]=record["synthetic"]
        hyper.append(h)
    actual={}
    for i in range(4):
        folder=out/f"fold-{i}"
        names=sealed(folder/"configuration.json")["split"]["validation"]
        refs=read_cache(v134,names,with_reference=True)
        frozen=choice(v135/f"fold-{i}",arm)[1]
        for sid in names:
            row=archive_actor(folder,sid)[arm]
            candidates=row["candidates"]
            matrix,audit=preference_rows(candidates,truth(refs[sid][1],arm),frozen,settings())
            actual[sid]={"pairs":matrix.tolist(),"audit":audit,"pool":candidates,
                         "synthetic":cases[sid]}
    if len(actual)!=28:
        raise ValueError("Final fit must use all 28 outer-cross-fitted parents")
    fitted={}
    policies_at_lock={}
    for name in ("E3","E4"):
        quota=Counter(h["choices"][name]["parameters"] for h in hyper)
        selected=min(quota,key=lambda k:(-quota[k],k))
        fitted[name]=get_head(actual,*map(float,selected.split("/")))
        policies_at_lock[name]=mode_policy([h["choices"][name]["choice"]["policy"] for h in hyper])
    votes=Counter(h["override_head"] for h in hyper)
    best=min(votes,key=lambda k:(-votes[k],k))
    return {"heads":fitted,"override":{"policies":policies_at_lock,"head":best},
            "fit_parent_ids":sorted(actual),
            "crossfit_sha256":[file_sha256(out/f"fold-{i}"/arm/"crossfit.json") for i in range(4)]}


def historical_jh(v134,v135,out_item,role,prior,raw):
    sid=out_item[0]
    old=archive_actor(v134/"locked"/role,sid)["JH"]
    baseline=old["verifier_ranking"]["deterministic"]
    frozen_models=[choice(v135/f"fold-{i}","JH") for i in range(4)]
    head={**frozen_models[0][1],"coefficients":np.mean([v[1]["coefficients"] for v in frozen_models],axis=0).tolist(),
          "margin_unit":float(np.median([v[1]["margin_unit"] for v in frozen_models]))}
    settings={"confidence":min(Counter(r[2]["confidence"] for r in frozen_models),
                               key=lambda x:(-sum(r[2]["confidence"]==x for r in frozen_models),x))}
    n,bundle=generate(raw,prior,baseline,old["groups"]["after"])
    control=frozen_emit(n,bundle["pools"]["old"],head,settings,[])
    start={"rules":{"H0":old["rules"]["H0"],"T1":old["rules"]["T1"],METHOD:control}}
    bundle=number(n,bundle,start,head,settings,{"retain":True})
    bundle["comparison_assembly"]="JH historical diagnostic pool built once under locked D28 priors; E0 uses four archived outer heads averaged"
    return bundle,head,settings


def locked_run(v134,v135,v136,out):
    cases=read_folds(out)
    development_report=development_choice(cases)
    receipt(out/"development.json",development_report)
    locked={arm:refit_all(v134,v135,out,arm) for arm in settings()["arms"]}
    d28=sealed(v134/"locked/configuration.json")
    priors={"R2":choice(v135/"locked","R2")[0],"JH":d28["priors"]["JH"]}
    r2_frozen=choice(v135/"locked","R2")[1:]
    lock={"selection":development_report["selection"],"by_representation":development_report["by_representation"],
          "models":locked,"priors":priors,"protocol":settings(),"development_sha256":file_sha256(out/"development.json"),
          "authorization_sha256":file_sha256(out/"authorization.json"),
          "archive_historical_sha256":file_sha256(v136/"historical.json"),
          "JH_historical_baseline":"fold-head ensemble diagnostic; JH had no sealed all-D28 head in V13.6"}
    receipt(out/"locked/configuration.json",lock)
    result={}
    for role in ("calibration","retrospective"):
        directory=out/"locked"/role
        roster=list(historical(v134.parent,v134,role))
        old=v136/"locked"/role
        receipt(directory/"configuration.json",lock)
        actors={}
        for item in roster:
            sid=item[0]
            existing=archive_actor(old,sid)["R2"]
            _,shape=geometry(item,config()[1])
            old_jh,head_jh,config_jh=historical_jh(v134,v135,item,role,priors["JH"],shape["JH"])
            data={}
            for arm,raw,frozen_map,head,pick in (("R2",shape["R2"],existing,*r2_frozen),
                                                 ("JH",shape["JH"],old_jh,head_jh,config_jh)):
                models=locked[arm]
                data[arm]=actor_number(raw,priors[arm],frozen_map,head,pick,models,
                                       policy_override=models["override"])
            path=directory/"actor"/f"{sid}.json"
            receipt(path,data)
            actors[sid]=file_sha256(path)
        receipt(directory/"actor_freeze.json",{"actors":actors,"configuration_sha256":file_sha256(directory/"configuration.json")})
        seen=evaluate(directory,((x,None) for x in roster),old)
        result[role]={"cases":seen,"summary":{arm:all_scores(seen,arm) for arm in settings()["arms"]}}
    receipt(out/"historical.json",{"cohorts":result,"configuration_sha256":file_sha256(out/"locked/configuration.json")})
    print("Historical evaluation completed with frozen development choices",lock["selection"],flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("audit","fold","historical"))
    for name in ("v134","v135","v136","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--index",type=int,choices=range(4),default=0)
    a=parser.parse_args()
    if a.stage=="audit":
        ancestry(a.v134,a.v135,a.v136,a.out)
    elif a.stage=="fold":
        fold_run(a.v134,a.v135,a.v136,a.out,a.index)
    else:
        locked_run(a.v134,a.v135,a.v136,a.out)


if __name__=="__main__":
    main()
