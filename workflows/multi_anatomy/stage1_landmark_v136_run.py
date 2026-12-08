"""Run frozen and conditional numbering comparisons on anatomy-disjoint folds."""

import argparse
from collections import Counter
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
from .stage1_landmark_v135a_rank import differences, fit, raw_order, with_utilities
from .stage1_landmark_v135a_run import read_inner
from .stage1_landmark_v136_solver import absolute, canonical, evidence, scored_pool, solve

PROTOCOL=Path("experiments/multi_anatomy/stage1_model_b_v13_6/protocol.json")
METHOD="S5-K50"
DEVELOPMENT_CASES=("s1029","s1123","s1373","s1391")
HISTORICAL_CASES=("s0344","s1372","s1233","s1395","s1404")


def parameters():
    return read_json(PROTOCOL)


def archive_actor(folder,sid):
    freeze=sealed(folder/"actor_freeze.json")
    check(folder/"configuration.json",freeze["configuration_sha256"])
    path=folder/"actor"/f"{sid}.json"
    check(path,freeze["actors"][sid])
    return sealed(path)


def choice(folder,arm):
    settings=sealed(folder/"configuration.json")
    fitting=settings["priors"][arm]["0"]
    if "fold" in settings:
        select=settings["choices"][arm][METHOD]
        head=settings["heads"][arm][METHOD][select["key"]]
    else:
        select=settings["choices"][METHOD]
        head=settings["heads"][METHOD][select["key"]]
    return fitting,head,select


def legacy_trace(n,groups):
    tracks={}
    for name,t in n.tracks.items():
        walks=[*t["hypotheses"],*t["reverse_hypotheses"]]
        tracks[name]={"rejected":t["rejected"],
                      "members":sorted({c for h in walks for p in h["positions"] for c in p["members"]}),
                      "representatives":sorted({p["representative"] for h in walks for p in h["positions"]})}
    return {"anchor_valid":n.anchor["valid"],"anchor_reason":n.anchor.get("reason"),
            "tracks":tracks,"group_members":[p["members"] for p in groups],
            "group_with_fragments":[sorted({*p["members"],*(x["id"] for x in p.get("suppression",[]))}) for p in groups],
            "rows":{str(r["id"]):{"track":r["track"],"points":r["point_count"],"s":r["s_common"]}
                    for r in n.rows}}


def pilot(v134,v135,out):
    inventory=sealed(v134/"inventory.json")
    study=sealed(v135/"development.json")
    baseline={}
    special={}
    for i,fold in enumerate(inventory["folds"]):
        previous=v135/f"fold-{i}"
        stamp=sealed(previous/"configuration.json")
        if stamp["fit"]!=fold["fit"] or stamp["validation"]!=fold["validation"]:
            raise ValueError("Frozen V13.5-A and V13.4-B folds disagree")
        fit_prior,head,pick=choice(previous,"R2")
        inputs=read_cache(v134,fold["validation"])
        ref=read_cache(v134,fold["validation"],with_reference=True)
        for sid,scene in inputs.items():
            old=archive_actor(previous,sid)["R2"]
            hist=ref[sid][1]["counts"]["R2"]
            q=ref[sid][1]["qualified_targets"]
            truths=study["cases"][sid]["R2"]
            pool=old["domains"]["0"]["pool"]
            raw=raw_order(pool,head)
            top=scores_from_counts(raw[0]["labels"],hist)[0] if raw else 0
            cand=max((scores_from_counts(r["labels"],hist)[0] for r in raw),default=0)
            correct,assigned=scores_from_counts(label_map(old["rules"][METHOD]),hist)
            target=truths["scores"][METHOD]["domains"]["target_semantic"]
            oracle=truths["domain_analysis"]["0"]
            if (correct,assigned,cand,top)!=(target["correct"],target["assigned"],oracle["pool_best"],
                                            oracle["ranking"][METHOD]["raw_correct"]):
                raise ValueError(f"Archived rank or numbered result changed on {sid}")
            baseline[sid]={"qualified":q,"correct":correct,"assigned":assigned,"raw":top,
                           "pool":cand,"perfect":oracle["perfect"]}
            if sid in DEVELOPMENT_CASES:
                n=Numbering(scene["R2"],fit_prior,*config())
                trace=legacy_trace(n,old["domains"]["0"]["groups"])
                special[sid]={**trace,"counts":baseline[sid],"owners":ref[sid][1]["owners"]["R2"],
                              "old_top":raw[0]["labels"] if raw else {},
                              "old_hypotheses":[r["labels"] for r in pool],"setting":pick["confidence"]}
                n.clear()
    totals={key:sum(r[key] for r in baseline.values()) for key in next(iter(baseline.values()))}
    if len(baseline)!=28 or totals["qualified"]!=34023:
        raise ValueError("Baseline replay did not cover the frozen D28")
    # Keep the feasibility pilot on the declared fitting side and use actor inputs alone.
    chosen=sorted(inventory["folds"][0]["fit"])[:3]
    prior=choice(v135/"fold-0","R2")[0]
    samples={}
    for sid,x in read_cache(v134,chosen).items():
        n=Numbering(x["R2"],prior,*config())
        problem=evidence(n,parameters())
        parts, info=solve(problem,parameters())
        _, starts=absolute(parts,n,parameters())
        samples[sid]={**info,"clusters":len(problem.ids),"starts":len(starts)}
        n.clear()
    receipt(out/"baseline.json",{"cases":baseline,"counts":totals,"development_diagnostics":special,
           "actor_pilot":samples,"source_development_sha256":file_sha256(v135/"development.json"),
           "source_inventory_sha256":file_sha256(v134/"inventory.json"),"protocol_sha256":file_sha256(PROTOCOL)})
    print("Reproduced G0 D28",totals,"actor pilot",samples,flush=True)


def relative_record(result,parts,n):
    if not parts:
        return result
    p=parts[0]
    ids={k:s for k,s in zip(p["indices"],p["slots"],strict=True) if s}
    for row in result["clusters"]:
        if row["id"] in ids:
            row["relative"]=ids[row["id"]]
            row["reason"]="relative assignment without admissible absolute start"
            row["reason_code"]="no_absolute_start"
    result["positions"]=[]
    for slot in sorted(set(ids.values())):
        members=[k for k,s in ids.items() if s==slot]
        rows=[n.by_id[k] for k in members]
        names=sorted({r["track"] for r in rows if r["track"]})
        result["positions"].append({"slot":slot-1,"center":float(np.mean([r["s_common"] for r in rows])),
                                    "members":members,"tracks":names,"families":sorted({r["part"] for r in rows}),
                                    "quality":float(np.median([r["reliability"] for r in rows])),
                                    "support": min(1.,len(names)/4),"level":None,"duplicate_ids":[],
                                    "missing_tracks":[],"bilateral":False})
    return result


def generate(raw,prior,old_pool,old_groups):
    n=Numbering(raw,prior,*config())
    setup=parameters()
    problem=evidence(n,setup)
    parts,info=solve(problem,setup)
    proposed,trace=absolute(parts,n,setup)
    combined=scored_pool(n,proposed,old_pool)
    standalone=scored_pool(n,proposed)
    old_keys={key_of(h) for h in old_pool}
    new_keys={key_of(h) for h in standalone}
    deltas=[sum(a!=b for a,b in zip(x["slots"],y["slots"],strict=True))
            for i,x in enumerate(parts) for y in parts[i+1:]]
    declared={"pools":{"old":old_pool,"global":standalone,"expanded":combined},
              "partitions":parts,"absolute_trace":trace,"solver":{**info,"raw_global":len(new_keys),
                  "new_unique":len(new_keys-old_keys),"pairwise_hamming_median":float(np.median(deltas)) if deltas else 0},
              "structural":{"ids":problem.ids.tolist(),"longitudinal":problem.center.tolist(),
                  "reliability":problem.reliability.tolist(),
                  "strong_order":[[int(problem.ids[a]),int(problem.ids[b])] for a,b in np.argwhere(problem.order)]},
              "legacy_trace":legacy_trace(n,old_groups),"descriptors":n.rows}
    return n,declared


def frozen_emit(n, pool,head,pick,parts,*,best=False):
    unit,policy=pick["confidence"].split("/")
    ranked=raw_order(pool,head)
    result=n.apply(ranked,[],float(unit)*head["margin_unit"],policy,best)
    return relative_record(result,parts,n) if not ranked else result


def guarded_emit(n,ranked,old,base,head,policy,parts,*,best=False):
    if policy.get("retain"):
        return base
    unit=head["margin_unit"]
    if ranked and old and key_of(ranked[0])!=key_of(old[0]) and ranked[0]["score"]-old[0]["score"]<policy["override"]*unit:
        return base
    result=n.apply(ranked,[],policy["margin"]*unit,"cautious",best)
    return relative_record(result,parts,n) if not ranked else result


def inner_models(v134,v135,ix,arm):
    group=sealed(v134/"inventory.json")
    fold=group["folds"][ix]
    *_,protocol=config()
    inner=fold_members(fold["fit"],group["groups"],protocol["fold_seed"]+ix+1,protocol["inner_folds"])
    frozen=choice(v135/f"fold-{ix}",arm)[2]
    return [(s, read_inner(v134,ix,j,s,arm),
             sealed(v135/f"fold-{ix}"/arm/f"inner-{j}"/"train.json")["heads"][METHOD][frozen["key"]])
            for j,s in enumerate(inner)]


def policy_grid():
    c=parameters()
    return [{"retain":True}, *({"margin":m,"override":r} for m in c["confidence_margin_fractions"]
                                for r in c["override_margin_fractions"])]


def choose_policy(scenes):
    grid=policy_grid()
    values=[[] for _ in grid]
    for n,data,head,ref,arm,frozen in scenes:
        hist,q=ref["counts"][arm],ref["qualified_targets"]
        old=raw_order(data["pools"]["old"],head)
        ranked=raw_order(data["pools"]["expanded"],head)
        base=n.apply(raw_order(data["pools"]["old"],frozen),[],0.,"cautious")
        baseline=label_map(base)
        bc,ba=scores_from_counts(baseline,hist)
        for i,policy in enumerate(grid):
            r=guarded_emit(n,ranked,old,base,head,policy,data["partitions"])
            trial=label_map(r)
            c,a=scores_from_counts(trial,hist)
            harm=sum(hist[str(k)][v] for k,v in baseline.items() if v and trial.get(k)!=v and str(k) in hist)
            values[i].append((c,a,q,bc,ba,harm))
        n.clear()
    statistics=[]
    for policy,observations in zip(grid,values,strict=True):
        c,a,q,bc,ba,harm=np.asarray(observations).T
        guard=(sum(harm)<=.01*sum(bc) and sum(c<.2*q)<=sum(bc<.2*q) and sum(a==0)<=sum(ba==0))
        key=(bool(guard),float(np.mean(c/q)),int(sum(c)),-int(sum(harm)),float(sum(c)/max(1,sum(a))))
        statistics.append({"policy":policy,"key":key,"damage":int(sum(harm)),"correct":int(sum(c)),
                           "assigned":int(sum(a)),"baseline_correct":int(sum(bc)),"qualified":int(sum(q))})
    return max(statistics,key=lambda x:x["key"]),statistics


def grouped(v134,v135,folder,index,arm,*,retrain=False):
    locked=folder/("G4_fit.json" if retrain else "G3_fit.json")
    if locked.with_suffix(".sha256").exists():
        return sealed(locked)
    scenes=[]
    fit_records=[]
    held_records=[]
    boot=parameters()
    for i,(split,(prior,fitting,validation),head) in enumerate(inner_models(v134,v135,index,arm)):
        if set(split["fit"]) & set(split["validation"]):
            raise ValueError("Inner fitting and validation parents intersect")
        required=split["fit"]+split["validation"] if retrain else split["validation"]
        actors=read_cache(v134,required)
        generated={}
        for sid,original in actors.items():
            path=folder/"inner"/str(i)/f"{sid}.json"
            if path.with_suffix(".sha256").exists():
                result=sealed(path)
            else:
                n,result=generate(original[arm],prior,(fitting if sid in fitting else validation)[sid],[])
                receipt(path,result)
                n.clear()
            generated[sid]=result
        refs=read_cache(v134,required,with_reference=True)
        if retrain:
            pairs={sid:{"real":[differences(with_utilities(generated[sid]["pools"]["expanded"],refs[sid][1],arm),cap=120)]}
                   for sid in split["fit"]}
            fit_records.append({p:fit(pairs,p,0.) for p in boot["ranker_penalties"]})
            validation_pairs={sid:{"real":[differences(with_utilities(generated[sid]["pools"]["expanded"],
                                                      refs[sid][1],arm),cap=120)]} for sid in split["validation"]}
            held_records.append(validation_pairs)
        start=len(scenes)
        for sid in split["validation"]:
            scenes.append((actors[sid][arm],prior,generated[sid],head,refs[sid][1],arm))
        for k in range(start,len(scenes)):
            if retrain:
                scenes[k]=(*scenes[k],i)
        print("Inner",index,arm,i,"retrain",retrain,flush=True)
    def evaluate(p=None):
        batches=[]
        for row in scenes:
            raw,prior,d,head,ref,arm=row[:6]
            frozen=head
            if p is not None:
                head={**fit_records[row[6]][p],"margin_unit":head["margin_unit"]}
            batches.append((Numbering(raw,prior,*config()),d,head,ref,arm,frozen))
        return choose_policy(batches)
    if retrain:
        options=[(p,*evaluate(p)) for p in boot["ranker_penalties"]]
        selected, winner, _ = max(options,key=lambda row:row[1]["key"])
        examples={sid:record for fold in held_records for sid,record in fold.items()}
        head=fit(examples,selected,0.)
        head["margin_unit"]=choice(v135/f"fold-{index}",arm)[1]["margin_unit"]
        output={"policy":winner["policy"],"trials":options,"head":head,
                "crossfit_parent_ids":sorted(examples),"selected_penalty":selected}
    else:
        winner,options=evaluate()
        output={"policy":winner["policy"],"trials":options}
    receipt(locked,output)
    return output


def group_sets(labels):
    levels={}
    for key,value in labels.items():
        if value:
            levels.setdefault(value,set()).add(int(key))
    return levels


def support(groups,owners):
    result={}
    for level in range(1,6):
        wanted={k for k,l in owners.items() if l==level}
        subset=[wanted & g for g in groups if {owners[k] for k in g if k in owners}=={level}]
        result[str(level)]={"qualified":len(wanted),"clean_max":max(map(len,subset),default=0),
                            "full_clean":bool(wanted and any(g==wanted for g in subset))}
    return result


def pair_counts(labels,owners):
    assigned=[(int(k),v,owners[int(k)]) for k,v in labels.items() if v and int(k) in owners]
    positives=sum(a==b for i,a in enumerate(owners.values()) for b in list(owners.values())[i+1:])
    pairs=Counter({"known_same":positives})
    for i,(_,a,la) in enumerate(assigned):
        for _,b,lb in assigned[i+1:]:
            if a==b:
                pairs["predicted_same"]+=1
                pairs["same_correct"]+=int(la==lb)
                pairs["adjacent_join_error"]+=int(abs(la-lb)==1)
            if la!=lb:
                pairs["different_assigned"]+=1
                pairs["ordered_correct"]+=int((a-b)*(la-lb)>0)
    return dict(pairs)


def number(n,payload,base,head,pick,g3,g4=None):
    pools=payload["pools"]
    parts=payload["partitions"]
    reference=base["rules"]
    g0=frozen_emit(n,pools["old"],head,pick,[])
    if label_map(g0)!=label_map(reference[METHOD]):
        raise ValueError("The frozen V13.5-A labels failed exact replay")
    g0=reference[METHOD]
    old=raw_order(pools["old"],head)
    expanded=raw_order(pools["expanded"],head)
    world=raw_order(pools["global"],head)
    rules={"H0":reference["H0"],"T1":reference["T1"],"G0":g0,
           "G1":frozen_emit(n,pools["global"],head,pick,parts),
           "G2":frozen_emit(n,pools["expanded"],head,pick,parts),
           "G3":guarded_emit(n,expanded,old,g0,head,g3,parts)}
    for method,pool in (("G1","global"),("G2","expanded")):
        rules[method+" best"]=frozen_emit(n,pools[pool],head,pick,parts,best=True)
    rules["G3 best"]=guarded_emit(n,expanded,old,g0,head,g3,parts,best=True)
    no_prop={method:label_map(n.apply(ranked,[],0.,None)) for method,ranked in
             (("G0",old),("G1",world),("G2",expanded))}
    if rules["G3"] is g0:
        no_prop["G3"]=no_prop["G0"]
    else:
        no_prop["G3"]=label_map(n.apply(expanded,[],g3["margin"]*head["margin_unit"],None))
    rankings={"G0":old,"G1":world,"G2":expanded,"G3":old if rules["G3"] is g0 else expanded}
    if g4:
        newer=g4["head"]
        old4=raw_order(pools["old"],newer)
        expanded4=raw_order(pools["expanded"],newer)
        rules["G4"]=guarded_emit(n,expanded4,old4,g0,newer,g4["policy"],parts)
        rules["G4 best"]=guarded_emit(n,expanded4,old4,g0,newer,g4["policy"],parts,best=True)
        rankings["G4"]=old if rules["G4"] is g0 else expanded4
        no_prop["G4"]=no_prop["G0"] if rules["G4"] is g0 else label_map(
            n.apply(expanded4,[],g4["policy"]["margin"]*newer["margin_unit"],None))
        payload["unfiltered_retrained_top"]=expanded4[0]["labels"] if expanded4 else {}
    after_propagation={}
    for name,pool in pools.items():
        after_propagation[name]=[propagate({**h,"labels":{int(k):v for k,v in h["labels"].items()}},
                                            n.by_id,n.prior,n.cfg,n.extent,True) for h in pool]
    payload.update(rules=rules, raw={k:r[0]["labels"] if r else {} for k,r in rankings.items()},
                   filtered_without_propagation=no_prop,propagated_candidates=after_propagation)
    n.clear()
    return payload


def feasibility(payload,owners):
    raw=payload["structural"]
    ids=raw["ids"]
    known=canonical(np.array([6-owners[k] if k in owners else 0 for k in ids]))
    rows={k:l for k,l in zip(ids,known,strict=True) if l}
    violations=[{"constraint":"strong within-track order","cluster_ids":[b,a]}
                for a,b in raw["strong_order"] if rows.get(a) and rows.get(b) and rows[a]<rows[b]]
    medians=[]
    for group in sorted(set(rows.values())):
        indices=[i for i,k in enumerate(ids) if rows.get(k)==group]
        mid=np.average([raw["longitudinal"][i] for i in indices],
                       weights=[max(.08,raw["reliability"][i]) for i in indices])
        medians.append(float(mid))
    if any(a>=b for a,b in zip(medians,medians[1:])):
        violations.append({"constraint":"ordered relative group centers","centers_mm":medians})
    actual_groups=[set(g) for g in payload["legacy_trace"]["group_members"]]
    fragments=[set(g) for g in payload["legacy_trace"]["group_with_fragments"]]
    partitions=[list(group_sets(dict(zip(x["indices"],x["slots"],strict=True))).values()) for x in payload["partitions"]]
    offered=[g for partition in partitions for g in partition]
    all_geo={str(i):payload["legacy_trace"]["rows"].get(str(i),{}) for i in owners}
    legacy_tracks=payload["legacy_trace"]["tracks"]
    for key,r in all_geo.items():
        name=r.get("track")
        t=legacy_tracks.get(name,{})
        r={**r,"old_track_stage": "no track" if not name else "too few points" if int(key) in t.get("rejected",[]) else
           "omitted by retained track paths" if int(key) not in t.get("members",[]) else
           "fragment only" if int(key) not in t.get("representatives",[]) else "representative retained"}
        all_geo[key]=r
    diagnostics={"full_reference_documented":bool(rows),"full_reference_feasible":bool(rows) and not violations,
                 "violations":violations,"old_groups":support(actual_groups,owners),
                 "old_groups_with_fragments":support(fragments,owners),"generated_relative":support(offered,owners),
                 "old_tracks":all_geo,
                 "anchor_valid":payload["legacy_trace"]["anchor_valid"],
                 "anchor_reason":payload["legacy_trace"]["anchor_reason"],
                 "absolute_rejections":dict(Counter(a["absolute_status"] for a in payload["absolute_trace"])),
                 "qualified_owner_clusters":{str(k):v for k,v in owners.items()}}
    for k,pool in payload["pools"].items():
        labels=[h["labels"] for h in pool]
        groups=[g for p in labels for g in group_sets(p).values()]
        by_level=[group_sets(p) for p in labels]
        exact={}
        for l in range(1,6):
            wanted={x for x,v in owners.items() if v==l}
            exact[str(l)]=sum(bool(wanted) and wanted<=positions.get(l,set()) and
                               {owners[x] for x in positions[l] if x in owners}=={l}
                               for positions in by_level)
        diagnostics[f"{k}_absolute"]={"group_support":support(groups,owners),"exact_level_support":exact}
    diagnostics["relative_qualified_group_feasible"]={
        str(l):len({r["track"] for i,r in all_geo.items() if owners[int(i)]==l and r.get("track")})>=2
        for l in range(1,6)}
    diagnostics["full_reference_partition_generated"]=any(
        all(assigned[k]==v+offset
            for k,v in rows.items())
        for part in payload["partitions"]
        for assigned in [dict(zip(part["indices"],part["slots"],strict=True))]
        for offset in [assigned.get(next(iter(rows)),0)-next(iter(rows.values()))]
        if rows and all(assigned.get(k,0)>0 for k in rows))
    return diagnostics


def evaluate(folder,items,source,oldfolder,arms):
    stamp=sealed(folder/"actor_freeze.json")
    check(folder/"configuration.json",stamp["configuration_sha256"])
    old_scores=sealed(oldfolder/"evaluation.json")["cases"]
    evaluated={}
    _,original,*_=config()
    for item, ref in items:
        sid=item[0]
        if ref is None:
            ref=reference_data(item[-1])
        xyz,_=case_context(item,original)
        edge=qualified_anchor(xyz,ref,original)
        measured=archive_actor(folder,sid)
        evaluated[sid]={}
        for arm in arms:
            data=measured[arm]
            cloud=item[3][arm]
            oracle=perfect_mask(cloud,ref)
            p=folder/"evaluator"/sid/f"{arm}.npz"
            mask=export_mask(p,oracle)
            previous=old_scores[sid][arm]
            check(Path(previous["exact_mask"]["path"]),previous["exact_mask"]["sha256"])
            with np.load(previous["exact_mask"]["path"],allow_pickle=False) as old:
                if not np.array_equal(old["oracle_correct_mask"],oracle.mask) or not np.array_equal(old["vertex_index"],oracle.indices):
                    raise ValueError("Oracle indexing differs from V13.5-A")
            base=cluster_score(cloud,ref)
            rules=data["rules"]
            scores={k:score(cloud,row,ref,base,edge,oracle) for k,row in rules.items()}
            if json_value(scores["G0"]["domains"])!=previous["scores"][METHOD]["domains"]:
                raise ValueError("G0 point accounting differs from the verified V13.5-A archive")
            transition={b:{k:preservation(cloud,rules[b],row,ref,base,before_score=scores[b],after_score=scores[k])
                            for k,row in rules.items() if k!=b} for b in ("G0","T1","H0")}
            counts={str(i):v for i,v in level_counts(cloud,ref).items()}
            owners=qualified_owners(cloud,data["descriptors"],ref)
            pool={}
            for name,rows in data["pools"].items():
                candidates=[(scores_from_counts(h["labels"],counts)[0],h) for h in rows]
                post= [scores_from_counts(h,counts)[0] for h in data["propagated_candidates"][name]]
                best=max(candidates,key=lambda item:item[0],default=(0,{}))
                pool[name]={"raw_best":best[0],"propagated_best":max(post,default=0),"count":len(rows),
                            "raw_map":best[1].get("labels",{})}
            rank={}
            for arm_name,labels in data["raw"].items():
                assigned=scores_from_counts(labels,counts)
                stage="old" if arm_name=="G0" else "global" if arm_name=="G1" else "expanded"
                nconf=scores_from_counts(data["filtered_without_propagation"][arm_name],counts)[0]
                emitted=scores[arm_name]["domains"]["target_semantic"]["correct"]
                rank[arm_name]={"raw_correct":assigned[0],"raw_assigned":assigned[1],
                    "raw_regret":pool[stage]["raw_best"]-assigned[0],"after_confidence":nconf,
                    "confidence_delta":nconf-assigned[0],"propagation_delta":emitted-nconf,
                    "pairs":pair_counts(labels,owners)}
            if "unfiltered_retrained_top" in data:
                rank["G4 unfiltered"]={"raw_correct":scores_from_counts(data["unfiltered_retrained_top"],counts)[0]}
            diagnosis=feasibility(data,owners)
            for arm_name, result in rules.items():
                if arm_name.startswith("G") and not arm_name.endswith(" best"):
                    labels=label_map(result)
                    groups=group_sets(labels)
                    diagnosis[f"{arm_name}_emitted"]={
                        "group_support":support(list(groups.values()),owners),
                        "correct_owner_clusters":{str(k):int(len({x for x,l in owners.items() if l==k} & groups.get(k,set())))
                                                  for k in range(1,6)}}
            other=data["absolute_trace"]
            rejected=[scores_from_counts(h["labels"],counts)[0] for h in other if h["absolute_status"]!="admitted"]
            diagnosis["best_if_absolute_gate_ignored"]=max(rejected,default=0)
            evaluated[sid][arm]={"scores":scores,"preservation":transition,"rank":rank,"pools":pool,
                                "feasibility":diagnosis,"solver":data["solver"],"oracle_mask":mask}
        print("Verified exact measured G0 and evaluated alternatives",sid,flush=True)
    receipt(folder/"evaluation.json",{"cases":evaluated,"actor_freeze_sha256":file_sha256(folder/"actor_freeze.json")})
    return evaluated


def hashes(folder):
    return {str(p):file_sha256(p) for p in (PROTOCOL,*sorted(Path(__file__).parent.glob("stage1_landmark_v136_*.py")))}


def fold_run(v134,v135,out,index,*,retrain=False):
    inventory=sealed(v134/"inventory.json")
    fold=inventory["folds"][index]
    origin=v135/f"fold-{index}"
    cached=out/"frozen"/f"fold-{index}"
    folder=out/("retrained" if retrain else "frozen")/f"fold-{index}"
    if (folder/"evaluation.sha256").is_file():
        return sealed(folder/"evaluation.json")
    arms=("R2",) if retrain else ("R2","JH")
    if retrain and not sealed(out/"retrain_gate.json")["authorized"]:
        raise PermissionError("Expanded-pool gain or regret did not authorize G4")
    fitted={}
    for arm in arms:
        prior,head,pick=choice(origin,arm)
        g3=grouped(v134,v135,cached/arm,index,arm)
        g4=grouped(v134,v135,cached/arm,index,arm,retrain=True) if retrain else None
        fitted[arm]={"priors":prior,"head":head,"choice":pick,"g3":g3,"g4":g4}
    receipt(folder/"configuration.json",{"split":fold,"source":str(origin),"inputs":fitted,
               "protocol_sha256":file_sha256(PROTOCOL),"inventory_sha256":file_sha256(v134/"inventory.json"),
               "source_actor_sha256":file_sha256(origin/"actor_freeze.json"),"implementation":hashes(folder)})
    hashes_actor={}
    for sid,actor in read_cache(v134,fold["validation"]).items():
        previous=archive_actor(origin,sid)
        current={}
        for arm,f in fitted.items():
            prev=previous[arm]
            if retrain:
                n=Numbering(actor[arm],f["priors"],*config())
                original=archive_actor(cached,sid)[arm]
                data={k:v for k,v in original.items() if k in
                      ("pools","partitions","absolute_trace","solver","structural","legacy_trace","descriptors")}
            else:
                domain=prev["domains"]["0"]
                n,data=generate(actor[arm],f["priors"],domain["pool"],domain["groups"])
            current[arm]=number(n,data,prev,f["head"],f["choice"],f["g3"]["policy"],f["g4"])
        path=folder/"actor"/f"{sid}.json"
        receipt(path,current)
        hashes_actor[sid]=file_sha256(path)
    receipt(folder/"actor_freeze.json",{"actors":hashes_actor,"configuration_sha256":file_sha256(folder/"configuration.json")})
    return evaluate(folder,development(v134.parent,v134,fold["validation"],references=True),v134,origin,arms)


def read_folds(out,mode):
    data={}
    for i in range(4):
        f=out/mode/f"fold-{i}"
        a=sealed(f/"evaluation.json")
        check(f/"actor_freeze.json",a["actor_freeze_sha256"])
        if set(data)&set(a["cases"]):
            raise ValueError("Outer validation anatomy evaluated twice")
        data.update(a["cases"])
    if len(data)!=28:
        raise ValueError("Outer evaluation differs from frozen development cohort")
    return data


def gate(out):
    cases=read_folds(out,"frozen")
    raw=[v["R2"] for v in cases.values()]
    totals={k:sum(r["pools"][k]["raw_best"] for r in raw) for k in ("old","global","expanded")}
    q=sum(r["scores"]["G0"]["domains"]["target_semantic"]["qualified"] for r in raw)
    regret=sum(r["rank"]["G2"]["raw_regret"] for r in raw)
    p=parameters()
    allowed=(totals["expanded"]-totals["old"]>=q*p["retrain_minimum_pool_gain"] and
             regret>=q*p["retrain_minimum_regret"])
    value={"authorized":allowed,"qualification":q,"raw_pool":totals,"frozen_rank_regret":regret,
           "criteria":{k:p[k] for k in ("retrain_minimum_pool_gain","retrain_minimum_regret")},
           "fold_evaluations":[file_sha256(out/"frozen"/f"fold-{i}"/"evaluation.json") for i in range(4)]}
    receipt(out/"retrain_gate.json",value)
    print("Conditional refit decision",value,flush=True)


def totals(cases,arm):
    names=list(next(iter(cases.values()))[arm]["scores"])
    base= {sid:r[arm]["scores"]["G0"] for sid,r in cases.items()}
    result={}
    for name in names:
        rows={sid:r[arm]["scores"][name] for sid,r in cases.items()}
        ranked=summary(rows)
        transitions={}
        guard={}
        for previous in ("G0","T1","H0"):
            if previous==name:
                continue
            changes=[r[arm]["preservation"][previous][name] for r in cases.values()]
            diff=Counter()
            for q in changes:
                diff.update({k:v for k,v in q.items() if isinstance(v,int)})
            transitions[previous]=dict(diff)
            reducers={sid:{"scores":r[arm]["scores"],"preservation":r[arm]["preservation"][previous]}
                      for sid,r in cases.items()}
            wrapped={i:{arm:row} for i,row in reducers.items()}
            guard[previous]=eligible(wrapped,list(cases),arm,name,ranked,summary(
                [r[arm]["scores"][previous] for r in cases.values()]))
        result[name]={"summary":ranked,"point_transitions":transitions,"guard":guard,
                      "paired_vs_G0":paired_targets(rows,base,**parameters()["bootstrap"]) if name!="G0" else None}
    return result


def mode_policy(values):
    options=Counter(tuple(sorted(value.items())) for value in values)
    return dict(sorted(options,key=lambda p:(-options[p],p))[0])


def lock_and_score(v134,v135,out):
    trigger=sealed(out/"retrain_gate.json")
    cases=read_folds(out,"frozen")
    if trigger["authorized"]:
        reranked=read_folds(out,"retrained")
        for sid,r in cases.items():
            for key in ("scores","rank"):
                r["R2"][key].update({k:v for k,v in reranked[sid]["R2"][key].items() if k.startswith("G4")})
            for comparator,changes in r["R2"]["preservation"].items():
                changes.update({k:v for k,v in reranked[sid]["R2"]["preservation"][comparator].items()
                                if k.startswith("G4")})
    summary_dev={arm:totals(cases,arm) for arm in ("R2","JH")}
    rated=summary_dev["R2"]
    control=rated["G0"]["summary"]["domains"]["target_semantic"]
    passing=[]
    for name,row in rated.items():
        candidate=row["summary"]["domains"]["target_semantic"]
        if (name in ("G1","G2","G3","G4") and row["guard"]["G0"] and
                candidate["overall_accuracy"]>control["overall_accuracy"] and
                candidate["overall_accuracy_anatomy_macro"]>control["overall_accuracy_anatomy_macro"]):
            passing.append((selection_score(row["summary"]),name))
    selected=max(passing)[1] if passing else "G0"
    receipt(out/"development.json",{"cases":cases,"summary":summary_dev,"selection":selected,
                                  "retrain_gate_sha256":file_sha256(out/"retrain_gate.json")})
    initial=v135/"locked"
    prior,head,pick=choice(initial,"R2")
    mode_g3=mode_policy([sealed(out/"frozen"/f"fold-{i}"/"R2/G3_fit.json")["policy"] for i in range(4)])
    g4=None
    if trigger["authorized"]:
        records={}
        g4_training=[]
        for i in range(4):
            cfg=sealed(out/"frozen"/f"fold-{i}"/"configuration.json")
            ids=cfg["split"]["validation"]
            g4_training.append(sealed(out/"frozen"/f"fold-{i}"/"R2/G4_fit.json"))
            refs=read_cache(v134,ids,with_reference=True)
            for sid in ids:
                data=archive_actor(out/"frozen"/f"fold-{i}",sid)["R2"]
                examples=with_utilities(data["pools"]["expanded"],refs[sid][1],"R2")
                records[sid]={"real":[differences(examples,cap=120)]}
        choices=Counter(x["selected_penalty"] for x in g4_training)
        penalty=min(choices,key=lambda p:(-choices[p],p))
        learned=fit(records,penalty,0.)
        learned["margin_unit"]=head["margin_unit"]
        g4={"head":learned,"selected_penalty":penalty,"policy":mode_policy([x["policy"] for x in g4_training]),
            "fitting_parent_ids":sorted(records)}
    locked={"arm":"R2","method":selected,"g3":mode_g3,"g4":g4,"prior":prior,"head":head,"pick":pick,
            "development_sha256":file_sha256(out/"development.json"),"configuration":parameters(),
            "implementation":hashes(out),"source_historical_sha256":file_sha256(v135/"historical.json")}
    receipt(out/"locked/configuration.json",locked)
    cohorts={}
    for role in ("calibration","retrospective"):
        old=v135/"locked"/role
        folder=out/"locked"/role
        receipt(folder/"configuration.json",locked)
        actor_hashes={}
        originals=list(historical(v134.parent,v134,role))
        for item in originals:
            sid=item[0]
            previous=archive_actor(old,sid)["R2"]
            _,raw=geometry(item,config()[1])
            domain=previous["domains"]["0"]
            n,data=generate(raw["R2"],prior,domain["pool"],domain["groups"])
            path=folder/"actor"/f"{sid}.json"
            receipt(path,{"R2":number(n,data,previous,head,pick,mode_g3,g4)})
            actor_hashes[sid]=file_sha256(path)
        receipt(folder/"actor_freeze.json",{"actors":actor_hashes,"configuration_sha256":file_sha256(folder/"configuration.json")})
        result=evaluate(folder,((item,None) for item in originals),v134,old,("R2",))
        cohorts[role]={"cases":result,"summary":totals(result,"R2")}
    receipt(out/"historical.json",{"cohorts":cohorts,"configuration_sha256":file_sha256(out/"locked/configuration.json")})
    print("Locked historical comparison finished",selected,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("pilot","frozen","gate","retrain","historical"))
    for f in ("v134","v135","out"):
        cli.add_argument(f,type=Path)
    cli.add_argument("--index",type=int,choices=range(4),default=0)
    a=cli.parse_args()
    if a.stage=="pilot":
        pilot(a.v134,a.v135,a.out)
    elif a.stage in ("frozen","retrain"):
        fold_run(a.v134,a.v135,a.out,a.index,retrain=a.stage=="retrain")
    elif a.stage=="gate":
        gate(a.out)
    else:
        lock_and_score(a.v134,a.v135,a.out)
