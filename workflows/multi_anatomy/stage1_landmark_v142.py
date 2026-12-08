"""Compare frozen numbering maps before and after candidate reranking."""

from itertools import combinations
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v134a_rules import common_score, key_of, label_groups
from .stage1_landmark_v134b_rules import FEATURES, Numbering, pool_features
from .stage1_landmark_v134b_run import scores_from_counts
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v138_graph import cohorts
from .stage1_landmark_v138_run import config, measured
from .stage1_landmark_v141 import ARM, directories

DIAGNOSTIC = ("s1391","s1372","s1123","s1233")
ARMS = ("B0","B1","B2")


def source(root):
    return root/"stage1-model-b-v14-1-20261208"


def frozen_actor(folder, freeze, sid):
    p = folder/"actor"/f"{sid}.json"
    check(p,freeze["actors"][sid])
    return sealed(p)


def frozen_pool(original, old_pool, setup, n):
    baseline = original["arms"]["A1"]
    anchors = [n.anchor,*original["alternatives"]]
    if "ranked" not in baseline:
        ranked = raw_order(old_pool,setup["head"])
        ranked = [{**h,"anchor_index":0} for h in ranked]
    else:
        matched = {key_of(h):h for h in old_pool}
        pool = []
        for i,(saved,info) in enumerate(zip(baseline["raw"],baseline["ranked"],strict=True)):
            labels = {int(cid):level for cid,level in saved.items()}
            index = info["anchor_index"]
            base = matched.get(key_of({"labels":labels}),{})
            h = {"source":base.get("source","track-first"),
                 "sources":base.get("sources",["track-first"]),"labels":labels,"anchor_index":index,"id":i}
            rank_score,evidence = common_score(h,n.by_id,n.tracks,anchors[index],n.prior,n.cfg,n.priors,n.extent)
            pool.append({**h,"score":rank_score,"evidence":evidence})
        ranked = raw_order(pool_features(pool),setup["head"])
        np.testing.assert_allclose([h["score"] for h in ranked],[h["score"] for h in baseline["ranked"]],
                                   rtol=0,atol=1e-10)
    if [key_of(h) for h in ranked] != [key_of({"labels":h}) for h in baseline["raw"]]:
        raise ValueError("The archived A1 ranking cannot be reproduced exactly")
    ranked = [{**h,"completed":{int(i):v for i,v in p.items()}}
              for h,p in zip(ranked,baseline["propagated"],strict=True)]
    return ranked,anchors


def audit(root,out):
    _,inv,groups = cohorts(root)
    rows = {}
    for sid in DIAGNOSTIC:
        role = next(r for r,g in groups.items() if sid in g)
        fold = next((i for i,f in enumerate(inv["folds"]) if sid in f["validation"]),None)
        v141 = source(root)/(f"fold-{fold}" if role=="D28" else role)
        freeze = sealed(v141/"actor_freeze.json")
        base,path,_ = directories(root,role,fold)
        setup = sealed(path/"S2/configuration.json")
        original = frozen_actor(v141,freeze,sid)
        n = Numbering(measured(base,sid,ARM),setup["prior"],*config())
        ranked,anchors = frozen_pool(original,sealed(path/"pools.json")["pools"][sid],setup,n)
        ref = sealed(base/"graph"/sid/"evaluation.json")
        counts = ref["fitting"]["counts"][ARM]
        evaluated = sealed(v141/"evaluation.json")["cases"][sid]["arms"]["A1"]
        total = evaluated["score"]["domains"]["target_semantic"]["qualified"]
        if total!=ref["oracle"]["qualified"]:
            raise ValueError("Qualified target count disagrees")
        selected_key = key_of({"labels":original["arms"]["A1"]["selected_raw"]})
        def count(labels):
            return scores_from_counts(labels,counts)[0]
        details = []
        for rank,h in enumerate(ranked,1):
            details.append({"rank":rank,"score":h["score"],"anchor_index":h["anchor_index"],
                            "raw":count(h["labels"]),"propagated":count(h["completed"]),
                            "features":dict(zip(FEATURES,h["features"],strict=True)),
                            "contributions":dict(zip(FEATURES,np.asarray(h["features"])*setup["head"]["coefficients"],
                                                     strict=True)),
                            "groups":label_groups(h["labels"]),"levels":h["labels"],"completed":h["completed"]})
        current = next(h for h in details if key_of({"labels":h["levels"]})==selected_key)
        best_raw = max(details,key=lambda h:h["raw"])
        best_post = max(details,key=lambda h:h["propagated"])
        def changes(a,b):
            assigned = set(a)&set(b)
            return {"levels":{i:[a.get(i),b.get(i)] for i in sorted(a.keys()|b.keys()) if a.get(i)!=b.get(i)},
                    "changed_same_group_pairs":[[i,j] for i,j in combinations(sorted(assigned),2)
                                                if (a[i]==a[j])!=(b[i]==b[j])]}
        rows[sid] = {"role":role,"qualified":total,"frozen_actual":evaluated["score"]["domains"]["target_semantic"]["correct"],
                     "coefficient":dict(zip(FEATURES,setup["head"]["coefficients"],strict=True)),
                     "selected":current,"best_raw":best_raw,"best_propagated":best_post,
                     "raw_changes":changes(current["levels"],best_raw["levels"]),
                     "propagated_changes":changes(current["completed"],best_post["completed"]),
                     "ranked":details}
        print(sid,[(name,h["rank"],h["score"],h["raw"],h["propagated"]) for name,h in (
                        ("selected",current),("best raw",best_raw),("best propagated",best_post))],flush=True)
        n.clear()
    receipt(out/"diagnosis.json",rows)


EXTRA = ("worst_group_incompatibility","strongest_relation_contradiction","worst_spacing_residual")
FRACTIONS = (0.,.25,.75)


def contradiction_features(n,model):
    from functools import cache
    from scipy.special import softmax
    from .stage1_landmark_v134a_rules import level_centers
    from .stage1_landmark_v141_relation import pair_design,logits

    reliable = {i:r for i,r in n.by_id.items() if r["point_count"]>=4 and r["reliability"]>=.12}

    @cache
    def relation(i,j):
        a,b = reliable[i],reliable[j]
        x,_ = pair_design(a,b,n.prior["spacing"],n.priors)
        return softmax(logits(model,x)[0]),min(a["reliability"],b["reliability"])

    def features(labels):
        known = {i:v for i,v in labels.items() if i in reliable}
        groups = label_groups(known)
        local = {v:[] for v,_ in groups}
        contradiction = 0.
        for i,j in combinations(sorted(known),2):
            p,w = relation(i,j)
            gap = min(2,abs(known[i]-known[j]))
            disagreement = max(float(np.max(np.delete(p,gap))-p[gap]),0.)
            contradiction = max(contradiction,w*disagreement)
            if gap==0 and reliable[i]["track"]!=reliable[j]["track"]:
                local[known[i]].append((w,1-p[0]))
        group = max((sum(w*p for w,p in pairs)/sum(w for w,p in pairs)
                     for pairs in local.values() if pairs),default=0.)
        centers = level_centers(groups,reliable)
        spacing = max((abs((centers[b]-centers[a])/((a-b)*n.prior["spacing"])-1.)
                       for a,b in zip(centers,list(centers)[1:])),default=0.)
        return [float(group),float(contradiction),float(spacing)]
    return features


def candidate_rows(pool,extra=None):
    return [{**h,"features":[*h["features"],*extra(h["completed"])]} for h in pool] if extra else pool


def replace_map(n,ranked,baseline,selected,anchors,fraction,unit,policy):
    if fraction is None or not ranked:
        return baseline,False
    key = key_of({"labels":selected})
    best = ranked[0]
    previous = next(h for h in ranked if key_of(h)==key)
    margin = fraction*unit
    if key_of(best)==key or best["score"]-previous["score"]<=margin:
        return baseline,False
    new = n.apply(ranked,[],margin,policy,anchor=anchors[best["anchor_index"]],
                  anchors=[*n.anchors,*anchors[1:]])
    return new,True


def labels_of(result):
    return {int(r["id"]):r["level"] for r in result["clusters"] if r["level"] is not None}


def label_delta(before,after,counts):
    lost = gained = 0
    for key,levels in counts.items():
        cid = int(key)
        old,new = before.get(cid),after.get(cid)
        if old != new:
            lost += levels[old] if old else 0
            gained += levels[new] if new else 0
    return gained,lost


def split_models(base,archive,stats,fit_ids,valid_ids,pools,penalty,relation=None):
    from .stage1_landmark_v134a_rules import propagate
    from .stage1_landmark_v135a_rank import differences,fit,scale_for
    from .stage1_landmark_v138_run import training_records
    from .stage1_landmark_v141_relation import fit_relation,training_pairs

    if set(fit_ids)&set(valid_ids):
        raise ValueError("Fit held a validation anatomy")
    records = training_records(base,archive,fit_ids,ARM)
    if relation is None:
        relation = fit_relation([training_pairs(actor[ARM],truth["owners"][ARM],stats,config()[0])
                                 for actor,truth in records.values()])
    examples = {a:{} for a in ARMS[1:]}
    all_rows = {a:{} for a in ARMS[1:]}
    for sid in [*fit_ids,*valid_ids]:
        n = Numbering(measured(base,sid,ARM),stats,*config())
        frozen = [{**h,"labels":dict(key_of(h)),"anchor_index":0} for h in pools[sid]]
        completed = [{**h,"completed":propagate(h,n.by_id,n.prior,n.cfg,n.extent,True)} for h in frozen]
        all_rows["B1"][sid] = completed
        all_rows["B2"][sid] = candidate_rows(completed,contradiction_features(n,relation))
        if sid in records:
            ref = records[sid][1]
            def utility(h):
                return scores_from_counts(h["completed"],ref["counts"][ARM])[0]/ref["qualified_targets"]
            for a in ARMS[1:]:
                preferred = [{**h,"utility":utility(h)} for h in all_rows[a][sid]]
                examples[a][sid] = {"real":[differences(preferred,cap=96)]}
        n.clear()
    heads = {}
    for a in ARMS[1:]:
        head = fit(examples[a],penalty,0.,feature_names=FEATURES+(EXTRA if a=="B2" else ()))
        heads[a] = {"head":head,"unit":scale_for([all_rows[a][s] for s in fit_ids],head)}
    return heads,relation,all_rows


def calibrate(base,archive,folder,setup):
    rows = {a:{f:[] for f in FRACTIONS} for a in ARMS[1:]}
    receipts = []
    for i in range(3):
        path = folder/f"inner-{i}"
        c = sealed(path/"actor.json")
        cache = sealed(path/"pools.json")
        f,v = c["fit"],c["validation"]
        if set(f)|set(v)!=set(setup["fit"]) or set(f)&set(v):
            raise ValueError("Archived inner scope differs from the outer fitting anatomy")
        stats = cache["prior"]
        heads,_,features = split_models(base,archive,stats,f,v,cache["pools"],setup["head"]["penalty"])
        proposals = {}
        for sid in v:
            n = Numbering(measured(base,sid,ARM),stats,*config())
            old = raw_order(cache["pools"][sid],c["head"])
            previous_fraction,policy = setup["policy"]
            baseline = c["predictions"][sid][FRACTIONS.index(previous_fraction)]
            b = {int(k):v for k,v in baseline.items() if v}
            proposals[sid] = {}
            for a,entry in heads.items():
                ranked = raw_order(features[a][sid],entry["head"])
                proposals[sid][a] = []
                for fraction in FRACTIONS:
                    new,changed = replace_map(n,ranked,{},old[0]["labels"] if old else {},
                                              [n.anchor],fraction,entry["unit"],policy)
                    proposals[sid][a].append(labels_of(new) if changed else b)
            n.clear()
        for sid in v:
            ev = sealed(base/"graph"/sid/"evaluation.json")
            counts = ev["fitting"]["counts"][ARM]
            b = {int(k):v for k,v in c["predictions"][sid][FRACTIONS.index(setup["policy"][0])].items() if v}
            baseline = scores_from_counts(b,counts)[0]
            for a in ARMS[1:]:
                for fraction,pred in zip(FRACTIONS,proposals[sid][a],strict=True):
                    gain,damage = label_delta(b,pred,counts)
                    qualified = ev["oracle"]["qualified"]
                    catastrophe = baseline+gain-damage < .20*qualified <= baseline
                    rows[a][fraction].append((baseline,gain,damage,bool(catastrophe)))
        receipts.append({"fit":f,"validation":v,"heads":heads})
    def choose(settings):
        valid = []
        for f,results in settings.items():
            baseline,gained,damaged,_ = np.sum(results,axis=0)
            if damaged<=.01*baseline and not any(row[-1] for row in results):
                valid.append((gained-damaged,-damaged,f))
        best = max(valid,default=(0,0,None))
        return best[2] if best[0]>0 else None
    return {a:choose(settings) for a,settings in rows.items()},{"splits":receipts,"settings":rows}


def fit_outer(root,out,role,index):
    if not (out/"diagnosis.sha256").exists():
        raise PermissionError("Complete the frozen failure diagnosis first")
    base,path,_ = directories(root,role,index)
    archive,_,_ = cohorts(root)
    setup = sealed(path/"S2/configuration.json")
    cache = sealed(path/"pools.json")
    stats = setup["prior"]
    if cache["prior"]!=stats or set(setup["fit"])&set(setup["validation"]):
        raise ValueError("Inconsistent frozen fitting scope")
    if role=="D28":
        parent = out/f"fold-{index}"
        fractions,evidence = calibrate(base,archive,path,setup)
    else:
        frozen = sealed(out/"development.json")
        parent = out/"historical"
        fractions = frozen["historical_fractions"]
        evidence = {"development_sha256":file_sha256(out/"development.json")}
    filename = parent/"heads.json"
    if filename.with_suffix(".sha256").exists():
        saved = sealed(filename)
        if saved["fit"]!=setup["fit"] or saved["prior"]!=stats or saved["fractions"]!=fractions:
            raise ValueError("Historical priors or frozen fitting policy changed")
        return saved
    v141 = source(root)/(f"fold-{index}" if role=="D28" else role)
    relation = sealed(v141/"actor_freeze.json")["classifier"]
    heads,model,_ = split_models(base,archive,stats,setup["fit"],[],cache["pools"],
                                setup["head"]["penalty"],relation)
    result = {"heads":heads,"fractions":fractions,"evidence":evidence,"fit":setup["fit"],"prior":stats,
              "relation":model,"archived_pools_sha256":file_sha256(path/"pools.json")}
    receipt(filename,result)
    return result


def actor_predictions(root,out,role,index):
    dest = out/(f"fold-{index}" if role=="D28" else role)
    if (dest/"actor_freeze.sha256").exists():
        return dest
    base,path,_ = directories(root,role,index)
    config141 = sealed(path/"S2/configuration.json")
    cache = sealed(path/"pools.json")["pools"]
    heads = fit_outer(root,out,role,index)
    v141 = source(root)/(f"fold-{index}" if role=="D28" else role)
    freeze = sealed(v141/"actor_freeze.json")
    hashes = {}
    for sid in config141["validation"]:
        original = frozen_actor(v141,freeze,sid)
        n = Numbering(measured(base,sid,ARM),config141["prior"],*config())
        pool,anchors = frozen_pool(original,cache[sid],config141,n)
        b0 = original["arms"]["A1"]
        extra = contradiction_features(n,heads["relation"])
        result = {"B0":{"numbering":b0["numbering"],"order":list(range(len(pool))),"changed":False,
                        "selected":next((i for i,h in enumerate(pool)
                                         if key_of(h)==key_of({"labels":b0["selected_raw"]})),None)}}
        for a in ARMS[1:]:
            head = heads["heads"][a]
            prepared = [{**h,"index":i} for i,h in enumerate(candidate_rows(pool,extra if a=="B2" else None))]
            ranked = raw_order(prepared,head["head"])
            order = [h["index"] for h in ranked]
            if sorted(order)!=list(range(len(pool))):
                raise ValueError("Ranking changed the frozen candidate inventory")
            emitted,changed = replace_map(n,ranked,b0["numbering"],b0["selected_raw"],anchors,
                                          heads["fractions"][a],head["unit"],config141["policy"][1])
            result[a] = {"numbering":emitted,"order":order,"changed":changed,
                         "selected":order[0] if changed else result["B0"]["selected"],
                         "scores":[h["score"] for h in ranked]}
        f = dest/"actor"/f"{sid}.json"
        receipt(f,{"arms":result,"pool":pool,"source_sha256":freeze["actors"][sid],
                   "prediction_sha256":original["prediction_sha256"]})
        hashes[sid] = file_sha256(f)
        n.clear()
    receipt(dest/"actor_freeze.json",{"actors":hashes,"source_sha256":file_sha256(v141/"actor_freeze.json")})
    return dest


def evaluate(root,out,role,index):
    from .stage1_landmark_v13_data import reference_data
    from .stage1_landmark_v13_evaluate import maps
    from .stage1_landmark_v131_run import cluster_score
    from .stage1_landmark_v134a_evaluate import perfect_mask,score
    from .stage1_landmark_v138_graph import items
    from .stage1_landmark_v92_evaluate import npz
    from .stage1_landmark_v81_data import json_value

    base,path,_ = directories(root,role,index)
    dest = actor_predictions(root,out,role,index)
    if (dest/"evaluation.sha256").exists():
        return
    setup = sealed(path/"S2/configuration.json")
    archive,_,_ = cohorts(root)
    freeze = sealed(dest/"actor_freeze.json")
    v141 = source(root)/(f"fold-{index}" if role=="D28" else role)
    previous = sealed(v141/"evaluation.json")["cases"]
    scored = {}
    for sid,_,scene,_,args in items(root,archive,role,setup["validation"]):
        actor = frozen_actor(dest,freeze,sid)
        p = base/"graph"/sid/"prediction.npz"
        check(p,actor["prediction_sha256"])
        prediction = npz(p)
        ref = reference_data(args)
        oracle = perfect_mask(prediction,ref)
        np.testing.assert_array_equal(prediction["xyz_mm"],scene["xyz"])
        np.testing.assert_array_equal(prediction["vertex_index"],scene["vertex_index"])
        data = sealed(base/"graph"/sid/"evaluation.json")
        check(p.with_name("perfect.npz"),data["oracle"]["sha256"])
        base_eval = previous[sid]["arms"]["A1"]
        if int(oracle.mask.sum())!=base_eval["score"]["oracle_conditioned"]["oracle_correct"]:
            raise ValueError("The Perfect Oracle mask differs")
        with np.load(path/"S2/evaluator"/f"{sid}.npz",allow_pickle=False) as old:
            np.testing.assert_array_equal(old["vertex_index"],oracle.indices)
            np.testing.assert_array_equal(old["membership"],prediction["membership"])
            np.testing.assert_array_equal(old["target"],oracle.target)
            fixed = old["R2"]
        baseline = maps(prediction,actor["arms"]["B0"]["numbering"])[0]
        owner = ref["owner"]
        old_correct = {"A1":oracle.target & (baseline==owner),"R2":oracle.target & (fixed==owner)}
        counts = data["fitting"]["counts"][ARM]
        def correct(labels):
            return scores_from_counts(labels,counts)[0]
        raw = [correct(h["labels"]) for h in actor["pool"]]
        post = [correct(h["completed"]) for h in actor["pool"]]
        if (max(raw,default=0),max(post,default=0))!=(base_eval["pool"],base_eval["post_pool"]):
            raise ValueError("The cached pool Oracle changed")
        structure = cluster_score(prediction,ref)
        edge = data["fitting"]["reference_edge"]
        records = {}
        for a,result in actor["arms"].items():
            candidate = maps(prediction,result["numbering"])[0]
            good = oracle.target & (candidate==owner)
            value = score(prediction,result["numbering"],ref,structure,edge,oracle)
            if a=="B0" and json_value(value["domains"])!=base_eval["score"]["domains"]:
                raise ValueError(f"The archived A1 evaluation changed for {sid}")
            order = result["order"]
            select = result["selected"]
            top = lambda utilities:[max((utilities[i] for i in order[:k]),default=0) for k in (1,3,5)]
            records[a] = {"score":value,"pool":max(raw,default=0),"post_pool":max(post,default=0),
                          "raw_top":raw[select] if select is not None else 0,
                          "post_top":post[select] if select is not None else 0,
                          "raw_top_k":top(raw),"post_top_k":top(post),
                          "oracle_rank":next((j for j,i in enumerate(order,1) if post[i]==max(post)),None),
                          "changed":result["changed"],
                          "transitions":{m:{"gained":int(np.sum(good&~was)),"damaged":int(np.sum(was&~good)),
                                            "preserved":int(np.sum(was&good))} for m,was in old_correct.items()}}
        scored[sid] = records
        print(role,index,sid,{a:r["score"]["domains"]["target_semantic"]["correct"] for a,r in records.items()},flush=True)
    receipt(dest/"evaluation.json",{"cases":scored,"actor_sha256":file_sha256(dest/"actor_freeze.json")})


def summarize(cases):
    from .stage1_landmark_v134a_evaluate import summary
    base = {s:r["B0"]["score"]["domains"]["target_semantic"] for s,r in cases.items()}
    rows = {}
    for a in ARMS:
        r = {s:x[a] for s,x in cases.items()}
        row = {"metrics":summary({s:x["score"] for s,x in r.items()})}
        for k in ("pool","post_pool","raw_top","post_top","changed"):
            row[k] = sum(x[k] for x in r.values())
        for k in ("raw_top_k","post_top_k"):
            row[k] = np.sum([x[k] for x in r.values()],axis=0).tolist()
        row["raw_regret"] = row["pool"]-row["raw_top"]
        row["propagated_regret"] = row["post_pool"]-row["post_top"]
        row["transitions"] = {b:{k:sum(x["transitions"][b][k] for x in r.values())
                                  for k in ("gained","damaged","preserved")} for b in ("A1","R2")}
        def severe(values):
            return values["correct"]<.20*values["qualified"]
        after = {s:x["score"]["domains"]["target_semantic"] for s,x in r.items()}
        row["new_catastrophes"] = [s for s in r if severe(after[s]) and not severe(base[s])]
        row["recovered"] = [s for s in r if severe(base[s]) and not severe(after[s])]
        rows[a] = row
    return rows


def select(root,out):
    from collections import Counter
    from .stage1_landmark_v134a_evaluate import paired_targets,summary
    from .stage1_landmark_v138_run import release

    cases = {s:r for i in range(4) for s,r in sealed(out/f"fold-{i}/evaluation.json")["cases"].items()}
    if len(cases)!=28:
        raise ValueError("Expected one held result for each of the 28 anatomies")
    stats = summarize(cases)
    official = sealed(release(root,"6b")/"development.json")["cases"]
    r2 = {s:r["R2"]["scores"]["E0"] for s,r in official.items()}
    control = {"A1":stats["B0"]["metrics"],"R2":summary(r2)}
    accuracy = lambda x:x["domains"]["target_semantic"]
    raw = {s:r["B0"]["score"] for s,r in cases.items()}
    for a,row in stats.items():
        target = accuracy(row["metrics"])
        def guard(base):
            previous = control[base]
            points = accuracy(previous)
            return (target["correct"]>points["correct"] and
                    target["overall_accuracy_anatomy_macro"]>points["overall_accuracy_anatomy_macro"] and
                    row["transitions"][base]["damaged"]<=.01*points["correct"] and
                    all(row["metrics"]["structures"][k]>=previous["structures"][k]
                        for k in ("numbered_50","numbered_75")) and
                    all(row["metrics"]["reliability"][k]<=previous["reliability"][k]
                        for k in ("below_20","complete_abstention")) and row["metrics"]["engineering"]["pass"])
        row["advances"] = guard("A1") and not row["new_catastrophes"] and a!="B0"
        row["replaces_R2"] = row["advances"] and guard("R2")
        row["paired"] = {b:paired_targets({s:r[a]["score"] for s,r in cases.items()},m,seed=142)["target_overall"]
                         for b,m in (("A1",raw),("R2",r2))}
    fractions = {}
    for a in ARMS[1:]:
        votes = Counter(sealed(out/f"fold-{i}/heads.json")["fractions"][a] for i in range(4))
        fractions[a] = max(votes,key=lambda f:(votes[f],float("inf") if f is None else f))
    best = lambda flag:max((a for a in ARMS[1:] if stats[a][flag]),
                            key=lambda a:accuracy(stats[a]["metrics"])["correct"],default=None)
    receipt(out/"development.json",{"cases":cases,"summary":stats,"historical_fractions":fractions,
        "experimental":best("advances") or "V14.1 A1","official":best("replaces_R2") or "R2/G0"})
    print("Development decision",[(a,accuracy(r["metrics"])["correct"],r["transitions"]["A1"],r["advances"])
                                 for a,r in stats.items()],flush=True)


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("audit","evaluate","select"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--role",choices=("D28","calibration","retrospective"),default="D28")
    p.add_argument("--fold",type=int,choices=range(4))
    args = p.parse_args()
    if args.stage=="audit":
        audit(args.root,args.out)
    elif args.stage=="select":
        select(args.root,args.out)
    else:
        evaluate(args.root,args.out,args.role,args.fold)
