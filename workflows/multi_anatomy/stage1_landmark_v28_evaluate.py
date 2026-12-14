"""Score V28 decisions, counterfactuals and representation diagnostics."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_evaluate import maps, point_counts
from .stage1_landmark_v131_run import qualified_anchor
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v17_actor import context
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v18_evaluate import counts_for, fixed_correct, measure, reference_counts
from .stage1_landmark_v19_evaluate import boot, write_csv
from .stage1_landmark_v24_metrics import auc
from .stage1_landmark_v25 import scene_coordinates, track_config
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v27 import PROTOCOL as V27
from .stage1_landmark_v27_evaluate import distribution, native_success, reference
from .stage1_landmark_v28_capacity import MODEL, PROTOCOL
from .stage1_landmark_v28_decisions import CONDITIONS, MODELS
from .stage1_landmark_v28_evidence import Evidence, level_map

PRINCIPAL = ("A1","S2","D0","D1","best_A1_S2","best_A1_S2_P2","best_S2_P2","best_P2_eligible","best_unrestricted")
FEATURES = ("relative","track","without_strongest","lane_robust","cycle","landmark")


def select_best(ids, utility, d0):
    return max(ids,key=lambda i:(utility[i],i==d0,-i))


def score_pairs(trace, card, utility, den, margin_unit, cfg):
    e = Evidence(card["nodes"],card["edges"],card["probabilities"]["learned"],
                 trace["landmark"],trace["spacing"],cfg)
    items = {c["identity"]:c for c in trace["inventory"] if c.get("score") is not None}
    labels = {i:level_map(c) for i,c in items.items()}
    for a,b in combinations(items,2):
        hi,lo = sorted((a,b),key=lambda i:(-utility[i],i))
        if (utility[hi]-utility[lo])/den<cfg["pair_min_native_gap"]:
            continue
        h,l = labels[hi],labels[lo]
        shared = h.keys()&l.keys()
        mass = lambda ids:sum(e.support[i] for i in ids)
        common = mass(shared)/max(1,mass(h.keys()|l.keys()))
        if common<cfg["support_jaccard"]:
            continue
        s2 = items[hi]["score"]-items[lo]["score"]
        measured = e.compare(h,l)
        lane = list(measured["lane_stress"].values())
        measured["lane_robust"] = min(lane) if lane and all(v is not None for v in lane) else None
        delta = {h[i]-l[i] for i in shared}
        tags=["matched"]
        if len(delta)>1:
            tags.append("changed relative pattern")
        elif delta and delta!={0}:
            tags.append("uniform shift")
        if h.keys()!=l.keys():
            tags.append("different support")
        if native_success(utility[hi],den) and not native_success(utility[lo],den):
            tags.append("threshold AUROC")
        if native_success(utility[hi],den) and 5*utility[lo]<den:
            tags.append("severe")
        yield {"high":hi,"low":lo,"correct_gap":utility[hi]-utility[lo],
               "tags":tags,"s2":s2,"low_margin":abs(s2)<=cfg["low_margin_fraction"]*margin_unit,
               "features":{k:measured[k] for k in FEATURES}}


def local_overlap(pred, owner, q):
    """All qualified pairs within the largest cross-level mixed measured cluster."""
    counts = reference_counts(pred["membership"],owner,q)
    mixed = [(int(c.sum()-c.max()),i) for i,c in counts.items() if c.sum()>c.max()]
    if not mixed:
        return None
    minority,node = max(mixed)
    ix=np.flatnonzero(q&(pred["membership"]==node))
    a,b=np.triu_indices(len(ix),1)
    same=owner[ix[a]]==owner[ix[b]]
    distance=lambda x:cdist(x[ix],x[ix])[a,b]
    return {"cluster":node,"points":len(ix),"minority_points":minority,
            "within_level_pairs":int(same.sum()),"cross_level_pairs":int((~same).sum()),
            **{k:auc(d[same],d[~same]) for k in ("embedding","xyz_mm") if len(d:=distance(pred[k]))}}


def decomposition(out,fold,sid,pred,owner,q,expected):
    path=out.parent/"sonogym-v26"/"held"/"evaluator"/fold/f"{sid}.json"
    original=sealed(path)["scores"][MODEL]["S1"]
    if original["oracle"]!=expected:
        raise ValueError("J-Long cluster ceiling changed")
    count = int(q.sum())
    miss = original["unclustered"]
    mixed = original["mixed"]
    if miss+mixed!=count-expected or sum(original["routed_rejections"].values())!=miss:
        raise ValueError("J-Long missed support and mixing do not exhaust the gap")
    if 20*expected>19*count:
        return None
    return {"above95_target":19*count//20+1,"points_to_gt95":19*count//20+1-expected,
            "unclustered":miss,"mixed":mixed,"rejections":original["routed_rejections"],
            "lumbar_to_sacrum":original["lumbar_to_sacrum"],
            "sacrum_probability_at_least_0_90":original["confident_lumbar_to_sacrum"],
            "local_mixed_instance":local_overlap(pred,owner,q),
            "archived_nearby_embedding_AUROC":original["embedding"]["pairs"]["nearby_hard"]["AUC"]}


def evaluate(root,out,plan,phase,model,fold,sid,cfg):
    v17,_=upstream(root)
    tp=out/"traces"/phase/model/fold/f"{sid}.json"
    t=sealed(tp)
    check(Path(t["source"]),t["source_sha256"])
    source=sealed(Path(t["source"]))
    graph=Path(t["graph_source"])
    check(graph/"actor.json",t["graph_sha256"])
    card=sealed(graph/"actor.json")
    check(graph/"prediction.npz",card["sha256"])
    pred=npz(graph/"prediction.npz")
    owner,part,q,a,index=reference(root,v17,plan,fold,sid,phase,pred)
    den=int(q.sum())
    counts=reference_counts(pred["membership"],owner,q)
    cluster=sum(int(v.max()) for v in counts.values())
    base_path=out/"baseline" if model==MODEL else out.parent/"sonogym-v27"/"baseline"
    b=sealed(base_path/model/fold/f"{sid}.json") if phase=="held" else None
    utility={}
    levels={}
    for item in t["inventory"]:
        i=item["identity"]
        z=level_map(item)
        labels=point_labels(pred["membership"],z)
        if point_signature(pred["vertex_index"],labels)!=item["point_sha256"]:
            raise ValueError("Candidate point signatures changed")
        utility[i]=counts_for(counts,z)
        levels[i]=labels
    old=len(card["inventory"])
    candidate=max(utility.values())
    first=max(v for i,v in utility.items() if i<old)
    start=t["D0"]
    methods={k:t[k] for k in ("A1","S2","D0","D1")}
    options={"best_A1_S2":(0,t["S2"]),"best_A1_S2_P2":(0,t["S2"],start),
             "best_S2_P2":(t["S2"],start),"best_P2_eligible":t["original_P2_eligible"],
             "best_unrestricted":utility}
    methods.update({k:select_best(ids,utility,start) for k,ids in options.items()})
    for key,v in t["relaxations"].items():
        methods["remove_"+key]=v["selected"]
        methods["ceiling_"+key]=select_best(v["eligible"],utility,start)
    lumbar=a["part"]<3
    matched=index>=0
    raw,_,_=measured(Path(card["reconstruction_dir"]))
    cfg13=track_config(root)[2]
    sensor,_=scene_coordinates(pred,raw,cfg13)
    q_sacrum=qualified_anchor(sensor,{"sacrum":part==3},cfg13)
    ref_edge=q_sacrum["s"] if q_sacrum["valid"] else None
    anchors={}
    for method in ("A1","S2","D0","D1"):
        n=t[method+"_numbering"]
        maps_level,_,side,_=maps(pred,n)
        np.testing.assert_array_equal(maps_level,levels[t[method]])
        np.testing.assert_array_equal(side,pred["side"])
        anchor=n["anchor"]
        anchors[method]=anchor["s"] if anchor["valid"] else None
    fixed_base=fixed_correct(pred,a,index,levels[start])
    prior=None
    if phase=="held":
        frozen_dir=out.parent/"sonogym-v25-1"/"evaluator"
        frozen_card=sealed(frozen_dir/f"{sid}.json")
        check(frozen_dir/f"{sid}.npz",frozen_card["sha256"])
        prior=npz(frozen_dir/f"{sid}.npz")
    outcomes={}
    for key,i in methods.items():
        fixed=fixed_correct(pred,a,index,levels[i])
        stats=measure(fixed,fixed_base,fixed_base,matched,matched,lumbar)
        if prior is not None:
            cross=measure(fixed,prior["D0_fixed"],a["E0_fixed_correct"],matched,a["E0_fixed_index"]>=0,lumbar)
            stats.update(vs_R2=cross["vs_same"],vs_E0=cross["vs_R0"])
        edge=anchors.get(key)
        outcomes[key] = {**stats,"candidate":i,"native":utility[i],"assigned":int((q&(levels[i]>0)).sum()),
                         "selected_anchor":edge,"anchor_error_mm":abs(edge-ref_edge) if edge is not None and ref_edge is not None else None,
                         "signed_offsets":point_counts(owner,levels[i],q)["signed_errors"]}
    relaxed={}
    normal=set(t["original_P2_eligible"])
    for key,r in t["relaxations"].items():
        newly = sorted(set(r["eligible"])-normal)
        relaxed[key] = {"newly_eligible":len(newly),
                        "improving":sum(utility[i]>utility[start] for i in newly),
                        "worsening":sum(utility[i]<utility[start] for i in newly),
                        "gt90":sum(native_success(utility[i],den) for i in newly),
                        "newly_eligible_ids":newly}
    origin = context(root,fold if fold!="final" else t["cohort"])[0]
    pairs=list(score_pairs(t,card,utility,den,origin["margin_unit"],cfg))
    gap = None
    if phase=="held" and model==MODEL:
        gap=decomposition(out,fold,sid,pred,owner,q,cluster)
    if phase=="held":
        prior_stage=out if model==MODEL else out.parent/"sonogym-v27"
        v27=sealed(prior_stage/"held"/"evaluator"/model/fold/f"{sid}.json")
        if (candidate,first,outcomes["D0"]["native"],cluster,den)!=tuple(
                v27[k] if k!="D0" else v27["arms"]["G1"]["native"]
                for k in ("expanded","original","D0","cluster","native_den")):
            raise ValueError("Sealed V27 matching utility failed")
    receipt(out/"evaluation"/phase/model/fold/f"{sid}.json",{
        "native_den":den,"full_den":len(lumbar),"lumbar_den":int(lumbar.sum()),
        "sid":sid,"model":model,"fold":fold,"cohort":t["cohort"],"candidates":len(utility),
        "cluster":cluster,"structural":b["structural_ceiling"] if b else None,
        "original_candidate":first,"expanded_candidate":candidate,"original_native":b["G0_native"] if b else None,
        "original_full":b["G0_full"] if b else None,"original_lumbar":b["G0_lumbar"] if b else None,
        "methods":outcomes,"relaxations":relaxed,"representation_errors":gap,
        "pairs":pairs,"utility":utility,"source":file_sha256(tp)})
    print(phase,model,sid,"score",first,candidate,outcomes["D0"]["native"],outcomes["D1"]["native"],flush=True)


def boots(cfg):
    return {"bootstrap_draws":cfg["pair_bootstrap_draws"],"bootstrap_seed":cfg["pair_bootstrap_seed"],
            "minority_tail_fraction":cfg["lower_quartile_fraction"]}


def discriminator(rows,cfg):
    def preference(score):
        return .5 if abs(score)<1e-10 else float(score>0)
    result=[]
    tags=("matched","changed relative pattern","uniform shift","different support","threshold AUROC","severe")
    for tag in tags:
        for term in FEATURES:
            per=defaultdict(list)
            count=wrong=corrected=0
            for r in rows:
                data=[]
                for pair in r["pairs"]:
                    v = pair["features"][term]
                    if tag not in pair["tags"] or v is None:
                        continue
                    s = preference(pair["s2"])
                    f = preference(v)
                    alt = f if pair["low_margin"] and f!=.5 else s
                    data.append((s,f,alt))
                    count+=1
                    wrong+=s==0
                    corrected+=s==0 and alt==1
                if data:
                    per[r["sid"]].append(np.mean(data,axis=0))
            values=[np.mean(v,axis=0) for v in per.values()]
            stats=np.mean(values,axis=0).tolist() if values else [None]*3
            result.append({"stratum":tag,"feature":term,"anatomies":len(values),"pairs":count,
                           "S2":stats[0],"feature_alone":stats[1],"fixed_switch_S2":stats[2],
                           "S2_wrong":wrong,"wrong_S2_corrected_by_switch":corrected,
                           "increment_95CI":boot([(r[2]-r[0],1) for r in values],boots(cfg)) if values else None})
    return result


def stats(rows,model,cohort,method,cfg,comparators):
    original=[r["methods"]["D0"] for r in rows]
    a=[r["methods"][method] for r in rows]
    d=[r["native_den"] for r in rows]
    native=distribution([(x["native"],n) for x,n in zip(a,d,strict=True)],boots(cfg))
    historic = {"structural":"structural","cluster":"cluster","candidate_before":"original_candidate",
                "candidate_after":"expanded_candidate"}
    capacity={k:distribution([(r[f],r["native_den"]) for r in rows],boots(cfg)) for k,f in historic.items()}
    result={"model":model,"cohort":cohort,"method":method,"cases":len(rows),"native":native,
            "capacity":capacity,"cluster_above95":sum(20*r["cluster"]>19*r["native_den"] for r in rows),
            "full":sum(x["full"] for x in a),"lumbar":sum(x["lumbar"] for x in a),
            "full_den":sum(r["full_den"] for r in rows),"lumbar_den":sum(r["lumbar_den"] for r in rows),
            "fixed_full_correct_fraction":sum(x["full"] for x in a)/sum(r["full_den"] for r in rows),
            "fixed_lumbar_correct_fraction":sum(x["lumbar"] for x in a)/sum(r["lumbar_den"] for r in rows),
            "selected_changed":sum(x["candidate"]!=y["candidate"] for x,y in zip(a,original,strict=True)),
            "new_native_catastrophes":[r["sid"] for r,x,y,n in zip(rows,a,original,d,strict=True) if 5*x["native"]<n<=5*y["native"]],
            "dropped_above90_cases":[r["sid"] for r,x,y,n in zip(rows,a,original,d,strict=True)
                                     if native_success(y["native"],n) and not native_success(x["native"],n)],
            "native_macro_gain_95CI":boot([((x["native"]-y["native"])/n,1.) for x,y,n in zip(a,original,d,strict=True)],boots(cfg)),
            "native_pooled_gain_95CI":boot([(x["native"]-y["native"],n) for x,y,n in zip(a,original,d,strict=True)],boots(cfg)),
            "fixed_lumbar_gain_95CI":boot([(x["lumbar"]-y["lumbar"],r["lumbar_den"])
                                         for r,x,y in zip(rows,a,original,strict=True)],boots(cfg))}
    for label,ref in (("same",original),*((k,[comparators[r["sid"]][k] for r in rows]) for k in ("R2","E0"))):
        key="vs_"+label
        c={}
        for scope in ("full","lumbar"):
            totals={k:sum(x[key][scope][k] for x in a) for k in ("gained","damaged","preserved")}
            c[scope]={**totals,"fraction":totals["preserved"]/max(1,totals["preserved"]+totals["damaged"])}
        c["new_fixed_catastrophes"]=[r["sid"] for r,x,y in zip(rows,a,ref,strict=True) if 5*x["lumbar"]<r["lumbar_den"]<=5*y["lumbar"]]
        result[key]=c
    changes=[x["anchor_error_mm"]-y["anchor_error_mm"] for x,y in zip(a,original,strict=True)
             if x["anchor_error_mm"] is not None and y["anchor_error_mm"] is not None]
    result["selected_anchor_max_increase_mm"]=max(changes,default=None)
    result["lost_selected_anchor"]=sum(x["selected_anchor"] is None and y["selected_anchor"] is not None
                                        for x,y in zip(a,original,strict=True)) if method in ("A1","S2","D0","D1") else None
    return result


def promotion(table,cfg):
    results={}
    for model in MODELS:
        t={(r["cohort"],r["method"]):r for r in table if r["model"]==model}
        g=t["all44","D0"]
        d=t["all44","D1"]
        reasons=[]
        for k in ("pooled","macro","minimum","lowest_quartile","above90"):
            if d["native"][k]<=g["native"][k]:
                reasons.append("no gain in all44 "+k)
        if d["native_macro_gain_95CI"][0]<=cfg["minimum_bootstrap_lower_bound"]:
            reasons.append("native macro paired bound")
        for cohort in ("D28","calibration","retrospective"):
            old,new=t[cohort,"D0"],t[cohort,"D1"]
            if new["vs_same"]["new_fixed_catastrophes"] or new["new_native_catastrophes"] or new["dropped_above90_cases"]:
                reasons.append(cohort+" new failure")
            if min(new["vs_same"][k]["fraction"] for k in ("full","lumbar"))<cfg["minimum_preservation"]:
                reasons.append(cohort+" preservation")
            if (new["selected_anchor_max_increase_mm"] or 0)>cfg["max_anchor_error_increase_mm"] or new["lost_selected_anchor"]:
                reasons.append(cohort+" selected anchor")
            if cohort!="D28" and min(new["native"]["correct"]-old["native"]["correct"],
                                    new["full"]-old["full"],new["lumbar"]-old["lumbar"]) < -cfg["max_historical_regression"]:
                reasons.append(cohort+" historical regression")
        against={}
        for base in ("R2","E0"):
            against[base]=[r["cohort"] for r in table if r["model"]==model and r["cohort"]!="all44" and r["method"]=="D1" and
                           (r["vs_"+base]["new_fixed_catastrophes"] or
                            min(r["vs_"+base][k]["fraction"] for k in ("full","lumbar"))<cfg["minimum_preservation"])]
        results[model]={"D1_pass":not reasons,"failures":reasons,"R2_E0_failing_cohorts":against,
                        "D2_D3":"ineligible","raw_anchor_geometry":"unchanged"}
    return results


def summary(root,out,plan,cfg):
    phases={}
    references={}
    for phase in ("fitting","held"):
        models=MODELS if phase=="held" else MODELS[:2]
        phases[phase]=[sealed(out/"evaluation"/phase/m/f/f"{s}.json")
                       for f,s in phase_cases(plan,"held" if phase=="held" else "reassess") for m in models]
    rows=phases["held"]
    for r in rows:
        sid=r["sid"]
        old=sealed(out.parent/"sonogym-v25-1"/"evaluator"/f"{sid}.json")
        references[sid]={"R2":old["scores"]["D0"],"E0":old["E0"]}
    for model,expected in (("Selected",(48137,31)),("E4",(48476,31))):
        a=[r for r in rows if r["model"]==model]
        got=(sum(r["methods"]["best_S2_P2"]["native"] for r in a),
             sum(native_success(r["methods"]["best_S2_P2"]["native"],r["native_den"]) for r in a))
        if got!=expected:
            raise ValueError(f"{model} original V27 bound differs: {got}")
    table=[]
    for scope in ("D28","calibration","retrospective","all44"):
        for model in MODELS:
            group=[r for r in rows if (scope=="all44" or r["cohort"]==scope) and r["model"]==model]
            for m in group[0]["methods"]:
                table.append(stats(group,model,scope,m,cfg,references))
    r=out/"results"
    r.mkdir(exist_ok=True)
    write_csv(r/"per_cohort.csv",table)
    per_case=[]
    losses=[]
    gates=[]
    counterfactual=[]
    for row in rows:
        m,s,f=row["model"],row["sid"],row["fold"]
        t=sealed(out/"traces"/"held"/m/f/f"{s}.json")
        span={k:row[k] for k in ("model","sid","fold","cohort","native_den","full_den","lumbar_den",
                                 "structural","cluster","original_candidate","expanded_candidate",
                                 "original_native","original_full","original_lumbar")}
        for label,v in row["methods"].items():
            per_case.append({**span,"method":label,**v,"native_gt90":native_success(v["native"],row["native_den"]),
                             "minimum_native_for_gt90":9*row["native_den"]//10+1})
        if row["representation_errors"] is not None:
            losses.append({**span,**row["representation_errors"]})
        for key,val in row["relaxations"].items():
            choice=row["methods"]["remove_"+key]
            d0=row["methods"]["D0"]
            n=row["native_den"]
            counterfactual.append({**span,"gate":key,**val,"actual_native":choice["native"],
                       "change_native":choice["native"]-d0["native"],"change_lumbar":choice["lumbar"]-d0["lumbar"],
                       "maximum_native":row["methods"]["ceiling_"+key]["native"],
                       "drops_above90":native_success(d0["native"],n) and not native_success(choice["native"],n),
                       "new_catastrophe":5*choice["native"]<n<=5*d0["native"]})
        for c in t["inventory"]:
            k=c["identity"]
            g=c["P2_conditions"]
            gates.append({**span,"candidate":k,"score":c.get("score"),"rank":c.get("rank"),
                          "native":row["utility"][str(k)],"original":k<t["original_count"],
                          "selected_D0":k==t["D0"],"selected_D1":k==t["D1"],"top_S2":k==t["S2"],
                          "reassigned":c["reassigned"],"filled":c["filled"],"removed":c["removed"],
                          **{a:v for a,v in g.items() if a!="conditions"},**g["conditions"]})
    expected=[s for s in losses if s["model"]==MODEL]
    if len(expected)!=8:
        raise ValueError("Wrong J-Long headroom audit population")
    write_csv(r/"per_anatomy.csv",per_case)
    write_csv(r/"representation.csv",losses)
    write_csv(r/"p2_conditions.csv",gates)
    write_csv(r/"counterfactual.csv",counterfactual)
    write_csv(r/"evidence.csv",[{"phase":p,"model":m,**e} for p,rs in phases.items()
                               for m in MODELS if any(x["model"]==m for x in rs)
                               for e in discriminator([x for x in rs if x["model"]==m],cfg)])
    generation=[]
    for fold,sid in phase_cases(plan,"held"):
        c=sealed(out/"held"/"actor"/MODEL/fold/f"{sid}.json")
        for t in c["solver"]:
            generation.append({"sid":sid,"fold":fold,"cohort":c["cohort"],**t})
    write_csv(r/"jlong_solver.csv",generation)
    receipt(r/"summary.json",{"rows":table,"gates":promotion(table,cfg),
                  "representation_failures":losses,"acceptance_bound_reproduced":True})
    print("Verified both V27 best-S2/P2 checksums in exact counts. V28 aggregate complete.",
          promotion(table,cfg),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("score","summary"))
    p.add_argument("phase",choices=("fitting","held"),nargs="?",default="held")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a=p.parse_args()
    lock=sealed(a.out/"decision_lock.json")
    for path,digest in lock["code"].items():
        check(Path(path),digest)
    _,plan=upstream(a.root)
    cfg=read_json(PROTOCOL)
    if a.action=="summary":
        summary(a.root,a.out,plan,cfg)
        return
    models=MODELS if a.phase=="held" else MODELS[:2]
    cases=phase_cases(plan,"held" if a.phase=="held" else "reassess")
    for f,s in cases[a.shard::a.workers]:
        for m in models:
            evaluate(a.root,a.out,plan,a.phase,m,f,s,cfg)


if __name__=="__main__":
    main()
