"""Score and select on fitting-side scenes, then report locked held comparisons."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v18 import PROTOCOL as V18
from .stage1_landmark_v18_evaluate import fixed_correct, measure, reference_counts, relative_metrics
from .stage1_landmark_v19_evaluate import boot, write_csv
from .stage1_landmark_v24_metrics import oracle, quality, semantics, fixed_oracles, pairs_for, embedding_quality
from .stage1_landmark_v25 import V24, anchor_for, track_config
from .stage1_landmark_v25_1_evaluate import candidate_scores, selected_map
from .stage1_landmark_v26 import COHORTS, CONTROLS, PROTOCOL, ROUTES, frozen, phase_cases, upstream
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v131_run import qualified_anchor


def arm_score(folder, ref, truth, refs, raw, x, visits, index, archive,
              baselines, matched, native_base, phase, root):
    card = sealed(folder/"actor.json")
    check(folder/"prediction.npz",card["sha256"])
    pred = npz(folder/"prediction.npz")
    masks = sealed(folder/"routing.json")
    check(folder/"routing.npz",masks["sha256"])
    check(folder/"actor.json",masks["actor"])
    routed = npz(folder/"routing.npz")["routing"]
    q = ref["qualified"]
    part,owner = ref["part"],ref["owner"]
    member = pred["membership"]
    levels,correct = oracle(member,owner,q)
    left = q & (member<0)
    missed = int(q.sum()-correct.sum()-left.sum())
    if missed != int((q & (member>=0) & ~correct).sum()):
        raise ValueError("Representation error partition differs")
    levels_actual=pred["level"]
    learned=q & (levels_actual==owner)
    ranked,item,labels=selected_map(pred,card)
    counts=reference_counts(member,owner,q)
    config=read_json(V18)
    owned={k:int(c.argmax()) for k,c in counts.items()
           if c.sum() >= config["minimum_qualified_cluster_vertices"] and c.max() >= c.sum()*config["minimum_cluster_owner_purity"]}
    candidates,best,_=candidate_scores(ranked,counts,q,owner,owned,card,config)
    actual=int(learned.sum())
    candidate=int(best["native"])
    ceiling=int(correct.sum())
    if not 0 <= actual <= candidate <= ceiling <= q.sum():
        raise ValueError("Numbering gaps fail the archived oracle definition")
    bins=fixed_correct(pred,archive,index,levels_actual)
    lumbar=archive["part"]<3
    before,s1,e0,e0_matched=baselines
    a=measure(bins,before,e0,matched[0],e0_matched,lumbar)
    s=measure(bins,s1,s1,matched[0],matched[0],lumbar)
    b=semantics(pred,ref)
    iq=quality(pred,member,ref,truth,refs,read_json(V24),read_json(V8))
    cfg13=track_config(root)[2]
    raw_anchor=anchor_for(pred,pred,x,visits,cfg13)
    ref_anchor=qualified_anchor(x,{"sacrum":part==3},cfg13)
    anchor=card["numbering"]["anchor"]
    def edge(ax):
        return ax["s"] if ax.get("valid") else None
    sel,raw_s,truth_s=map(edge,(anchor,raw_anchor,ref_anchor))
    shifts=relative_metrics(labels,owned,card["edges"],counts,config)
    table={**a,"native":actual,"native_den":int(q.sum()),"full_den":len(bins),"lumbar_den":int(lumbar.sum()),
           "oracle":ceiling,"candidate_oracle":candidate,"unclustered":int(left.sum()),"mixed":missed,
           "representation_gap":int(q.sum())-ceiling,"generation_gap":ceiling-candidate,"selection_gap":candidate-actual,
           "routed_rejections":dict(Counter(routed[left].tolist())),
           "lumbar_to_sacrum":int((q & (pred["semantic"]==3)).sum()),
           "confident_lumbar_to_sacrum":int((q & (pred["probability"][:,3]>=.90)).sum()),
           "sacrum_to_lumbar":int(((part==3) & (pred["semantic"]<3)).sum()),
           "sacrum_clustered":int(((part==3) & (member>=0)).sum()),
           "semantic_parts":b["parts"],"confusion":b["confusion"],"instance":iq,
           "native_assigned":int((q & (levels_actual>0)).sum()),
           "native_gain_vs_replayed_selected":int((learned & (native_base!=owner)).sum()),
           "native_damage_vs_replayed_selected":int((q & ~learned & (native_base==owner)).sum()),
           "vs_s1":s["vs_same"],"baseline_fixed":{"R2_full":int(before.sum()),"R2_lumbar":int((before&lumbar).sum()),
               "S1_full":int(s1.sum()),"S1_lumbar":int((s1&lumbar).sum()),"E0_full":int(e0.sum()),"E0_lumbar":int((e0&lumbar).sum())},
           "selection":item["identity"],"selected_rank":item.get("rank"),"best_rank":best["rank"],
           "candidates":len(candidates),"edges":len(card["edges"]),"nodes":len(card["nodes"]),
           "raw_anchor_mm":raw_s,"selected_anchor_mm":sel,"reference_anchor_mm":truth_s,
           "selected_anchor_error_mm":abs(sel-truth_s) if sel is not None and truth_s is not None else None,
           "measurement_anchor_regions":len(raw_anchor["regions"]),
           "sacrum_hypotheses":len(card["anchors"]), **shifts,
           "fixed_oracles":fixed_oracles(pred,ref,archive,index,member,levels),
           "actor":file_sha256(folder/"actor.json"),"checkpoint":card["model_b"],"seconds":card["seconds"]}
    if phase=="held":
        cfg=read_json(V24)
        table["embedding"]=embedding_quality(pred,refs,truth,pairs_for(pred["xyz_mm"],ref,refs,cfg),cfg,member)
    return table


def read_phase(out, plan, phase):
    return [sealed(out/phase/"evaluator"/fold/f"{sid}.json") for fold,sid in phase_cases(plan,phase)]


KEYS=("native","native_den","full","full_den","lumbar","lumbar_den","oracle","candidate_oracle","unclustered","mixed",
      "representation_gap","generation_gap","selection_gap","lumbar_to_sacrum","confident_lumbar_to_sacrum",
      "sacrum_to_lumbar","sacrum_clustered","native_assigned","candidates","edges","nodes","relative_edges_correct",
      "relative_edges_assigned","seconds")
PARTS=("TP","SAP","SP","Sacrum")


def report(rows, model, route, cfg, arm=None):
    detail=[r["scores"][model][route] for r in rows]
    comparator = ([r["scores"]["Selected"]["S0"] for r in rows] if arm is None else
                  [r["scores"][arm[0]][arm[1]] for r in rows])
    totals={k:sum(r[k] for r in detail) for k in KEYS}
    deltas={k:totals[k]-sum(r[k] for r in comparator) for k in ("native","full","lumbar","oracle","candidate_oracle")}
    preserved={}
    for ref in ("vs_same","vs_s1","vs_R0"):
        t={}
        for k in ("full","lumbar"):
            p={n:sum(r[ref][k][n] for r in detail) for n in ("gained","damaged","preserved")}
            t[k]={**p,"preservation":p["preserved"]/max(1,p["preserved"]+p["damaged"])}
        preserved[ref]=t
    strict={f"instance_{k}":sum(r["instance"][k] for r in detail) for k in (
           "reference","matched_50","matched_75","fragmented","merged","tiny","clusters","singletons")}
    semantic={name:{k:float(np.mean([v["semantic_parts"][i][k] for v in detail])) for k in ("precision","recall","f1","iou")}
              for i,name in enumerate(PARTS)}
    changes=[(a["selected_anchor_error_mm"],b["selected_anchor_error_mm"]) for a,b in zip(detail,comparator,strict=True)
             if a["selected_anchor_error_mm"] is not None and b["selected_anchor_error_mm"] is not None]
    lost=sum(a["selected_anchor_mm"] is None and b["selected_anchor_mm"] is not None for a,b in zip(detail,comparator,strict=True))
    raw_delta=[abs(a["raw_anchor_mm"]-b["raw_anchor_mm"]) for a,b in zip(detail,comparator,strict=True)
               if a["raw_anchor_mm"] is not None and b["raw_anchor_mm"] is not None]
    lost_raw=sum(a["raw_anchor_mm"] is None and b["raw_anchor_mm"] is not None for a,b in zip(detail,comparator,strict=True))
    def differences(tag,k):
        return [(r[k]-r["baseline_fixed"][f"{tag}_{k}"],r[f"{k}_den"]) for r in detail]
    cohort={}
    for tag in ("R2","S1","E0"):
        d=differences(tag,"lumbar")
        cohort[tag]={"full_delta":sum(x for x,_ in differences(tag,"full")),"lumbar_delta":sum(x for x,_ in d),
                     "lumbar_ci":boot(d,cfg),
                     "improved_anatomies":sum(x>0 for x,_ in d),
                     "catastrophes":[r["sid"] for r,x in zip(rows,detail,strict=True) if
                        x["baseline_fixed"][f"{tag}_lumbar"] >= .20*x["lumbar_den"] > x["lumbar"]]}
    result={"model":model,"route":route,"scenes":len(rows),"unique_anatomies":len({r["sid"] for r in rows}),
            **totals,**strict,"delta":deltas,"semantic":semantic,"comparison":cohort,**preserved,
            "raw_anchor_max_shift_mm":max(raw_delta,default=0.),"lost_raw_anchors":lost_raw,
            "selected_anchor_max_error_increase_mm":max((a-b for a,b in changes),default=0.),
            "selected_anchor_median_error_mm":float(np.median([r["selected_anchor_error_mm"] for r in detail
                                                if r["selected_anchor_error_mm"] is not None])) if changes else None,
            "lost_selected_anchors":lost,"changed_selected_anchors":sum(a["selected_anchor_mm"]!=b["selected_anchor_mm"]
                for a,b in zip(detail,comparator,strict=True)),
            "native_ci_vs_replayed_selected": boot([(a["native"]-b["native"],a["native_den"])
                                                    for a,b in zip(detail,comparator,strict=True)],cfg),
            "routing":dict(sum((Counter(r["routed_rejections"]) for r in detail),Counter())),
            "confusion":np.sum([r["confusion"] for r in detail],axis=0)}
    if "embedding" in detail[0]:
        scores = [r["embedding"]["pairs"]["nearby_hard"].get("AUC", {}) for r in detail]
        result["nearby_hard_auc"] = {}
        for name in ("embedding", "xyz", "joint"):
            values = [x[name] for x in scores if x.get(name) is not None]
            if values:
                result["nearby_hard_auc"][name] = float(np.mean(values))
    return result


def selection_key(row):
    # Anatomy-weighted comparison is supplied by the caller via the unique rows.
    return row["lumbar"],row["native"],row["full"],row["oracle"]


def inner_guard(candidate, baseline, cfg):
    return (
        candidate["semantic"]["Sacrum"]["f1"] >= baseline["semantic"]["Sacrum"]["f1"] - cfg["promotion"]["max_sacrum_macro_drop"]
        and candidate["semantic"]["Sacrum"]["precision"] >= baseline["semantic"]["Sacrum"]["precision"] - cfg["promotion"]["max_sacrum_macro_drop"]
        and candidate["semantic"]["Sacrum"]["recall"] >= baseline["semantic"]["Sacrum"]["recall"] - cfg["promotion"]["max_sacrum_macro_drop"]
        and candidate["oracle"] >= baseline["oracle"] - candidate["native_den"]*cfg["inner_max_cluster_oracle_drop_pp"]/100
        and candidate["lost_raw_anchors"] == 0
        and candidate["raw_anchor_max_shift_mm"] <= cfg["promotion"]["max_raw_edge_shift_mm"]
        and candidate["lost_selected_anchors"] == 0
        and candidate["selected_anchor_max_error_increase_mm"] <= cfg["promotion"]["max_selected_edge_error_increase_mm"]
    )


def inner_table(rows, cfg, names):
    return [report(rows,m,r,cfg) for m in names for r in ROUTES]


def anatomical_key(rows, model, route):
    # Equal weight per anatomy, dividing repeated fold appearances first.
    by_id={}
    for r in rows:
        v=r["scores"][model][route]
        by_id.setdefault(r["sid"],[]).append([v[n]/max(1,v[f"{n}_den"]) for n in ("lumbar","native","full")])
    return tuple(np.mean([np.mean(v,axis=0) for v in by_id.values()],axis=0))


def lock_reassessment(out, plan, state, cfg):
    rows=read_phase(out,plan,"reassess")
    table=inner_table(rows,cfg,CONTROLS)
    base=next(r for r in table if (r["model"],r["route"])==("Selected","S0"))
    eligible={m for m in ("E3","E4") if all(not s["models"][m]["held_overlap"] for s in state["checkpoints"].values())}
    if not eligible:
        raise ValueError("No ancestry-clean initialization across the four folds")
    for r in table:
        r["clean_initialization"]=r["model"] in eligible
        r["guard"]=inner_guard(r,base,cfg)
        r["no_training_pass"]=bool(r["clean_initialization"] and r["guard"]
            and r["delta"]["native"]>0 and r["delta"]["full"]>=0 and r["delta"]["lumbar"]>=cfg["inner_minimum_lumbar_gain"]
            and r["comparison"]["R2"]["improved_anatomies"]>=cfg["inner_minimum_improved_anatomies"]
            and r["comparison"]["R2"]["lumbar_ci"][0]>0
            and not r["comparison"]["R2"]["catastrophes"]
            and all(r["vs_same"][k]["preservation"]>=cfg["promotion"]["min_preservation"] for k in ("full","lumbar")))
    rank=lambda r: anatomical_key(rows,r["model"],r["route"])
    best=max((r for r in table if r["clean_initialization"]),
             key=lambda r:(r["no_training_pass"],r["guard"],rank(r)))
    valid_archive=[r for r in rows if r["sid"] in state["checkpoints"][r["fold"]]["models"]["JLong"]["clean_inner"]]
    archive_control=[report(valid_archive,"JLong",route,cfg) for route in ROUTES] if valid_archive else []
    receipt(out/"initialization.json",{"initialization":best["model"],"route":best["route"],
          "train":not best["no_training_pass"],"comparisons":table,"archive_clean_validation":archive_control,
          "protocol":file_sha256(out/"protocol_lock.json")})
    print("Fitting decision",best["model"],best["route"],"train",not best["no_training_pass"],
          "D28-clean initialization",sorted(eligible),flush=True)


def lock_semantic(out, plan, cfg):
    rows=read_phase(out,plan,"semantic")
    ini=sealed(out/"initialization.json")
    table=inner_table(rows,cfg,("Selected","Parent","SemanticControl","SemanticTarget"))
    parent=next(r for r in table if r["model"]=="Parent" and r["route"]==ini["route"])
    diagnostic=next(r for r in table if r["model"]=="SemanticTarget" and r["route"]==ini["route"])
    residual=diagnostic["lumbar_to_sacrum"]/diagnostic["native_den"]
    do_joint=(residual>=cfg["joint_residual_lumbar_sacrum_fraction"]
              or diagnostic["instance_matched_50"]<parent["instance_matched_50"])
    receipt(out/"semantic_decision.json",{"comparisons":table,"joint":bool(do_joint),
            "residual_lumbar_sacrum_fraction":residual,"initializer":ini["initialization"]})
    print("Joint gate",bool(do_joint), "remaining lumbar to Sacrum",diagnostic["lumbar_to_sacrum"],flush=True)


def lock_final(out, plan, cfg):
    ini=sealed(out/"initialization.json")
    if not ini["train"]:
        data={"model":ini["initialization"],"route":ini["route"],"trained":False,"scored_training_arms":[],"recipe":"existing checkpoint"}
    else:
        sem=sealed(out/"semantic_decision.json")
        trials=[("semantic","SemanticControl"),("semantic","SemanticTarget")]
        if sem["joint"]:
            trials += [("joint","JointControl"),("joint","JointTarget")]
        candidates=[]
        for stage,model in trials:
            rows=read_phase(out,plan,stage)
            for route in ROUTES:
                row=report(rows,model,route,cfg)
                parent=report(rows,"Parent",route,cfg)
                row["guard"]=inner_guard(row,parent,cfg)
                row["rank_key"]=anatomical_key(rows,model,route)
                candidates.append(row)
        best=max(candidates,key=lambda r:(r["guard"],r["rank_key"]))
        data={"model":best["model"],"route":best["route"],"trained":True,"fit_guard":best["guard"],
              "initializer":ini["initialization"],"fitting_comparisons":candidates,
              "scored_training_arms":[name for _,name in trials],
              "recipe":"12 matched passes at checkpoint 12; best fitting-side actual lumbar/native; compare every trained arm diagnostically"}
    receipt(out/"held_lock.json",{"choice":data,"protocol":file_sha256(out/"protocol_lock.json")})
    print("Held protocol locked", {k:v for k,v in data.items() if k!="fitting_comparisons"},flush=True)


def export_held(out, plan, cfg):
    rows=read_phase(out,plan,"held")
    labels=list(rows[0]["scores"])
    scopes=[(*COHORTS,"all44")][0]
    table=[]
    for scope in scopes:
        group=[r for r in rows if r["cohort"]==scope or scope=="all44"]
        for model in labels:
            for route in ROUTES:
                table.append({"cohort":scope,**report(group,model,route,cfg)})
    summary={(r["cohort"],r["model"],r["route"]):r for r in table}
    v251=sealed(out.parent/"sonogym-v25-1"/"results"/"cohort.json")["rows"]
    ref={(r["cohort"],r["arm"]):r for r in v251}
    selected=sealed(out/"held_lock.json")["choice"]
    decisions={}
    for m in labels:
        for route in ROUTES:
            key=f"{m}-{route}"
            reasons={}
            for cmp,domain in (("R2","vs_same"),("E0","vs_R0")):
                fail=[]
                for cohort in COHORTS:
                    row=summary[cohort,m,route]
                    base=ref[cohort,"D0" if cmp=="R2" else "E0"]
                    ctl=summary[cohort,"Selected","S0"]
                    s=row["comparison"][cmp]
                    if s["full_delta"]<0 or s["lumbar_delta"]<0:
                        fail.append(f"{cohort} fixed identity regression")
                    if any(row[domain][k]["preservation"]<cfg["promotion"]["min_preservation"] for k in ("full","lumbar")):
                        fail.append(f"{cohort} shared preservation")
                    if s["catastrophes"]:
                        fail.append(f"{cohort} newly catastrophic")
                    if cmp=="R2" and (row["native"]<base["native"] or cohort=="D28" and row["native"]==base["native"]):
                        fail.append(f"{cohort} native efficacy")
                    if cohort=="D28" and (s["lumbar_delta"]<cfg["promotion"]["min_d28_lumbar_gain"] or
                         s["lumbar_ci"][0]<=cfg["promotion"]["minimum_d28_lumbar_ci_lower"] or
                         s["improved_anatomies"]<cfg["promotion"]["min_d28_improved_anatomies"]):
                        fail.append("D28 paired lumbar efficacy")
                    if not inner_guard(row,ctl,{**cfg,"inner_max_cluster_oracle_drop_pp":100.}):
                        fail.append(f"{cohort} Sacrum protection")
                reasons[cmp]={"pass":not fail,"failures":fail}
            decisions[key]=reasons
    result=out/"results"
    result.mkdir(exist_ok=True)
    write_csv(result/"cohort.csv",table)
    write_csv(result/"per_anatomy.csv",[{"sid":r["sid"],"fold":r["fold"],"cohort":r["cohort"],"model":m,"route":q,**v}
           for r in rows for m,ms in r["scores"].items() for q,v in ms.items()])
    receipt(result/"decision.json",{"selected":selected,"comparisons":decisions,"separate_official_protocol":"not reopened"})
    receipt(result/"cohort.json",{"rows":table,"original_comparators":v251})
    print("Held evaluation and paired gates complete",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("reassess","semantic","lock-final","held"))
    a=p.parse_args()
    _,plan=upstream(a.root)
    cfg=read_json(PROTOCOL)
    state=frozen(a.out)
    if a.action=="reassess":
        lock_reassessment(a.out,plan,state,cfg)
    elif a.action=="semantic":
        lock_semantic(a.out,plan,cfg)
    elif a.action=="lock-final":
        lock_final(a.out,plan,cfg)
    else:
        export_held(a.out,plan,cfg)


if __name__=="__main__":
    main()
