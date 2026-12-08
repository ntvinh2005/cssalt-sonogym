"""Verify absolute vertebral identity on frozen, commonly observed groups."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import json_value,receipt
from .stage1_landmark_v134a_rules import anchor_error,key_of,label_groups,level_centers,propagate,start_gap
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v134b_run import scores_from_counts
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v138_graph import cohorts,items
from .stage1_landmark_v138_run import config,measured,release
from .stage1_landmark_v141 import ARM,directories
from .stage1_landmark_v142 import frozen_actor,frozen_pool,label_delta,labels_of

ARMS=("C0","C1","C2")
THRESHOLDS=(.2,.4,.6)
DIAGNOSTIC=("s1391","s1123","s1372","s1233")


def compare(n,current,other,anchors):
    def reliable(labels):
        return {i:v for i,v in labels.items() if n.by_id[i]["reliability"]>=.12 and n.by_id[i]["point_count"]>=4}
    a,b=map(reliable,(current["labels"],other["labels"]))
    members=sorted(a.keys()&b.keys())
    weight=lambda i:n.by_id[i]["reliability"]
    a_weight=sum(map(weight,a))
    b_weight=sum(map(weight,b))
    shared=sum(map(weight,members))
    lost=a_weight-shared
    shifts={}
    for i in members:
        delta=b[i]-a[i]
        shifts[delta]=shifts.get(delta,0.)+weight(i)
    shift=max(shifts,key=shifts.get,default=0)
    dominant=shifts.get(shift,0.)/max(shared,1e-9)
    same={(i,j) for i,j in combinations(members,2) if a[i]==a[j]}
    same_other={(i,j) for i,j in combinations(members,2) if b[i]==b[j]}
    grouping=len(same&same_other)/len(same|same_other) if same|same_other else 1.
    support=shared/max(a_weight,b_weight,1e-9)
    groups={v:ids for v,ids in label_groups({i:a[i] for i in members if b[i]-a[i]==shift})
            if sum(map(weight,ids))>=.30}
    info={"shift":shift,"relative_agreement":grouping,"dominant_fraction":dominant,"shared_support":support,
          "groups":len(groups),"omitted_weight":lost,"omitted_fraction":lost/max(a_weight,1e-9),
          "omitted_ids":sorted(a.keys()-b.keys()),"additional_ids":sorted(b.keys()-a.keys()),"anchors":[]}
    if not shift or grouping<.75 or dominant<.80 or support<.60 or len(groups)<2:
        return info
    centers=level_centers(groups.items(),n.by_id)
    first=next(iter(centers))
    prior,priors=n.prior,n.priors
    upper=n.cfg["absolute_anchor_limit"]
    candidate_centers=level_centers(label_groups(other["labels"]),n.by_id)
    new_first=next(iter(candidate_centers))
    for i,anchor in enumerate(anchors):
        if not anchor["valid"]:
            continue
        first_residual=[anchor_error(centers[first],first+k,anchor,prior,priors) for k in (0,shift)]
        if min(map(abs,first_residual))>upper:
            continue
        residual=[]
        weights=[]
        for level,s in centers.items():
            # The anchor uncertainty remains in every term and is never divided by group count.
            u=(anchor.get("uncertainty_mm") or 6.)/1.645
            components=[]
            for k in (0,shift):
                gap,scale=start_gap(level+k,prior,priors)
                # Direct archived per-level summaries include measured inter-anatomy spacing variation.
                if priors.get("start",{}).get(str(level+k),{}).get("consensus",{}).get("anatomies",0)<6:
                    scale=np.hypot(scale,.12*(5-level-k)*prior["spacing"])
                components.append((s-anchor["s"]-gap)/np.hypot(scale,u))
            residual.append(components)
            weights.append(min(2.,sum(map(weight,groups[level]))))
        costs=np.abs(residual)
        robust=np.where(costs<=2,.5*costs**2,2*costs-2)
        info["anchors"].append({"index":i,"edge_mm":anchor["s"],"levels":list(centers),"residuals":residual,
            "first_gain":abs(first_residual[0])-abs(first_residual[1]),
            "multi_gain":float(np.average(robust[:,0]-robust[:,1],weights=weights)),
            "candidate_admissible":abs(anchor_error(candidate_centers[new_first],new_first,anchor,prior,priors))<=upper})
    return info


def alternatives(n,pool,selected,anchors):
    key=key_of({"labels":selected})
    base=next((h for h in pool if key_of(h)==key),None)
    return [(h,compare(n,base,h,anchors)) for h in pool if base is not None and key_of(h)!=key]


def choose(evidence,method,threshold):
    if threshold is None:
        return None
    term="first_gain" if method=="C1" else "multi_gain"
    valid=[]
    for h,info in evidence:
        rows=info["anchors"]
        if (info["omitted_fraction"]<=.25 and rows
            and any(r["candidate_admissible"] and r["index"]==h["anchor_index"] for r in rows)
            and min(r[term] for r in rows)>=threshold):
            valid.append((float(np.mean([r[term] for r in rows])),h["score"],key_of(h),h))
    return max(valid,key=lambda v:v[:3])[-1] if valid else None


def calibrate(base,path,setup):
    totals={a:{x:[] for x in THRESHOLDS} for a in ARMS[1:]}
    for j in range(3):
        folder=path/f"inner-{j}"
        inner=sealed(folder/"actor.json")
        pools=sealed(folder/"pools.json")
        if set(inner["fit"])&set(inner["validation"]) or set(inner["fit"]+inner["validation"])!=set(setup["fit"]):
            raise ValueError("Inner archive differs from fitting scope")
        for sid in inner["validation"]:
            n=Numbering(measured(base,sid,ARM),pools["prior"],*config())
            candidates=[{**h,"anchor_index":0} for h in raw_order(pools["pools"][sid],inner["head"])]
            evidence=alternatives(n,candidates,candidates[0]["labels"] if candidates else {},[n.anchor])
            previous={int(i):v for i,v in inner["predictions"][sid][0].items() if v}
            prior=sealed(base/"graph"/sid/"evaluation.json")
            counts=prior["fitting"]["counts"][ARM]
            before=scores_from_counts(previous,counts)[0]
            qualified=prior["oracle"]["qualified"]
            for a,settings in totals.items():
                for t,rows in settings.items():
                    h=choose(evidence,a,t)
                    after=propagate(h,n.by_id,n.prior,n.cfg,n.extent,True) if h is not None else previous
                    gain,loss=label_delta(previous,after,counts)
                    rows.append((before,gain,loss,bool(before+gain-loss<.2*qualified<=before)))
            n.clear()
    selected={}
    for a,settings in totals.items():
        valid=[]
        for t,rows in settings.items():
            before,gain,loss,_=np.sum(rows,axis=0)
            if loss<=.01*before and not any(r[-1] for r in rows) and gain>=loss:
                valid.append((gain-loss,-loss,t))
        selected[a]=max(valid)[2] if valid else None
    return selected,totals


def stage(root,out,role,index):
    from .stage1_landmark_v13_data import reference_data
    from .stage1_landmark_v13_evaluate import maps
    from .stage1_landmark_v131_run import cluster_score
    from .stage1_landmark_v134a_evaluate import perfect_mask,score
    from .stage1_landmark_v92_evaluate import npz

    base,path,_=directories(root,role,index)
    folder=out/(f"fold-{index}" if role=="D28" else role)
    config_old=sealed(path/"S2/configuration.json")
    prior=config_old["prior"]
    v142=root/"stage1-model-b-v14-2-20261208"/folder.name
    frozen=sealed(v142/"actor_freeze.json")
    scores=sealed(v142/"evaluation.json")["cases"]
    v141=root/"stage1-model-b-v14-1-20261208"/folder.name
    original=sealed(v141/"actor_freeze.json")
    thresholds,trials=calibrate(base,path,config_old) if role=="D28" else (
        sealed(out/"development.json")["historical_thresholds"],{})
    hashes={}
    for sid in config_old["validation"]:
        cached=frozen_actor(v142,frozen,sid)
        a1=frozen_actor(v141,original,sid)
        n=Numbering(measured(base,sid,ARM),prior,*config())
        pool=[{**h,"labels":dict(key_of(h)),"completed":{int(i):l for i,l in h["completed"].items()}} for h in cached["pool"]]
        anchors=[n.anchor,*a1["alternatives"]]
        prev=cached["arms"]["B0"]
        selected=pool[prev["selected"]]["labels"] if prev["selected"] is not None else {}
        evidence=alternatives(n,pool,selected,anchors)
        maps0={"C0":prev["numbering"]}
        accepted={}
        for method,t in thresholds.items():
            winner=choose(evidence,method,t)
            accepted[method]=key_of(winner) if winner is not None else None
            maps0[method]=prev["numbering"] if winner is None else n.apply(
                [winner],[],0.,config_old["policy"][1],anchor=anchors[winner["anchor_index"]],anchors=[*n.anchors,*anchors[1:]])
            if winner is not None and labels_of(maps0[method])!=winner["completed"]:
                raise ValueError("Emitted replacement differs from the cached candidate")
        row={"numbering":maps0,"arms":{a:{"numbering":m} for a,m in maps0.items()},
             "comparison":[{**r,"labels":h["labels"]} for h,r in evidence],"accepted":accepted,
             "source_sha256":frozen["actors"][sid],"prediction_sha256":cached["prediction_sha256"]}
        fp=folder/"actor"/f"{sid}.json"
        receipt(fp,row)
        hashes[sid]=file_sha256(fp)
        n.clear()
    receipt(folder/"actor_freeze.json",{"actors":hashes,"thresholds":thresholds,"trials":trials,
                                         "source_sha256":file_sha256(v142/"actor_freeze.json")})
    archive,_,_=cohorts(root)
    rows={}
    for sid,_,scene,_,args in items(root,archive,role,config_old["validation"]):
        actor=frozen_actor(folder,{"actors":hashes},sid)
        p=base/"graph"/sid/"prediction.npz"
        check(p,actor["prediction_sha256"])
        points=npz(p)
        ref=reference_data(args)
        mask=perfect_mask(points,ref)
        np.testing.assert_array_equal(scene["xyz"],points["xyz_mm"])
        with np.load(path/"S2/evaluator"/f"{sid}.npz",allow_pickle=False) as old:
            np.testing.assert_array_equal(mask.indices,old["vertex_index"])
            np.testing.assert_array_equal(mask.target,old["target"])
            np.testing.assert_array_equal(points["membership"],old["membership"])
            r2=old["R2"]
        c0=maps(points,actor["numbering"]["C0"])[0]
        initial={k:mask.target&(value==ref["owner"]) for k,value in (("A1",c0),("R2",r2))}
        reference=sealed(p.with_name("evaluation.json"))["fitting"]["reference_edge"]
        structure=cluster_score(points,ref)
        rows[sid]={}
        for a,m in actor["numbering"].items():
            winner=score(points,m,ref,structure,reference,mask)
            old=scores[sid]["B0"]
            if a=="C0" and json_value(winner["domains"])!=old["score"]["domains"]:
                raise ValueError("A1 baseline changed")
            correct=mask.target&(maps(points,m)[0]==ref["owner"])
            rows[sid][a]={"score":winner,"pool":old["pool"],"post_pool":old["post_pool"],
                          "accepted":bool(actor["accepted"].get(a)),
                          "transitions":{k:{"preserved":int(np.sum(v&correct)),"gained":int(np.sum(correct&~v)),
                                            "damaged":int(np.sum(v&~correct))} for k,v in initial.items()}}
        print(role,sid,{a:x["score"]["domains"]["target_semantic"]["correct"] for a,x in rows[sid].items()},flush=True)
    receipt(folder/"evaluation.json",{"cases":rows,"actor_sha256":file_sha256(folder/"actor_freeze.json")})


def summarize(cases):
    from .stage1_landmark_v134a_evaluate import paired_targets,summary
    originals={s:r["C0"]["score"] for s,r in cases.items()}
    def count(r):
        return r["domains"]["target_semantic"]
    totals={}
    for a in ARMS:
        group={s:r[a]["score"] for s,r in cases.items()}
        row=summary(group)
        transition={b:{k:sum(r[a]["transitions"][b][k] for r in cases.values())
                       for k in ("preserved","gained","damaged")} for b in ("A1","R2")}
        bad=[s for s,r in group.items() if count(r)["correct"]<.2*count(r)["qualified"]<=count(originals[s])["correct"]]
        recovered=[s for s,r in group.items() if count(originals[s])["correct"]<.2*count(r)["qualified"]<=count(r)["correct"]]
        totals[a]={"metrics":row,"transitions":transition,"accepted":sum(r[a]["accepted"] for r in cases.values()),
                   "new_catastrophes":bad,"recovered":recovered,
                   "raw_oracle":sum(r[a]["pool"] for r in cases.values()),
                   "propagated_oracle":sum(r[a]["post_pool"] for r in cases.values()),
                   "paired":paired_targets(group,originals,seed=143)["target_overall"]}
    return totals


def select(root,out):
    from collections import Counter
    from .stage1_landmark_v134a_evaluate import summary
    cases={s:r for i in range(4) for s,r in sealed(out/f"fold-{i}/evaluation.json")["cases"].items()}
    totals=summarize(cases)
    official=summary({s:r["R2"]["scores"]["E0"] for s,r in sealed(release(root,"6b")/"development.json")["cases"].items()})
    a1=totals["C0"]["metrics"]
    points=lambda x:x["domains"]["target_semantic"]
    for a,row in totals.items():
        m=row["metrics"]
        for name,base in (("A1",a1),("R2",official)):
            row[name+"_passes"]=bool(a!="C0" and points(m)["correct"]>points(base)["correct"]
                and points(m)["overall_accuracy_anatomy_macro"]>points(base)["overall_accuracy_anatomy_macro"]
                and row["transitions"][name]["damaged"]<=.01*points(base)["correct"]
                and all(m["structures"][k]>=base["structures"][k] for k in ("numbered_50","numbered_75"))
                and all(m["reliability"][k]<=base["reliability"][k] for k in ("below_20","complete_abstention"))
                and not row["new_catastrophes"] and m["engineering"]["pass"])
    order=lambda a:points(totals[a]["metrics"])["correct"]
    selected=max((a for a in ARMS if totals[a]["A1_passes"]),key=order,default="C0")
    official_method=selected if totals[selected]["R2_passes"] else "R2/G0"
    thresholds={}
    for a in ARMS[1:]:
        votes=Counter(sealed(out/f"fold-{i}/actor_freeze.json")["thresholds"][a] for i in range(4))
        thresholds[a]=max(votes,key=lambda t:(votes[t],float("inf") if t is None else t))
    receipt(out/"development.json",{"cases":cases,"summary":totals,"selected":selected,
             "official":official_method,"historical_thresholds":thresholds})
    print("V14.3 decision",selected,official_method,{a:order(a) for a in ARMS},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("evaluate","select"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--role",choices=("D28","calibration","retrospective"),default="D28")
    p.add_argument("--fold",type=int)
    a=p.parse_args()
    if a.stage=="select":
        select(a.root,a.out)
    else:
        stage(a.root,a.out,a.role,a.fold)
