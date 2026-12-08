"""Fit local edit scores only after the measured Oracle authorization."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v134a_rules import propagate
from .stage1_landmark_v134b_priors import geometry, read_cache
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v134b_run import config, label_map, selection_score
from .stage1_landmark_v136_run import archive_actor, choice, frozen_emit, inner_models, parameters
from .stage1_landmark_v136_solver import evidence
from .stage1_landmark_v137_repair import FEATURES, labels_of, proposals
from .stage1_landmark_v137_run import (
    ARMS, actor_summaries, aggregate, apply_labels, counts_for, historical, prepare_cases,
    releases, score_cases, settings,
)


def authorized(out):
    return [arm for arm,x in sealed(out/"gate.json")["decisions"].items() if x["train"]]


def examples(base, candidates, counts, qual):
    options=[counts_for(base,base,counts)]
    options.extend(counts_for(base,labels_of(p["labels"]),counts) for p in candidates)
    return {"q":qual,"candidates":candidates,"outcomes":options,
            "x":[[0.]*(len(FEATURES)+1),*([1.,*p["features"]] for p in candidates)]}


def train(examples_by_parent, strength):
    """Fit net utility, gain and damage on the same parent-balanced design."""
    rows, targets, weights = [],[],[]
    for record in examples_by_parent.values():
        support = record["q"]
        n = len(record["x"])
        for x,o in zip(record["x"],record["outcomes"],strict=True):
            rows.append(x)
            targets.append([o[k]/support for k in ("net","gain","damage")])
            weights.append(1./n)
    X,y,w = np.array(rows),np.array(targets),np.sqrt(weights)
    scale=np.maximum(np.sqrt(np.average(X**2,axis=0,weights=w*w)),.03)
    Z=X/scale*w[:,None]
    coef=np.linalg.solve(Z.T@Z+strength*np.eye(Z.shape[1]), Z.T@(y*w[:,None]))/scale[:,None]
    return {"coefficients":coef.tolist(),"feature_scale":scale.tolist(),
            "ridge":strength,"parents":sorted(examples_by_parent),"samples":len(rows)}


def prediction(head, candidates, policy=None):
    if not candidates or policy=={"retain":True}:
        return None
    out = np.array([[1.,*p["features"]] for p in candidates])@np.asarray(head["coefficients"])
    if policy is None:
        valid = [(float(v[0]),-i,i) for i,v in enumerate(out) if v[0]>0.]
    else:
        valid = [(float(max(0.,g)-max(0.,d)),-i,i) for i,(_,g,d) in enumerate(out)
                 if max(0.,g)-max(0.,d)>policy["net"] and d<=policy["damage"]
                 and candidates[i]["boundary"]>=policy["boundary"]]
    return max(valid)[-1] if valid else None


def trial(rows, selector):
    q=[]; correct=[]; base=[]; harm=[]; edits=0
    for head,r in rows:
        i=selector(head,r["candidates"])
        action=r["outcomes"][0 if i is None else i+1]
        q.append(r["q"])
        correct.append(action["correct"])
        base.append(r["outcomes"][0]["correct"])
        harm.append(action["damage"])
        edits+=i is not None
    q,c,b=map(np.array,(q,correct,base))
    guard=sum(harm)<=.01*sum(base) and sum(c<.2*q)<=sum(b<.2*q)
    return {"guard":bool(guard),"correct":int(sum(c)),"macro":float(np.mean(c/q)),
            "baseline":int(sum(b)),"damage":int(sum(harm)),"edits":edits}


def inner_rows(root, out, fold, arm):
    v134,v135,v136,v136b = releases(root)
    frozen = choice(v135/f"fold-{fold}",arm)[2]
    cfg = settings()
    for i,(split,(prior,_,_),head) in enumerate(inner_models(v134,v135,fold,arm)):
        folder=out/f"fits/fold-{fold}/{arm}/inner-{i}"
        path=folder/"training.json"
        if path.with_suffix(".sha256").exists():
            data=sealed(path)
            yield data["fit"],data["validation"]
            continue
        parents=split["fit"]+split["validation"]
        descriptors=read_cache(v134,parents)
        actor_rows={}
        for sid in parents:
            original=v136/"frozen"/f"fold-{fold}"/arm/"inner"/str(i)/f"{sid}.json"
            fallback=v136b/f"fold-{fold}"/arm/"inner"/str(i)/"generated"/f"{sid}.json"
            cached=sealed(original if original.exists() else fallback)
            n=Numbering(descriptors[sid][arm],prior,*config())
            b=frozen_emit(n,cached["pools"]["old"],head,frozen,[])
            base=labels_of(label_map(b))
            donors=[{"labels":propagate({**h,"labels":labels_of(h["labels"])},n.by_id,n.prior,n.cfg,n.extent,True),
                     "source":h["source"]} for h in cached["pools"]["expanded"]]
            actor_rows[sid]={"base":base,
                             "pool":proposals(n,evidence(n,parameters()),base,donors,cfg)["single"]}
            n.clear()
        actor_card=folder/"actor.json"
        receipt(actor_card,actor_rows)
        measured=read_cache(v134,parents,with_reference=True)
        result={}
        for sid,r in actor_rows.items():
            ref=measured[sid][1]
            result[sid]=examples(labels_of(r["base"]),r["pool"],
                                 {int(k):v for k,v in ref["counts"][arm].items()},ref["qualified_targets"])
        data={"fit":{s:result[s] for s in split["fit"]},"validation":{s:result[s] for s in split["validation"]},
              "actor_sha256":file_sha256(actor_card),"prior_fit":split["fit"],"prior_validation":split["validation"]}
        receipt(path,data)
        print("Prepared grouped local training",fold,arm,i,flush=True)
        yield data["fit"],data["validation"]


def tune(splits):
    cfg = settings()["train"]
    comparisons=[]
    for strength in cfg["ridge"]:
        rows=[]
        fitted=[]
        for fitting,validation in splits:
            head=train(fitting,strength)
            fitted.append(head)
            rows.extend((head,record) for record in validation.values())
        l3=trial(rows,lambda head,candidates:prediction(head,candidates))
        policies=[{"retain":True},*({"net":n,"damage":d,"boundary":b}
                                  for n,d,b in product(cfg["net"],cfg["damage"],cfg["boundary"]))]
        tested=[{"policy":p,**trial(rows,lambda head,candidates:prediction(head,candidates,p))} for p in policies]
        best=max(tested,key=lambda r:(r["guard"],r["macro"],r["correct"],-r["damage"]))
        comparisons.append({"ridge":strength,"L3":l3,"L4":best,"policies":tested,"inner_heads":fitted})
    winner=max(comparisons,key=lambda x:(x["L4"]["guard"],x["L4"]["macro"],x["L4"]["correct"],
                                         x["L3"]["macro"],-x["ridge"]))
    return {"ridge":winner["ridge"],"policy":winner["L4"]["policy"],"comparisons":comparisons}


def add_actor_arms(case, descriptor, prior, trained):
    if not trained:
        return case
    n=Numbering(descriptor,prior,*config())
    baseline=case["rules"]["L0"]
    pool=case["stages"]["emitted"]["single"]
    for m,policy in (("L3",None),("L4",trained["policy"])):
        i=prediction(trained["head"],pool,policy)
        repair=pool[i] if i is not None else None
        case["selected"][m]=repair
        case["rules"][m]=apply_labels(n,baseline,repair)
    n.clear()
    return case


def freeze_added(source, target, raw, priors, fitted):
    cfg=sealed(source/"configuration.json")
    receipt(target/"configuration.json",cfg)
    values={}
    for sid,row in raw:
        original=archive_actor(source,sid)
        result={a:add_actor_arms(original[a],row[a],priors[a],fitted.get(a)) for a in ARMS}
        path=target/"actor"/f"{sid}.json"
        receipt(path,result)
        values[sid]=file_sha256(path)
    receipt(target/"actor_freeze.json",{"actors":values,
                                       "configuration_sha256":file_sha256(target/"configuration.json")})


def fold_train(root,out,i):
    arms=authorized(out)
    if not arms:
        print("Local statistical training not authorized",flush=True)
        return
    v134,v135,_,v136b=releases(root)
    models={}
    for arm in arms:
        splits=list(inner_rows(root,out,i,arm))
        tuning=tune(splits)
        crossfit={sid:record for _,validation in splits for sid,record in validation.items()}
        if len(crossfit)!=21:
            raise ValueError("Local training requires 21 distinct cross-fitted parents")
        model={"head":train(crossfit,tuning["ridge"]),"policy":tuning["policy"],"tuning":tuning}
        receipt(out/f"fits/fold-{i}/{arm}/model.json",model)
        models[arm]=model
    source=out/f"fold-{i}"
    target=out/f"trained-fold-{i}"
    ids=sealed(source/"configuration.json")["anatomies"]
    for a in arms:
        if set(models[a]["head"]["parents"])&set(ids):
            raise ValueError("Fold parent leakage")
    freeze_added(source,target,read_cache(v134,ids).items(),{a:choice(v135/f"fold-{i}",a)[0] for a in ARMS},models)
    score_cases(root,target,"development",i,v136b/f"fold-{i}")


def history_run(root,out):
    v134,_,_,v136b=releases(root)
    auth=authorized(out)
    cases,reports=aggregate(out)
    models={}
    if auth:
        fitted={}
        for i in range(4):
            p=out/f"trained-fold-{i}"
            fitted.update(sealed(p/"evaluation.json")["cases"])
        for a in auth:
            reports[a]["actors"]=actor_summaries(fitted,a)
            heads=[sealed(out/f"fits/fold-{i}/{a}/model.json") for i in range(4)]
            strength=Counter(h["head"]["ridge"] for h in heads).most_common(1)[0][0]
            policy=Counter(tuple(sorted(h["policy"].items())) for h in heads).most_common(1)[0][0]
            samples={}
            for i in range(4):
                folder=out/f"fold-{i}"
                ids=sealed(folder/"configuration.json")["anatomies"]
                for sid,(_,ref) in read_cache(v134,ids,with_reference=True).items():
                    data=archive_actor(folder,sid)[a]["stages"]["emitted"]
                    samples[sid]=examples(labels_of(data["base"]),data["single"],
                                         {int(k):v for k,v in ref["counts"][a].items()},ref["qualified_targets"])
            models[a]={"head":train(samples,strength),"policy":dict(policy)}
    selection={}
    for a in ARMS:
        table=reports[a]["actors"]
        base=table["L0"]["summary"]["domains"]["target_semantic"]
        passing=[]
        for m,r in table.items():
            target=r["summary"]["domains"]["target_semantic"]
            if (r["guard"] and r["summary"]["engineering"]["pass"] and
                target["overall_accuracy"]>base["overall_accuracy"] and
                target["overall_accuracy_anatomy_macro"]>base["overall_accuracy_anatomy_macro"]):
                passing.append(m)
        selection[a]=max(passing,key=lambda m:selection_score(table[m]["summary"])) if passing else "L0"
    gate=sealed(out/"gate.json")
    allow_two=any(row["double_indicated"] for row in gate["decisions"].values())
    lock={"selection":selection,"models":models,"development":reports,"authorized":auth,
          "gate_sha256":file_sha256(out/"gate.json"),"double":allow_two}
    receipt(out/"selection.json",lock)
    for role in ("calibration","retrospective"):
        folder=out/"historical"/role
        src=prepare_cases(root,folder,role,allow_two=allow_two,lock=file_sha256(out/"selection.json"))
        if models:
            prior=sealed(v136b/"locked/configuration.json")["priors"]
            target=out/"historical"/f"{role}-trained"
            raw=((item[0],geometry(item,config()[1])[1]) for item in historical(root,v134,role))
            freeze_added(folder,target,raw,prior,models)
            folder=target
        score_cases(root,folder,role,None,src)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("train","historical"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--fold",type=int,choices=range(4))
    a=p.parse_args()
    if a.stage=="train":
        fold_train(a.root,a.out,a.fold)
    else:
        history_run(a.root,a.out)


if __name__=="__main__":
    main()
