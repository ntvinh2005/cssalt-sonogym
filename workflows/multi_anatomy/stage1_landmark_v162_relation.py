"""Signed relative offsets from frozen cluster descriptors."""

from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from .stage1_landmark_v132_rules import descriptors
from .stage1_landmark_v141_relation import logits, pair_design
from .stage1_landmark_v160_graph import OFFSETS
from .stage1_landmark_v161_graph import topology

GEOMETRY = "geometric"
LEARNED = "learned"
E2_ONLY = "E2_only"
MODES = (GEOMETRY, LEARNED, E2_ONLY)
GEOMETRIC_CLASS = np.minimum(abs(OFFSETS),2)


def features(a,b,spacing,prior):
    pair, coarse = pair_design(a,b,spacing,prior)
    xyz = (np.asarray(b["median"])-a["median"])/spacing
    # The numbering coordinate increases cranially. Numeric levels decrease cranially.
    steps = (a["s_common"]-b["s_common"])/spacing
    signed = [*pair,*xyz,steps, bool(a["track"] and a["track"]==b["track"]),
              np.log1p(a["point_count"])/5., np.log1p(b["point_count"])/5.,
              a["reliability"], b["reliability"],
              a["confidence"][1],b["confidence"][1], *np.eye(3)[a["part"]],*np.eye(3)[b["part"]]]
    conditional = -.5*((OFFSETS-steps)/.5)**2
    for c in range(3):
        at = GEOMETRIC_CLASS==c
        conditional[at] = log_softmax(conditional[at])
    return signed, coarse[GEOMETRIC_CLASS]+conditional


def design(rows, graph, spacing, priors):
    forward, backward, geometric = [], [], []
    for i,j in graph:
        a, b = rows[i], rows[j]
        f, g = features(a,b,spacing,priors)
        r, reverse = features(b,a,spacing,priors)
        np.testing.assert_allclose(g,reverse[::-1],atol=1e-10,rtol=0)
        forward.append(f)
        backward.append(r)
        geometric.append(g)
    return np.asarray(forward), np.asarray(backward), np.asarray(geometric).reshape((-1,9))


def fitting_scenes(records, stats, cfg, graph_plan, old_plan, *, extra):
    output = {}
    for sid in sorted(records):
        public, ref = records[sid]
        rows = {r["id"]:r for r in descriptors(public["J-Long"]["rows"],stats["prior"],cfg)}
        owners = {int(i):v for i,v in ref["owners"]["J-Long"].items()}
        spacing = stats["prior"]["spacing"]
        graph = topology(rows,spacing,graph_plan,old_plan,"E2")
        qualified = [(i,j) for i,j in graph if i in owners and j in owners]
        n_local = len(qualified)
        if extra:
            unseen = set(combinations(sorted(owners),2))-set(qualified)
            qualified.extend(sorted(unseen))
        f,b,g = design(rows,qualified,spacing,stats["pairs"])
        target = np.array([owners[j]-owners[i]+4 for i,j in qualified], dtype=int)
        output[sid] = (f,b,g,target,np.arange(len(target))<n_local)
    return output


def class_weight(target):
    return 1/np.bincount(target)[target]/len(np.unique(target))


def fit(scenes, penalty, extra_weight):
    feature, target, weight = [], [], []
    for f,b,_,truth,e2 in scenes.values():
        available = [(rows, mass) for rows,mass in ((e2,1-extra_weight),(~e2,extra_weight))
                     if rows.any() and mass>0]
        scale = sum(mass for _,mass in available)
        for at,mass in available:
            y=np.concatenate((truth[at],8-truth[at]))
            feature.append(np.concatenate((f[at],b[at])))
            target.append(y)
            weight.append(mass*class_weight(y)/scale)
    x, y, wt = np.concatenate(feature),np.concatenate(target),np.concatenate(weight)
    wt /= wt.sum()
    center = np.average(x,axis=0,weights=wt)
    scale = np.maximum(np.sqrt(np.average((x-center)**2,axis=0,weights=wt)),.05)
    x = np.column_stack(((x-center)/scale,np.ones(len(y))))
    active = np.unique(y)
    coded = np.searchsorted(active,y)
    truth = np.eye(len(active))[coded]

    def objective(flat):
        coef = flat.reshape(x.shape[1],len(active))
        logp = log_softmax(x@coef,axis=1)
        error = -np.sum(wt[:,None]*truth*logp)+.5*penalty*np.sum(coef[:-1]**2)
        grad = x.T@((np.exp(logp)-truth)*wt[:,None])
        grad[:-1] += penalty*coef[:-1]
        return error,grad.ravel()

    result=minimize(objective,np.zeros(x.shape[1]*len(active)),jac=True,method="L-BFGS-B",
                    options={"maxiter":180,"ftol":1e-10})
    if not result.success:
        raise RuntimeError(str(result.message))
    return {"center":center,"scale":scale,"coef":result.x.reshape(x.shape[1],len(active)),
            "labels":active,"support":np.bincount(y,minlength=9),"objective":float(result.fun),
            "penalty":penalty,"extra_pair_weight":extra_weight}


def symmetric_logits(model, f, b):
    if not len(f):
        return np.empty((0,9))
    forward=np.full((len(f),9),-16.)
    backward=np.full_like(forward,-16.)
    active=model["labels"]
    forward[:,active]=logits(model,f)
    backward[:,active]=logits(model,b)
    return (forward+backward[:,::-1])/2


def probability(logit, temperature):
    return np.exp(log_softmax(logit/temperature,axis=1))


def nll(logit, y, temperature):
    return float(-np.mean(log_softmax(logit/temperature,axis=1)[np.arange(len(y)),y]))


def tuning(blocks, plan):
    losses = {m:{} for m in MODES}
    held = {}
    for mode in MODES:
        penalties = plan["regularization"] if mode!=GEOMETRY else [None]
        for reg in penalties:
            entries = []
            for train, validation in blocks:
                model = (fit(train,reg,plan["extra_pair_weight"] if mode==LEARNED else 0.)
                         if reg is not None else None)
                for sid,(f,b,g,y,keep) in validation.items():
                    if keep.any():
                        entries.append((sid,g[keep] if model is None else symmetric_logits(model,f[keep],b[keep]),y[keep]))
            held[(mode,reg)] = entries
            for t in plan["temperature"]:
                losses[mode][reg,t] = float(np.mean([nll(g,y,t) for _,g,y in entries]))
    chosen = {m:min(loss,key=loss.get) for m,loss in losses.items()}
    options = []
    for threshold in plan["confidence_thresholds"]:
        row = {}
        for m in (GEOMETRY,LEARNED):
            reg,t = chosen[m]
            by_case=[]
            for _, g, y in held[m,reg]:
                p=probability(g,t)
                mask=p.max(axis=1)>=threshold
                by_case.append((float(np.mean(mask)),float(np.mean(mask & (p.argmax(axis=1)==y)))))
            coverage,correct=np.mean(by_case,axis=0)
            row[m]={"coverage":float(coverage),"precision":float(correct/coverage) if coverage else 0.}
        options.append({"threshold":threshold,"modes":row})
    accepted=[r for r in options if min(v["precision"] for v in r["modes"].values())
              >=plan["fitting_edge_precision"]]
    threshold=(accepted[0] if accepted else options[-1])["threshold"]
    return chosen,threshold,{"losses":{m:[{"regularization":k[0],"temperature":k[1],"nll":v}
                    for k,v in l.items()] for m,l in losses.items()}, "forest":options,
                    "fitting_precision_target_met":bool(accepted)}
