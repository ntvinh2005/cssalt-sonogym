"""Anatomy-separated tests for incremental information from observed ultrasound."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import FOLDS, paths
from .stage1_landmark_v19_evaluate import boot
from .stage1_landmark_v26 import targets, upstream
from .stage1_landmark_v31_data import PROTOCOL, load
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz

SOURCES=("patch","encoder")
TASKS=("four_class","TP_SAP","lumbar_sacrum","adjacent_instance")


def fit_logit(train,penalty=.06):
    """Each anatomy contributes equally and each present class has equal weight within it."""
    xs,ys,ws=[],[],[]
    for x,y in train:
        if not len(y):
            continue
        count=np.bincount(y)
        ws.append(1/(count[y]*np.count_nonzero(count)))
        xs.append(x);ys.append(y)
    x,y,w=map(np.concatenate,(xs,ys,ws))
    w/=w.sum()
    keys=np.unique(y)
    target=np.eye(len(keys))[np.searchsorted(keys,y)]
    mean=np.average(x,axis=0,weights=w)
    scale=np.maximum(np.sqrt(np.average((x-mean)**2,axis=0,weights=w)),1e-4)
    a=np.column_stack((np.clip((x-mean)/scale,-8,8),np.ones(len(x))))
    def objective(param):
        c=param.reshape(a.shape[1],len(keys))
        p=log_softmax(a @ c,axis=1)
        loss=-np.sum((w[:,None]*target)*p)+.5*penalty*np.sum(c[:-1]**2)
        g=a.T@((np.exp(p)-target)*w[:,None])
        g[:-1]+=penalty*c[:-1]
        return loss,g.ravel()
    opt=minimize(objective,np.zeros(a.shape[1]*len(keys)),jac=True,method="L-BFGS-B",
                 options={"maxiter":180,"ftol":1e-10})
    return {"center":mean,"scale":scale,"coefficients":opt.x.reshape(a.shape[1],len(keys)),
            "classes":keys,"success":bool(opt.success),"n":len(y),"parents":len(xs)}


def predict(model,x):
    a=np.column_stack((np.clip((x-model["center"])/model["scale"],-8,8),np.ones(len(x))))
    return softmax(a@model["coefficients"],axis=1)


def geometry(x):
    centered=(x-np.median(x,axis=0))/50.
    d,i=cKDTree(x).query(x,k=min(16,len(x)))
    local=x[i]-x[:,None,:]
    covariance=np.einsum("nik,nil->nkl",local,local)/local.shape[1]
    shape=np.linalg.eigvalsh(covariance)
    return np.column_stack((centered,np.log1p(shape),d[:,[3,7,15]]/10.,
                            np.abs(local).mean(1)/10.))


def pair_examples(t,x,quality,rng):
    keep=np.flatnonzero(quality&(t["truth"]>=0)&(t["owner"]>0))
    if len(keep)<17:
        return np.empty((0,2),int),np.empty(0,int)
    selected={}
    row=cKDTree(x[keep]).query(x[keep],k=16)[1][:,1:]
    for i,adj in enumerate(row):
        idx=keep[i]
        nn=keep[adj]
        p=nn[t["part"][nn]==t["part"][idx]]
        pos=p[t["truth"][p]==t["truth"][idx]]
        neg=p[(abs(t["owner"][p]-t["owner"][idx])==1)&(t["truth"][p]!=t["truth"][idx])]
        if len(pos) and len(neg):
            # Match local physical distance. Keep anonymous identities out of features.
            j=int(neg[0])
            ds=np.linalg.norm(x[pos]-x[idx],axis=1)
            k=int(pos[np.argmin(abs(ds-np.linalg.norm(x[j]-x[idx])))])
            selected[tuple(sorted((idx,k)))]=1
            selected[tuple(sorted((idx,j)))]=0
    ix,r=[],[]
    for c in (0,1):
        pairs=[key for key,y in selected.items() if y==c]
        for j in rng.permutation(len(pairs))[:400]:
            ix.append(pairs[j]);r.append(c)
    return np.array(ix,int).reshape(-1,2),np.array(r,int)


def source_data(root,out,v17,plan,fold,sid,phase,cfg):
    z,r=load(out,phase,fold,sid)
    target,seal=targets(v17,fold,sid,"D1",paths(root,v17,fold,sid,"D1"))
    np.testing.assert_array_equal(target["vertex_index"],z["vertex_index"])
    trust=target["part"]>=0
    if phase=="fit":
        q=out.parent/"sonogym-v26"/"quality"/fold/"D1"/f"{sid}.npz"
        proof=sealed(q.with_suffix(".json"))
        check(q,proof["sha256"])
        if proof["target"]!=seal["sha256"] or proof["cloud"]!=r["cloud_seal"]:
            raise ValueError("Hard supervision and registered evidence refer to different vertices")
        trust&=npz(q)["hard"]
    trust&=(z["lanes"]>=2)&(z["correspondence_rms_mm"]<=1.2)
    x=geometry(z["xyz"])
    obs=z["mean"]
    imag={"patch":np.column_stack((obs[:,:10],obs[:,22:],z["meta"])),
          "encoder":np.column_stack((obs[:,10:],z["meta"]))}
    rng=np.random.default_rng(cfg["seed"])
    pair,pair_y=pair_examples(target,z["xyz"],trust,rng)
    v=target["part"]
    tasks={"four_class":(trust,v),"TP_SAP":(trust&np.isin(v,(0,1)),v),
           "lumbar_sacrum":(trust,v==3)}
    rows={}
    for key,(support,truth) in tasks.items():
        take=np.flatnonzero(support)
        # Bound each class at a stable per-anatomy volume.
        ids=np.concatenate([rng.permutation(take[truth[take]==y])[:700] for y in np.unique(truth[take])]) if len(take) else take
        rows[key]=(x[ids],{k:a[ids] for k,a in imag.items()},truth[ids].astype(int),ids)
    pair_x=lambda a:np.column_stack((abs(a[pair[:,0]]-a[pair[:,1]]),(a[pair[:,0]]+a[pair[:,1]])/2))
    rows["adjacent_instance"]=(pair_x(x),{k:pair_x(a) for k,a in imag.items()},pair_y,np.zeros(len(pair_y),int))
    return rows


def input_matrix(x,u,arm):
    if arm=="geometry":
        return x
    if arm=="ultrasound":
        return u
    if arm=="combined":
        return np.column_stack((x,u))
    rng=np.random.default_rng(314)
    if arm=="matched":
        control=np.sin(x@rng.normal(size=(x.shape[1],u.shape[1])))
    else:
        control=u[rng.permutation(len(u))]
    return np.column_stack((x,control))


def grade(y,p,keys):
    scores=keys[p.argmax(1)]
    correct=scores==y
    recalls={int(i):[int((correct&(y==i)).sum()),int((y==i).sum())] for i in np.unique(y)}
    conf=p.max(1)
    bin=np.minimum(9,(conf*10).astype(int))
    ece=sum(abs(correct[bin==b].sum()-conf[bin==b].sum()) for b in range(10))/max(1,len(y))
    return {"balanced":float(np.mean([a/n for a,n in recalls.values()])) if recalls else None,
            "accuracy":float(correct.mean()) if len(y) else None,"recall":recalls,"n":len(y),"ece":float(ece)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    v17,plan=upstream(a.root);cfg=read_json(PROTOCOL)
    rows=[]
    for fold in FOLDS:
        split=plan["splits"][fold]
        fit={s:source_data(a.root,a.out,v17,plan,fold,s,"fit",cfg) for s in split["fit"]}
        valid={s:source_data(a.root,a.out,v17,plan,fold,s,"inner",cfg) for s in split["inner"]}
        for task in TASKS:
            for source in SOURCES:
                for arm in ("geometry","ultrasound","combined","matched","mismatched"):
                    tr=[(input_matrix(x,u[source],arm),y) for t in fit.values() for x,u,y,_ in [t[task]]]
                    model=fit_logit(tr)
                    for sid,t in valid.items():
                        x,u,y,_=t[task]
                        if not len(y):
                            continue
                        values=predict(model,input_matrix(x,u[source],arm))
                        rows.append({"fold":fold,"sid":sid,"task":task,"source":source,"arm":arm,
                                     **grade(y,values,model["classes"]), "fit_n":model["n"],"fit_parents":model["parents"]})
        print("Completed observation information audit",fold,flush=True)
    records=[]
    lookup={(r["fold"],r["sid"],r["task"],r["source"],r["arm"]):r["balanced"] for r in rows}
    ordinary={}
    for src in SOURCES:
        for task in TASKS:
            values=defaultdict(list)
            for f,s,t,g,arm in lookup:
                if (t,g,arm)!=(task,src,"combined"):
                    continue
                base=[lookup[f,s,t,g,k] for k in ("geometry","matched","mismatched")]
                values[s].append(lookup[f,s,t,g,arm]-max(base))
            d=[float(np.mean(x)) for x in values.values()]
            ci=boot([(x,1) for x in d],cfg)
            avg=float(np.mean(d)) if d else None
            records.append({"source":src,"task":task,"n":len(d),"paired_mean":avg,"CI":ci,
                 "passes":len(d)>=cfg["minimum_probe_anatomies"] and ci[0]>cfg["minimum_probe_gain"]})
            if task=="four_class":
                ordinary[src]=avg
    eligible=[x for x in records if x["task"]!="four_class" and x["passes"]
              and ordinary[x["source"]]>=cfg["minimum_ordinary_accuracy_delta"]]
    winner=max(eligible,key=lambda x:x["paired_mean"],default=None)
    receipt(a.out/"observation_gate.json",{"selected":winner,"method":file_sha256(PROTOCOL),
            "comparisons":records,"rows":rows,"calibration":"descriptive equal-width ECE; no actor calibration"})
    print("Observation gate",winner,records,flush=True)


if __name__=="__main__":
    main()
