"""Measure incremental registered observation information on frozen E2 edges."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import FOLDS
from .stage1_landmark_v19_evaluate import boot, write_csv
from .stage1_landmark_v26 import targets, upstream
from .stage1_landmark_v30 import PROTOCOL as V30
from .stage1_landmark_v30_graph import qualified_nodes
from .stage1_landmark_v31_actor import decode_scene, predict_model
from .stage1_landmark_v31_data import PROTOCOL, load
from .stage1_landmark_v31_probe import fit_logit, predict
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


def measured_nodes(pred):
    out = []
    for cid in np.unique(pred["membership"]):
        if cid < 0:
            continue
        ix = np.flatnonzero(pred["membership"]==cid)
        part = int(pred["semantic"][ix[0]])
        if part in (0,1,2):
            out.append({"id":int(cid),"vertices":ix,"part":part})
    return out


def inputs(pred, obs, nodes, edges):
    cache = {}
    for row in nodes:
        ix = np.asarray(row["vertices"],int)
        med = np.median(pred["xyz_mm"][ix],axis=0)
        box = np.subtract(*np.quantile(pred["xyz_mm"][ix],[.9,.1],axis=0))
        q = pred["probability"][ix].mean(0)
        embedding = pred["embedding"][ix].mean(0)
        hits = np.flatnonzero(np.isin(pred["raw_to_fused"],ix))
        frames = set(map(int,obs["raw_frame"][hits]))
        lanes = set(map(int,obs["raw_lane"][hits]))
        vectors = obs["mean"][ix][:, np.r_[0:10,22:27]]
        cache[row["id"]] = (med,box,q,embedding,len(ix),row["part"],frames,lanes,
                            vectors.mean(0),obs["meta"][ix].mean(0))
    geo, extra = [], []
    for i,j in edges:
        a,b = cache[i],cache[j]
        delta = b[0]-a[0]
        geo.append(np.r_[delta/20.,abs(delta)/20.,np.linalg.norm(delta)/20.,a[1]/10.,b[1]/10.,
                         a[2],b[2],np.linalg.norm(a[3]-b[3]),np.log1p(a[4]),np.log1p(b[4]),a[5]==b[5]])
        frame_agreement = len(a[6]&b[6])/max(1,len(a[6]|b[6]))
        lane_agreement = len(a[7]&b[7])/max(1,len(a[7]|b[7]))
        # Co-observation is a feature. Temporal proximity never specifies an offset.
        extra.append(np.r_[frame_agreement,lane_agreement,a[8]-b[8],abs(a[8]-b[8]),a[9],b[9]])
    return np.asarray(geo),np.asarray(extra)


def relation(root,out,v17,plan,fold,cfg):
    train = [[],[]]
    sources = []
    graph_cfg = read_json(V30)["graph"]
    for sid in plan["splits"][fold]["fit"]:
        obs,r = load(out,"fit",fold,sid)
        cloud = Path(r["cloud"])
        targets_,_ = targets(v17,fold,sid,"D1",cloud)
        p,e,checkpoint = predict_model(out,fold,"B0",12,obs)
        mapping = np.empty(len(obs["raw_order"]), int)
        mapping[obs["raw_order"]] = np.repeat(obs["vertex_index"],np.diff(obs["raw_ptr"]))
        pred = decode_scene(root,out,fold,obs["xyz"],mapping,p,e)
        nodes = measured_nodes(pred)
        owners,_ = qualified_nodes({"nodes":nodes},targets_["part"],targets_["owner"],targets_["side"],graph_cfg)
        center = {r["id"]:np.median(pred["xyz_mm"][r["vertices"]],axis=0) for r in nodes}
        # Fit on measured nearby geometry independently of true level; qualification only masks targets.
        edges = [(i,j) for i in sorted(owners) for j in sorted(owners) if i!=j
                 and abs(center[i][0]-center[j][0])<=65 and np.linalg.norm(center[i]-center[j])<=80]
        if not edges:
            continue
        y = np.array([owners[j]-owners[i]+4 for i,j in edges],int)
        g,u = inputs(pred,obs,nodes,edges)
        train[0].append((g,y))
        train[1].append((np.column_stack((g,u)),y))
        sources.append({"sid":sid,"pairs":len(y),"checkpoint":checkpoint,"observation":r["arrays"]})
    models = [fit_logit(t) for t in train]
    scores = []
    for sid in plan["splits"][fold]["inner"]:
        actor = sealed(out/"actors"/"inner"/fold/sid/"B0-12.json")
        d = Path(actor["actor_source"])
        check(d/"actor.json",actor["actor_sha256"])
        card = sealed(d/"actor.json")
        check(d/"prediction.npz",card["sha256"])
        pred = npz(d/"prediction.npz")
        obs, _ = load(out,"inner",fold,sid)
        np.testing.assert_array_equal(obs["xyz"],pred["xyz_mm"])
        t,_ = targets(v17,fold,sid,"D1",Path(card["reconstruction_dir"]))
        owners,_ = qualified_nodes(card,t["part"],t["owner"],t["side"],graph_cfg)
        es = card["edges"]
        use = [k for k,(i,j) in enumerate(es) if i in owners and j in owners]
        if not use:
            continue
        edges = [es[k] for k in use]
        y = np.array([owners[j]-owners[i]+4 for i,j in edges],int)
        g,u = inputs(pred,obs,card["nodes"],edges)
        z = np.asarray(card["probabilities"]["learned"])[use].argmax(1)
        predictions = [z]+[model["classes"][predict(model,m).argmax(1)] for model,m in
                          zip(models,(g,np.column_stack((g,u))),strict=True)]
        for label,guess in zip(("E2","geometry","observation"),predictions,strict=True):
            score = guess==y
            pairs = [{"start":i,"end":j,"relative":int(t)-4,"predicted":int(p)-4} for (i,j),t,p in
                     zip(edges,y,guess,strict=True)]
            scores.append({"sid":sid,"fold":fold,"model":label,"edges":len(es),"qualified":len(edges),
                           "correct":int(score.sum()),"same":int((y==4).sum()),"same_correct":int((score&(y==4)).sum()),
                           "adjacent":int((abs(y-4)==1).sum()),"adjacent_correct":int((score&(abs(y-4)==1)).sum()),
                           "pairs":pairs})
        print(fold,sid,len(use),[q["correct"] for q in scores[-3:]],flush=True)
    receipt(out/"relation"/f"{fold}.json",{"fit":sources,"inner":scores,"models":models,"protocol":file_sha256(PROTOCOL)})


def summarize(out,cfg):
    rows = [r for f in FOLDS for r in sealed(out/"relation"/f"{f}.json")["inner"]]
    by = defaultdict(dict)
    for r in rows:
        by[r["sid"],r["fold"]][r["model"]] = r
    d = defaultdict(list)
    for (sid,_),v in by.items():
        q = v["observation"]["qualified"]
        d[sid].append([(v["observation"]["correct"]-v[k]["correct"])/q for k in ("geometry","E2")])
    same = [np.mean(t,axis=0) for t in d.values()]
    ci = [boot([(p[i],1) for p in same],cfg) for i in range(2)]
    totals = {k:{m:sum(r[m] for r in rows if r["model"]==k) for m in (
              "edges","qualified","correct","same","same_correct","adjacent","adjacent_correct")}
              for k in ("E2","geometry","observation")}
    passed = len(same)>=cfg["minimum_probe_anatomies"] and all(z[0]>0 for z in ci)
    receipt(out/"relation_gate.json",{"unique_inner":len(same),"positive_lower_limits_required":True,
            "paired_increments":{"vs_geometry":ci[0],"vs_E2":ci[1]},"counts":totals,
            "supported":passed})
    write_csv(out/"relation"/"inner.csv",[{k:v for k,v in r.items() if k!="pairs"} for r in rows])
    print("Relation gate",passed,ci,totals,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("fold","summary"))
    p.add_argument("--shard",type=int,default=0)
    a=p.parse_args()
    cfg=read_json(PROTOCOL)
    if a.action=="summary":
        summarize(a.out,cfg)
    else:
        import torch
        torch.set_num_threads(1)
        v17,plan=upstream(a.root)
        relation(a.root,a.out,v17,plan,FOLDS[a.shard],cfg)


if __name__=="__main__":
    main()
