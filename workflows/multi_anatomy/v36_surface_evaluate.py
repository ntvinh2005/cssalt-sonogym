"""Adjudicate sealed physical pairs, match hard negatives, and report screening."""

from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v81_data import receipt
from .v36_surface import V17

ARMS=("G0","Embedding","G1_geometry","G1_E2","B0","B1_ablation","B1")


def table(path,rows,keys=None):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys or list(dict.fromkeys(k for v in rows for k in v)),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def owner(base,ref,g,cfg):
    take=np.flatnonzero(base["membership"]==g)
    part=ref["E0_reference_part"][take]
    level=ref["E0_reference_level"][take]
    side=ref["E0_reference_side"][take]
    declared=base["part"][take]
    valid=(level>0)&(level<=5)&np.isin(part,(0,1,2))
    if (valid.sum()<cfg["ownership_min_points"] or (cfg["ownership_min_coverage"] is not None and valid.mean()<cfg["ownership_min_coverage"])):
        return None
    keys=np.column_stack((part[valid],level[valid],np.where(part[valid]==2,2,side[valid])))
    labels,counts=np.unique(keys,axis=0,return_counts=True)
    k=np.argmax(counts)
    if (counts[k]/valid.sum()<cfg["ownership_purity"] or labels[k,0]!=np.median(declared)
            or labels[k,2]<0):
        return None
    return tuple(map(int,labels[k]))


def flatten(case,role,route,r,a,b,ordinal,e2_offset):
    row={k:v for k,v in r.items() if k!="arms"}
    state="unadjudicated" if a is None or b is None else "same_structure_fragment" if a==b else "same" if a[1]==b[1] else (
        "adjacent" if abs(a[1]-b[1])==1 else "nonadjacent")
    key="/".join("-".join(map(str,v)) for v in sorted((a,b))) if state in ("same","adjacent") else None
    row.update(case=case,cohort=role,route=route,category=state,physical_pair=key,physical_representative=False,owner_i=None if a is None else a[1],
               owner_j=None if b is None else b[1],e2_offset=e2_offset,
               pair=f"{case}/{r['i']}-{r['j']}",in_matched=False,match_id=None)
    available=r["nearest_mm"] is not None
    for method,s,binary in (
        ("G0",-r["center_mm"],r["center_mm"]<=ordinal),
        ("Embedding",-r["embedding_distance"],None),
        ("G1_geometry",r["e2_geometric"],r["e2_geometric"] is not None and r["e2_geometric"]>=.5),
        ("G1_E2",r["e2"],e2_offset==0)):
        row[method+"_score"]=s if available else None
        row[method+"_state"]=("unknown" if not available or s is None else
                              "unthresholded" if binary is None else "connected" if binary else "no supported path")
    for method in ("B0","B1_ablation","B1"):
        v=r["arms"].get(method)
        row[method+"_score"]=v["score"] if v else None
        row[method+"_state"]=v["state"] if v else "unknown"
        for k in ("path_mm","stretch","largest_step_mm","weakest_step_mm","intermediates","frames","lanes","view_cells",
                  "edge_witness_fraction","redundant_edge_fraction","tangent_agreement"):
            row[method+"_"+k]=v[k] if v else None
    return row


def match(rows,cfg,e2_only=False):
    pool=defaultdict(list)
    keys=cfg["matched_calipers"]
    for r in rows:
        if r["category"] in ("same","adjacent") and r["nearest_mm"] is not None and (not e2_only or r["e2"] is not None):
            pool[r["case"],r["part_pair"]].append(r)
    matches=[]
    for (case,part),v in sorted(pool.items()):
        a=[r for r in v if r["category"]=="same"]
        b=[r for r in v if r["category"]=="adjacent"]
        if not a or not b:
            continue
        def features(r):
            return [np.log(max(r["density"],1.e-8)) if k=="density_log" else r[k] for k in keys]
        x,y=(np.array([features(r) for r in z]) for z in (a,b))
        delta=abs(x[:,None]-y[None,:])/np.array(list(keys.values()))
        ok=np.max(delta,axis=2)<=1
        dist=np.linalg.norm(delta,axis=2)
        i,j=linear_sum_assignment(np.where(ok,dist,10000))
        for u,vv in zip(i,j):
            if ok[u,vv]:
                matches.append(dict(case=case,part_pair=part,same=a[u]["pair"],adjacent=b[vv]["pair"],
                    cost=float(dist[u,vv]),**{"delta_"+k:float(z) for k,z in zip(keys,abs(x[u]-y[vv]))}))
    return matches


def scores(rows,arm,keep_missing):
    chosen=[r for r in rows if r["category"] in ("same","adjacent")]
    use=[r for r in chosen if keep_missing or r[arm+"_score"] is not None]
    y=np.array([r["category"]=="same" for r in use],bool)
    s=np.array([float(r[arm+"_score"]) if r[arm+"_score"] is not None else -1e6 for r in use])
    return y,s


def ranking(y,s):
    positives=int(y.sum())
    negatives=len(y)-positives
    if not positives or not negatives:
        return None,None
    auc=(rankdata(s)[y].sum()-positives*(positives+1)/2)/(positives*negatives)
    order=np.argsort(-s,kind="stable")
    z=np.r_[np.flatnonzero(np.diff(s[order])!=0),len(s)-1]
    tp=np.cumsum(y[order])[z]
    ap=np.sum(np.diff(np.r_[0,tp])/positives*tp/(z+1))
    return float(auc),float(ap)


def ratio(a,b):
    return a/b if b else None


def binary(rows,method,threshold=None):
    pos=[r for r in rows if r["category"]=="same"]
    neg=[r for r in rows if r["category"]=="adjacent"]
    rule=(lambda x:x[method+"_state"]=="connected") if threshold is None else (
        lambda x:x[method+"_score"] is not None and x[method+"_score"]>=threshold)
    tp=sum(map(rule,pos))
    fp=sum(map(rule,neg))
    t,f=ratio(tp,len(pos)),ratio(fp,len(neg))
    auc,ap=ranking(*scores(rows,method,True))
    auc_available,ap_available=ranking(*scores(rows,method,False))
    return dict(same=len(pos),same_connected=tp,same_rate=t,same_unknown=sum(r[method+"_state"]=="unknown" for r in pos),
                adjacent=len(neg),adjacent_connected=fp,adjacent_rate=f,
                adjacent_unknown=sum(r[method+"_state"]=="unknown" for r in neg),precision=ratio(tp,tp+fp),
                recall=t,lr_positive=None if t is None or f is None or (not t and not f) else t/f if f else "inf",
                rate_delta=None if t is None or f is None else t-f,auroc=auc,average_precision=ap,
                auroc_available=auc_available,ap_available=ap_available,
                anatomies=len({r["case"] for r in pos+neg}))


def recall_operating_points(rows,method):
    y,s=scores(rows,method,True)
    if not y.any():
        return []
    order=np.argsort(-s,kind="stable")
    z=np.r_[np.flatnonzero(np.diff(s[order])!=0),len(s)-1]
    tp=np.cumsum(y[order])[z]
    # Missing evidence is never a positive; zero is the connected score floor for graphs.
    supported=s[order][z]>-1e5
    if method.startswith("B"):
        supported &= s[order][z]>0
    return [(float(s[order][k]),int(t),int(k+1-t)) for k,t in zip(z[supported],tp[supported])]


def boot(rows,cfg):
    by=defaultdict(list)
    for r in rows:
        by[r["case"]].append(r)
    output=[]
    for control in ("G0","Embedding","G1_geometry","G1_E2","B0","B1_ablation"):
        contributions=[]
        for case,data in by.items():
            use=[r for r in data if r[control+"_score"] is not None and r["B1_score"] is not None]
            aa=ranking(*scores(use,"B1",True))[0]
            bb=ranking(*scores(use,control,True))[0]
            if aa is not None and bb is not None:
                contributions.append(aa-bb)
        ci=[None,None]
        if len(contributions)>=5:
            rng=np.random.default_rng(cfg["seed"])
            picked=rng.choice(contributions,(cfg["bootstrap_iterations"],len(contributions)),replace=True).mean(1)
            ci=np.quantile(picked,[.025,.975]).tolist()
        output.append(dict(metric="paired_macro_AUROC_increment",control=control,matched_anatomies=len(contributions),
                      difference=float(np.mean(contributions)) if contributions else None,
                      positive_anatomies=sum(x>0 for x in contributions),lower=ci[0],upper=ci[1]))
    for arm in ("G0","G1_E2","B0","B1_ablation","B1"):
        values=[binary(r,arm)["rate_delta"] for r in by.values()]
        values=[v for v in values if v is not None]
        ci=[None,None]
        if len(values)>=5:
            rng=np.random.default_rng(cfg["seed"])
            replicate=rng.choice(values,(cfg["bootstrap_iterations"],len(values)),replace=True).mean(1)
            ci=np.quantile(replicate,[.025,.975]).tolist()
        output.append(dict(metric="paired_macro_connection_rate_difference",control=arm+"_rate",
                      matched_anatomies=len(values),difference=float(np.mean(values)) if values else None,
                      positive_anatomies=sum(x>0 for x in values),lower=ci[0],upper=ci[1]))
    return output


def run(root,work,out,cfg,actor_dir=None):
    actor_dir=out if actor_dir is None else actor_dir
    out.mkdir(parents=True,exist_ok=True)
    cards=sealed(actor_dir/"actor_seal.json")
    data=[]
    counts=[]
    hashes=[]
    for case,h in sorted(cards.items()):
        f=actor_dir/"actor"/f"{case}.json"
        check(f,h)
        observed=sealed(f)
        ref,ref_hash=reference(root/V17,case)
        p,=(work/"sonogym-v32/inventory").glob(f"*/{case}/E0-S1.npz")
        base,stamp=read_map(p)
        np.testing.assert_array_equal(base["vertex"],ref["E0_vertex_index"])
        actor_path=Path(stamp["source"]["source"])/"actor.json"
        check(actor_path,stamp["source"]["actor_hash"])
        actor=sealed(actor_path)
        e2=actor["probabilities"].get("E2_only",actor["probabilities"]["learned"])
        e2_actual={tuple(sorted((i,j))):int(np.argmax(x))-4 for (i,j),x in zip(actor["edges"],e2,strict=True)}
        ownership={int(g):owner(base,ref,g,cfg) for g in np.unique(base["membership"]) if g>=0}
        members,sizes=np.unique(base["membership"],return_counts=True)
        support=dict(zip(members,sizes))
        physical={}
        flat={}
        for route,rows in observed["pairs"].items():
            flat[route]=[]
            for r in rows:
                a,b=ownership[r["i"]],ownership[r["j"]]
                z=flatten(case,observed["cohort"],route,r,a,b,cfg["geometry_operating_center_mm"],
                          e2_actual.get((r["i"],r["j"])))
                flat[route].append(z)
                key=z["physical_pair"]
                if route=="E0" and key:
                    i,j=r["i"],r["j"]
                    rank=(-min(support[i],support[j]),-max(support[i],support[j]),i,j)
                    if key not in physical or rank<physical[key]:
                        physical[key]=rank
            counts.append(dict(case=case,route=route,cohort=observed["cohort"],**observed["counts"][route],
                               qualified_endpoint_clusters=sum(x is not None for x in ownership.values())))
        for entries in flat.values():
            for r in entries:
                chosen=physical.get(r["physical_pair"])
                r["physical_representative"]=bool(chosen and chosen[2:]==(r["i"],r["j"]))
                data.append(r)
        hashes.append(dict(case=case,actor_sha256=h,reference=ref_hash,**observed["inputs"],
                           a2=observed["a2_inputs"]["observations"],a2_checkpoint=observed["a2_inputs"]["checkpoint"]))
    comparisons,groups,ci,operating,curve,conditional,mb,availability,decisions=[],[],[],[],[],[],[],[],[]
    for route in ("E0","A2"):
        rows=[r for r in data if r["route"]==route]
        row_map={r["pair"]:r for r in rows}
        reps=[r for r in rows if r["physical_representative"]]
        for e2_only in (False,True):
            matches=match(reps,cfg,e2_only)
            for k,r in enumerate(matches):
                if not e2_only:
                    for side in ("same","adjacent"):
                        row_map[r[side]]["in_matched"]=True
                        row_map[r[side]]["match_id"]=k
                mb.append(dict(route=route,scope="E2-matched" if e2_only else "matched",match_id=k,**r))
        qualified=reps
        matched=[r for r in qualified if r["in_matched"]]
        e2_matches={r[k] for r in mb if r["route"]==route and r["scope"]=="E2-matched" for k in ("same","adjacent")}
        e2_matched=[r for r in qualified if r["pair"] in e2_matches]
        common_e2=[r for r in qualified if r["e2"] is not None and r["B1_score"] is not None]
        for subset,items in (("all",qualified),("matched",matched),("E2-matched",e2_matched),("E2-common",common_e2)):
            for arm in ARMS:
                z=binary(items,arm)
                comparisons.append(dict(route=route,subset=subset,arm=arm,**z))
                points=recall_operating_points(items,arm)
                for t,tp,fp in points:
                    curve.append(dict(route=route,subset=subset,method=arm,threshold=t,tp=tp,fp=fp,
                                      precision=ratio(tp,tp+fp),recall=ratio(tp,z["same"])))
                base_recall=binary(items,"B1")["recall"]
                for target in tuple(dict.fromkeys(v for v in (base_recall,cfg["screen_recall"]) if v)):
                    above=[p for p in points if p[1]>=target*z["same"]-1e-9]
                    if above:
                        t,tp,fp=min(above,key=lambda p:(p[1],p[2]))
                        operating.append(dict(route=route,subset=subset,method=arm,target_recall=target,
                             threshold=t,tp=tp,fp=fp,precision=ratio(tp,tp+fp),recall=ratio(tp,z["same"])))
            if subset!="all":
                ci.extend(dict(route=route,subset=subset,**r) for r in boot(items,cfg))
            for cohort in sorted({r["cohort"] for r in items}):
                for case in sorted({r["case"] for r in items if r["cohort"]==cohort}):
                    sub=[r for r in items if r["case"]==case]
                    for arm in ARMS:
                        groups.append(dict(route=route,subset=subset,group_by="case",group=case,arm=arm,**binary(sub,arm)))
            for part in sorted({r["part_pair"] for r in items}):
                sub=[r for r in items if r["part_pair"]==part]
                for arm in ARMS:
                    groups.append(dict(route=route,subset=subset,group_by="part_pair",group=part,arm=arm,**binary(sub,arm)))
        for lo,hi in ((0,.15),(.15,.5),(.5,.85),(.85,1.000001)):
            sub=[r for r in common_e2 if lo<=r["e2"]<hi]
            for arm in ("B0","B1_ablation","B1"):
                conditional.append(dict(route=route,e2_band=f"{lo}-{hi}",arm=arm,**binary(sub,arm)))
        for case in sorted({r["case"] for r in rows}):
            labels=("all","same","adjacent","unadjudicated","nonadjacent","same_structure_fragment")
            for label in labels:
                rs=[r for r in rows if r["case"]==case and (label=="all" or r["category"]==label)]
                availability.append(dict(route=route,case=case,category=label,pairs=len(rs),**{
                    name.replace(" ","_"):sum(r["availability"]==name for r in rs) for name in (
                        "intermediate","partial","insufficient","uncertain provenance","unmapped endpoint")}))
        result=binary(matched,"B1")
        d={r["control"]:r for r in ci if r["route"]==route and r["subset"]=="matched"}
        e=next(x for x in ci if x["route"]==route and x["subset"]=="E2-matched" and x["control"]=="G1_E2")
        actual=(result["precision"] or 0)>=cfg["screen_precision"] and (result["recall"] or 0)>=cfg["screen_recall"]
        lr=result["lr_positive"]
        good=actual and (lr=="inf" or (lr or 0)>=cfg["screen_lr"])
        increment=all((d[k]["lower"] or 0)>0 for k in ("G0","B0","B1_ablation"))
        e2_increment=(e["lower"] or 0)>0
        verdict="GO" if good and increment and e2_increment else "LIMITED GO" if increment and e2_increment and not good else "NO-GO"
        decisions.append(dict(route=route,verdict=verdict,screen_point=good,increment=increment,e2_increment=e2_increment))
    for name,rows in (("PAIR_MEASUREMENTS",data),("SURFACE_AVAILABILITY",availability),("ARCHIVE_AND_PROVENANCE",counts),
                      ("MATCHES",mb),("COMPARISON",comparisons),("ANATOMY_AND_PART",groups),("BOOTSTRAP",ci),
                      ("E2_CONDITIONAL",conditional),("MATCHED_RECALL",operating),("PR_CURVES",curve),("INPUT_HASHES",hashes)):
        fields=["route","scope","match_id","case","part_pair","same","adjacent","cost"] if name=="MATCHES" and not rows else None
        table(out/f"{name}.csv",rows,fields)
    receipt(out/"decision.json",dict(primary=decisions[0],supplemental=decisions[1],case_split="only outside fitting preflight"))
    from .v36_surface_review import render
    render(root,work,out,data,cfg,actor_dir)

if __name__=="__main__":
    import argparse, json, os
    from time import perf_counter
    from .v36_surface import PROTOCOL

    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","work","result"):
        p.add_argument(k,type=Path)
    p.add_argument("revision")
    p.add_argument("--nested-controls",action="store_true")
    a=p.parse_args()
    start=perf_counter()
    q=json.loads(PROTOCOL.read_text())
    published=json.loads(Path("experiments/multi_anatomy/stage1_model_b_v30/protocol.json").read_text())["graph"]
    q.update(ownership_min_points=published["minimum_cluster_vertices"],ownership_purity=published["minimum_owner_purity"],
             ownership_min_coverage=None)
    src=a.result/"full"
    out=a.result/"published_distinct"
    if a.nested_controls:
        from .v36_surface_consistency import shared_paths
        intermediate=a.result/"nested_controls"
        shared_paths(src,intermediate)
        src=intermediate
        out=a.result/"final"
    run(a.root,a.work,out,q,src)
    receipt(out/"execution.json",dict(revision=a.revision,job=os.getenv("SLURM_JOB_ID"),seconds=perf_counter()-start,
            source_scores=file_sha256(src/"actor_seal.json"),scheme="V30 native qualified witnesses, distinct reference identities and measured-size representative",
            ownership={k:v for k,v in q.items() if k.startswith("ownership_")}))
