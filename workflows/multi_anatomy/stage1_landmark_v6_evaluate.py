"""Score sealed instances, anatomical association, and semantic retention."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree, distance

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_evaluate import choose, clusters, region_evaluation
from .stage1_landmark_v5_model import CONFIG as V5_CONFIG, confusion, metrics
from .stage1_landmark_v6_data import PROTOCOL, check, read_samples, sealed
from .stage1_landmark_v6_grouping import match_instances, pairs, ratio
from .stage1_landmark_v6_train import freeze

TARGETS = (("L4_TP_R",28,0),("L4_SAP_R",28,1),("L5_TP_R",27,0),("L5_SAP_R",27,1))


def cross_group_count(pred, groups):
    """Exact number of cross-group pairs and those sharing a non-noise predicted ID."""
    sizes=np.array([len(g) for g in groups],dtype=np.int64)
    if len(sizes)<2:
        return 0,0
    indices=np.concatenate(groups)
    assigned=pred[indices]
    good=assigned>=0
    merged=pairs(np.bincount(assigned[good]))
    within=sum(pairs(np.bincount(pred[g][pred[g]>=0])) for g in groups)
    return int(merged-within),int(pairs(np.array([len(indices)]))-pairs(sizes))


def anatomical_errors(rec, pred, conf, scores, radius):
    truth, xyz=rec["instance"],rec["xyz"]
    owners, side, sem=rec["owner_level"],rec["side"],rec["semantic"]
    ids=np.unique(truth[truth>=0])
    result=[]
    match={x["reference"]:x["prediction"] for x in scores["matches"]["0.5"]}
    for k in ids:
        ii=np.flatnonzero(truth==k)
        qs=clusters(xyz,ii,radius,1)
        supported_components=[q for q in qs if len(q)>=8]
        dc=cross_group_count(pred,supported_components)
        gaps=[float(cKDTree(xyz[a]).query(xyz[b])[0].min())
              for j,a in enumerate(supported_components) for b in supported_components[j+1:]]
        lr=cross_group_count(pred,[ii[side[ii]==0],ii[side[ii]==1]])
        pt=cross_group_count(pred,[ii[sem[ii]==0],ii[sem[ii]==2]])
        assigned=pred[ii]>=0
        result.append(dict(reference=int(k), offline_level=int(owners[ii[0]]),points=len(ii),assigned=int(assigned.sum()),
                           matched_prediction=match.get(k), disconnected_correct_total=dc, bilateral_correct_total=lr,
                           same_TP_SP_correct_total=pt, observed_components=[len(q) for q in qs],
                           observed_component_gap_max_mm=max(gaps,default=None),
                           predicted_coverage={str(j):int(np.sum(pred[ii]==j)) for j in np.unique(pred[ii])}))
    adjacent=[]
    for code in (27,28,29,30):
        a,b=[np.flatnonzero((truth>=0)&(owners==j)) for j in (code,code+1)]
        if not len(a) or not len(b):
            continue
        summary={}
        for name,group_a,group_b in [("all",a,b),*[(f"semantic_{s}",a[sem[a]==s],b[sem[b]==s]) for s in (0,1,2)]]:
            if not len(group_a) or not len(group_b):
                continue
            dist,near=cKDTree(xyz[group_b]).query(xyz[group_a])
            top=np.argsort(dist)[:80]
            x,y=pred[group_a[top]],pred[group_b[near[top]]]
            ok=(x>=0)&(y>=0)
            summary[name]=dict(pairs=len(top),both_assigned=int(ok.sum()),wrong_same=int((ok&(x==y)).sum()),
                               median_distance_mm=float(np.median(dist[top])))
        adjacent.append(dict(offline_levels=[code,code+1],pairs=summary))
    target={}
    for key,lev,c in TARGETS:
        idx=np.flatnonzero((owners==lev)&(sem==c)&(side==1)&(truth>=0))
        if not len(idx):
            target[key]={"points":0,"matched_points":0,"assigned":0,"competing_instance":0}
            continue
        assigned=pred[idx]>=0
        p=match.get(truth[idx[0]],-2)
        target[key]={"points":len(idx),"matched_points":int((pred[idx]==p).sum()),"assigned":int(assigned.sum()),
                     "competing_instance":int((assigned&(pred[idx]!=p)).sum())}
    unknown=(truth==-1)|(truth==-3)
    return dict(instances=result,adjacent=adjacent,target=target,
                unknown_high_assignment_score=int((unknown&(conf>=.75)).sum()))


def oracle_centroids(embedding, truth, actor_probability, cutoff):
    """Use retrospective reference centroids only as an offline separation diagnostic."""
    ids=np.unique(truth[truth>=0])
    if not len(ids):
        return {}
    centers=np.array([embedding[truth==k].mean(0) for k in ids])
    ds=distance.cdist(embedding,centers)
    nearest=ids[ds.argmin(1)]
    return {
        "oracle_foreground": match_instances(truth,np.where(truth>=0,nearest,-1))["scores"],
        "actor_foreground": match_instances(truth,np.where(actor_probability>=cutoff,nearest,-1))["scores"],
        "embedding_centroid_distance":distance.cdist(centers,centers).tolist(),
        "within_instance_RMS":[float(np.sqrt(np.mean(np.sum((embedding[truth==k]-m)**2,axis=1))))
                               for k,m in zip(ids,centers)]}


def semantic_score(rec, probability, threshold, historical=False):
    if historical:
        truth=np.where(rec["semantic"]==4,-1,rec["semantic"])
        n=4
    else:
        truth=rec["semantic"]
        n=5
    pred=choose(probability,threshold)
    pred=np.where(pred<n,pred,-1)
    result=metrics(confusion(truth,pred,n))
    cap=np.where((rec["reviewed_cap"]>=0)&(rec["reviewed_cap"]<n),rec["reviewed_cap"],-1)
    result["reviewed_caps"]=metrics(confusion(cap,pred,n))
    names=("TP","SAP","SP","Sacrum","Other")[:n]
    result["regions"]=region_evaluation(rec["xyz"],pred,truth,rec["source_level"],rec["side"],names,read_json(V5_CONFIG))[0]
    return result


def aggregate(rows):
    by={}
    for sid,r in rows.items():
        ana=r["anatomy"]
        by.setdefault(ana,[]).append(r)
    result={}
    for t in ("0.25","0.5"):
        p={}
        for a,rs in by.items():
            tp=sum(r["scores"][t]["matches"] for r in rs)
            n=sum(r["reference_instances"] for r in rs)
            pr=sum(r["evaluable_predictions"] for r in rs)
            numer=sum(r["scores"][t]["PQ"]*(r["reference_instances"]+r["evaluable_predictions"]) for r in rs)
            sum_iou=sum((r["scores"][t]["mIoU"] or 0.)*r["scores"][t]["matches"] for r in rs)
            p[a]={"mIoU":ratio(sum_iou,tp),"matches":tp,"references":n,"evaluable_preds":pr,"precision":ratio(tp,pr),"recall":ratio(tp,n),
                  "F1":ratio(2*tp,pr+n),"PQ":ratio(numer,pr+n)}
        result[t]={"anatomies":p,"matches":sum(x["matches"] for x in p.values()),
                   "references":sum(x["references"] for x in p.values()),
                   "macro":{k:float(np.mean([x[k] for x in p.values()])) for k in ("precision","recall","F1","PQ","mIoU")}}
    return result


def evaluate(source,v51,out):
    cfg=read_json(PROTOCOL)
    seal=sealed(out/"prediction_seal.json")
    check(out/"dataset.json",seal["dataset_sha256"])
    _,records=read_samples(source,out,{"training","calibration","evaluation"},with_labels=True)
    semseal=sealed(v51/"prediction_seal.json")
    e1_threshold=semseal["arms"]["E1-61"]["threshold"]
    result={}
    for name,arm in seal["arms"].items():
        sessions={}
        for sid,mark in arm["sessions"].items():
            rec=records[sid]
            file=out/"predictions"/f"{name}-{sid}.npz"
            check(file,mark["sha256"])
            with np.load(file,allow_pickle=False) as z:
                pred,conf=z["instance"],z["confidence"]
                truth=rec["instance"]
                r=match_instances(truth,pred,conf)
                r.update(anatomical_errors(rec,pred,conf,r,cfg["component_radius_mm"]))
                r.update(anatomy=rec["row"]["anatomy"], role=rec["row"]["role"], seconds=mark["seconds"])
                weak=[i["instance"] for i in rec["row"]["instances"] if not i["qualifies"]]
                if weak:
                    removed=np.isin(truth,weak)
                    r["sparse_subset"]={"points":int(removed.sum()),"references":weak,
                                        "assigned":int((removed&(pred>=0)).sum()),
                                        "matched_050":sum(x["reference"] in weak for x in r["matches"]["0.5"])}
                if "embedding" in z:
                    measured=rec["xyz"][:,0].astype(float)
                    embedding=z["embedding"].astype(float)
                    measured-=measured.mean()
                    embedding-=embedding.mean(0)
                    fit=np.outer(measured,measured@embedding)/max(measured@measured,1.e-12)
                    r["embedding_variation_linear_in_robot_X"]=ratio(np.sum(fit**2),np.sum(embedding**2))
                    lum=z["lumbar_probability"]>=arm["parameters"][1]
                    r["lumbar_rejected_by_foreground"]=int(((truth>=0)&~lum).sum())
                    r["sacrum_admitted_by_foreground"]=int(((truth==-2)&lum).sum())
                    r["offline_reference_centroid_diagnostic"]=oracle_centroids(embedding,truth,z["lumbar_probability"],arm["parameters"][1])
                for field in z.files:
                    if field.endswith("_indices"):
                        kind=field.removesuffix("_indices")
                        idx=z[field]
                        pp,pc=z[kind+"_instance"],z[kind+"_confidence"]
                        rerun=match_instances(truth[idx],pp,pc)
                        matched_baseline=match_instances(truth[idx],pred[idx],conf[idx])
                        stability=match_instances(pred[idx],pp,pc)
                        r.setdefault("robustness",{})[kind]={"retained":len(idx),"rerun_050":rerun["scores"]["0.5"],
                          "baseline_on_retained_050":matched_baseline["scores"]["0.5"],"stability":stability["scores"]["0.5"],
                          "merge_clusters":rerun["merge_clusters"],"split_instances":rerun["split_instances"]}
                if "semantic_probability" in z:
                    r["semantic_v51_five"]=semantic_score(rec,z["semantic_probability"],e1_threshold)
                    r["semantic_v51_four"]=semantic_score(rec,z["semantic_probability"],e1_threshold,historical=True)
            sessions[sid]=r
        result[name]={"sessions":sessions,"retrospective":aggregate({s:r for s,r in sessions.items() if r["role"]=="evaluation"})}
        print(name, result[name]["retrospective"],flush=True)
    frozen={}
    for name in ("R2-61","E1-61"):
        arm=semseal["arms"][name]
        for sid,rec in records.items():
            if rec["row"]["role"]!="evaluation":
                continue
            path=v51/"predictions"/f"{name}-{sid}.npz"
            check(path,arm["sessions"][sid]["sha256"])
            with np.load(path,allow_pickle=False) as z:
                p=z["probability"]
            frozen.setdefault(name,{})[sid]={"four":semantic_score(rec,p,arm["threshold"],historical=True)}
            if p.shape[1]==5:
                frozen[name][sid]["five"]=semantic_score(rec,p,arm["threshold"])
    # Preserve the exact historical semantic scores and regions for direct retention comparisons.
    original=sealed(v51/"evaluation.json")
    historical={}
    for key in ("R2-61","E1-61"):
        historical[key]=original["arms"][key]["pooled"]
    freeze(out/"evaluation.json",dict(calibration_selected=seal["calibration_selected_learned"],
           predictions_sha256=file_sha256(out/"prediction_seal.json"),arms=result,frozen_semantic=frozen,
           historical_semantic=historical,reference="qualified measured lumbar ownership and verified observed sacral cortex"))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v51","out"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    evaluate(a.source,a.v51,a.out)
