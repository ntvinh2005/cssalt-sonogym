"""Score sealed recovery predictions against fixed historical and revised references."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_v5_evaluate import across_anatomies, calibration, choose, clusters, region_evaluation
from .stage1_landmark_v5_model import CONFIG, build_graph, confusion, dataset, metrics
from .stage1_landmark_v51_model import radius_neighbors

NAMES=("TP","SAP","SP","Sacrum","Other")


def historical_predictions(p):
    return np.where(p==4,-1,p)


def posterior_groups(y,reference,predictions,xyz):
    count=cKDTree(xyz).query_ball_point(xyz,8,return_length=True,workers=1)
    support={}
    for lvl in (27,28):
        for side in (0,1):
            for c in (0,1):
                select=(reference==c)&(y["fused_level"]==lvl)&(y["fused_side"]==side)
                name=f"L{32-lvl}_{NAMES[c]}_{'LR'[side]}"
                m=select&(predictions==c)
                review=select&(y["fused_reviewed_part"]==c)&(y["fused_reviewed_side"]==side)
                support[name]={"labelled":int(select.sum()),"correct":int(m.sum()),
                               "reviewed_overlap":int(review.sum()),"reviewed_correct":int((review&m).sum())}
    for d,flag in (("sparse",count<=np.median(count)),("dense",count>np.median(count))):
        m=flag&(reference==1)
        support[f"SAP_{d}_8mm"]={"labelled":int(m.sum()),"correct":int((m&(predictions==1)).sum())}
    regions=y["fused_region"]
    sizes=np.bincount(regions[regions>=0])
    s=np.where(regions>=0,sizes[regions.clip(0)],0)
    subset=(reference==1)
    for name,tl in (("small",s<=20),("large",s>20)):
        use=subset&tl
        support[f"SAP_{name}_region"]={"labelled":int(use.sum()),"correct":int((use&(predictions==1)).sum())}
    return support


def matched_region_iou(xyz,reference,prediction,level,side,components,summary,cfg):
    minimum=cfg["minimum_region_vertices"]
    radius=cfg["region_radius_mm"]
    cut=cfg["region_match_iou"]
    for key,row in summary.items():
        code=int(key)
        truth_regions=[]
        for l,q in np.unique(np.column_stack((level,side))[reference==code],axis=0):
            ix=np.flatnonzero((reference==code)&(level==l)&(side==q))
            truth_regions.extend(clusters(xyz,ix,radius,minimum))
        predicted=[]
        for group in np.unique(components[(prediction==code)&(components>0)]):
            vertices=np.flatnonzero((components==group)&(reference>=0))
            if len(vertices)>=minimum:predicted.append(vertices)
        iou=np.zeros((len(truth_regions),len(predicted)),float)
        for i,a in enumerate(truth_regions):
            for j,b in enumerate(predicted):
                n=len(np.intersect1d(a,b,assume_unique=True))
                iou[i,j]=n/(len(a)+len(b)-n)
        ii,jj=linear_sum_assignment(-(iou>=cut).astype(float)-iou*.001)
        matched=iou[ii,jj]
        matched=matched[matched>=cut]
        if len(matched)!=row["matches"]:
            raise ValueError("Region IoU extension differs from the historical matching")
        row["matched_mean_iou"]=float(matched.mean()) if len(matched) else None


def neighborhoods(xyz,cfg):
    t=perf_counter()
    _,old=build_graph(xyz,cfg)
    legacy_seconds=perf_counter()-t
    t=perf_counter()
    ix,new,counts=radius_neighbors(xyz,cfg["edge_radii_mm"])
    new_seconds=perf_counter()-t
    result={}
    for j,r in enumerate(cfg["edge_radii_mm"]):
        old_max=np.where(old<=r,old,0.).max(1)
        new_max=np.where(np.isfinite(new[j]),new[j],0.).max(1)
        result[str(r)]={"candidate_points_p10_p50_p90":np.quantile(counts[:,j],[.1,.5,.9]).tolist(),
                        "legacy_sample_median":float(np.median((old<=r).sum(1))),
                        "radius_sample_median":float(np.median(np.isfinite(new[j]).sum(1))),
                        "median_max_distance_legacy_mm":float(np.median(old_max)),
                        "median_max_distance_radius_mm":float(np.median(new_max)),
                        "near_boundary_rate_legacy":float((old_max>=.8*r).mean()),
                        "near_boundary_rate_radius":float((new_max>=.8*r).mean()),
                        "sparse_only_self":int((counts[:,j]==1).sum()),
                        "median_sampled_octants":float(np.median((np.isfinite(new[j][:,1:9])|np.isfinite(new[j][:,9:])).sum(1))),
                        "legacy_graph_seconds":legacy_seconds,"radius_graph_seconds":new_seconds,
                        "sampled_radius_graph_bytes":int(sum(v.nbytes+d.nbytes for v,d in zip(ix,new)))}
    return result


def score(source,v5,out):
    for n in ("dataset","prediction_seal"):
        validate_seal(out/f"{n}.json")
    validate_seal(v5/"evaluation.json")
    truth=read_json(out/"dataset.json")
    history=read_json(v5/"evaluation.json")
    seal=read_json(out/"prediction_seal.json")
    v5cfg=read_json(CONFIG)
    _,_,data=dataset(source,v5,{"evaluation"},labels=False)
    saved={}
    radius={}
    (out/"regions").mkdir(exist_ok=True)
    eval_arrays={}
    for sid,r in data.items():
        path=out/"labels"/f"{sid}.npz"
        if file_sha256(path)!=truth["sessions"][sid]["labels_sha256"]:
            raise ValueError("Reference labels changed after prediction sealing")
        with np.load(path,allow_pickle=False) as z:
            eval_arrays[sid]={k:z[k] for k in z.files if k.startswith("fused_")}
        radius[sid]=neighborhoods(r["xyz"],v5cfg)

    for arm,meta in seal["arms"].items():
        per={}
        for sid,r in data.items():
            path=out/"predictions"/f"{arm}-{sid}.npz"
            if file_sha256(path)!=meta["sessions"][sid]["sha256"]:
                raise ValueError("Actor probabilities changed")
            with np.load(path,allow_pickle=False) as z:
                payload={k:z[k] for k in z.files}
            p=payload["probability"]
            k=p.shape[1]
            pred=choose(p,meta["threshold"])
            y=eval_arrays[sid]
            original=y["fused_original"]
            revised=np.where(y["fused_revised"]<k,y["fused_revised"],-1)
            original_pred=historical_predictions(pred)
            caps=y["fused_reviewed_part"]
            records={}
            for kind,labels,decisions,n in (
                ("historical_four",original,original_pred,4),
                ("historical_four_argmax",original,historical_predictions(p.argmax(1)),4),
                ("revised",revised,pred,k),
                ("revised_argmax",revised,p.argmax(1),k),
                ("historical_reviewed_caps",caps,pred,k),
                ("provisional",np.where(y["fused_quality"]==5,revised,-1),pred,k),
                ("reviewed_Other",np.where(y["fused_review_source"]>=0,revised,-1),pred,k),
            ):
                records[kind]=metrics(confusion(labels,decisions,n))
            region,cluster_id=region_evaluation(r["xyz"],original_pred,original,y["fused_level"],y["fused_side"],list(range(4)),v5cfg)
            revised_region,expanded_clusters=region_evaluation(r["xyz"],pred,revised,y["fused_level"],y["fused_side"],list(range(k)),v5cfg)
            matched_region_iou(r["xyz"],original,original_pred,y["fused_level"],y["fused_side"],cluster_id,region,v5cfg)
            matched_region_iou(r["xyz"],revised,pred,y["fused_level"],y["fused_side"],expanded_clusters,revised_region,v5cfg)
            np.save(out/"regions"/f"{arm}-{sid}.npy",expanded_clusters,allow_pickle=False)
            coarse_truth=y["fused_coarse"]
            coarse_decision=np.where(pred==3,0,np.where(pred>=0,1,-1))
            coarse={"end_to_end":metrics(confusion(coarse_truth,coarse_decision,2))}
            if "coarse_probability" in payload:
                oracle=payload["fine_probability"].argmax(1)
                fg=y["fused_fine"]
                coarse["before_fine"]=metrics(confusion(coarse_truth,payload["coarse_probability"].argmax(1),2))
                coarse["fine_with_oracle_lumbar_mask"]=metrics(confusion(fg,oracle,4))
                fine_final=np.where(pred==4,3,np.where(pred==3,-1,pred))
                coarse["fine_end_to_end"]=metrics(confusion(fg,fine_final,4))
            p_counts=np.bincount(pred+1,minlength=k+1)
            native_confusions={}
            for c in (1,2,3,7):
                keep=(y["fused_native"]==c)&(y["fused_proposal"]==4)
                native_confusions[str(c)]={"candidate_count":int(keep.sum()),"predicted_SAP":int(((pred==1)&keep).sum()),
                    "reviewed":int((keep&(y["fused_revised"]==4)).sum()),
                    "reviewed_predicted_SAP":int((keep&(y["fused_revised"]==4)&(pred==1)).sum())}
            robust={}
            for key in payload:
                if not key.endswith("_indices"):continue
                name=key.removesuffix("_indices")
                take=payload[key]
                q=payload[name]
                decision=choose(q,meta["threshold"])
                ref=original[take]
                robust[name]={"vertices":len(take),"agreement":float(np.mean(pred[take]==decision)),
                              "mean_probability_change":float(np.mean(np.abs(p[take]-q))),
                              "perturbed_historical":metrics(confusion(ref,historical_predictions(decision),4)),
                              "unperturbed_historical":metrics(confusion(ref,original_pred[take],4))}
            boundary=y["fused_quality"]==3
            unknown=y["fused_revised"]<0
            per[sid]={"anatomy":r["entry"]["anatomy"],"metrics":records,"regions_historical":region,"regions_revised":revised_region,
                      "coarse":coarse,"historical_right_and_density":posterior_groups(y,original,original_pred,r["xyz"]),
                      "SAP_vs_positively_transferred_Other":native_confusions,"predicted_distribution_unknown_first":p_counts.tolist(),
                      "confidence_revised":calibration(revised,p,v5cfg["confidence_bins"]),
                      "boundary_high_confidence":int((boundary&(p.max(1)>=.9)).sum()),"boundary_points":int(boundary.sum()),
                      "unknown_high_confidence":int((unknown&(p.max(1)>=.9)).sum()),"unknown_points":int(unknown.sum()),
                      "robustness":robust,"vertices":len(p),"seconds":meta["sessions"][sid]["seconds"]}
        saved[arm]={"sessions":per,"pooled":across_anatomies(per),"threshold":meta["threshold"]}
        print(arm,saved[arm]["pooled"]["historical_four"]["anatomy_macro"],
             saved[arm]["pooled"]["revised"]["anatomy_macro"],flush=True)
    p=out/"evaluation.json"
    write_json(p,{"arms":saved,"historical_V5_S1":history["arms"]["S1-61"]["pooled"],
                  "historical_V5_S2":history["arms"]["S2-61"]["pooled"],
                  "neighborhoods":radius,"calibration_selected":seal["selected_recovery_for_robustness"],
                  "prediction_seal_sha256":file_sha256(out/"prediction_seal.json")})
    write_seal(p)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v5","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    score(a.source,a.v5,a.out)
