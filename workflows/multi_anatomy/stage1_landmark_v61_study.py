"""Calibrate regional grouping, seal actor predictions, then score the V6 masks."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v51_experiment import frozen, forward
from .stage1_landmark_v51_train import CONFIG as V51_CONFIG
from .stage1_landmark_v5_model import CONFIG as V5_CONFIG
from .stage1_landmark_v6_data import check, fusion_membership, read_samples, sealed
from .stage1_landmark_v6_evaluate import aggregate, anatomical_errors
from .stage1_landmark_v6_grouping import calibration_key, match_instances, ratio
from .stage1_landmark_v6_infer import perturbed_views
from .stage1_landmark_v6_train import freeze
from .stage1_multilane_clouds import read_cloud
from .stage1_landmark_v61_audit import PROTOCOL, coverage, foreground, probabilities
from .stage1_landmark_v61_geometry import PARTS, assign_regions, decode, pair_features, pair_scores, point_labels, profile, propose


def semantic_forward(model, xyz):
    return forward(model,"E1",xyz,read_json(V51_CONFIG),read_json(V5_CONFIG),"cpu")[0]["probability"]


def models_and_seal(v51):
    import torch
    torch.set_num_threads(2)
    seal=sealed(v51/"prediction_seal.json")
    model,_=frozen(v51/"models/E1-61",v51,"cpu")
    return model,seal


def raw_sources(source,sid, rec):
    directory=source/"actor"/sid
    receipt=read_json(directory/"actor.json")
    raw=directory/"A_raw.npz"
    check(raw,receipt["files"]["A_raw.npz"])
    a,b=read_cloud(raw),read_cloud(directory/"A_fused.npz")
    assert np.array_equal(b["xyz_mm"],rec["xyz"])
    return {"map":fusion_membership(a,b,1.5),"frame":a["frame"],"lane":a["lane"]}


def region_ownership(reg,truth,cfg):
    owners=np.full(len(reg.vertices),-1,dtype=int)
    pure=owners.copy()
    audit=[]
    for q,idx in enumerate(reg.vertices):
        y=truth[idx]
        valid=y>=0
        n=int(valid.sum())
        ids,counts=np.unique(y[valid],return_counts=True)
        known=n+int(np.sum(y==-2))
        dominant=0.
        if len(counts):
            at=int(counts.argmax())
            dominant=ratio(int(counts[at]),known)
            if n>=cfg["proposal_owner_minimum_known"]:
                owners[q]=ids[at]
                if dominant>=cfg["pair_training_purity"]:
                    pure[q]=ids[at]
        audit.append({"part":int(reg.part[q]),"reliable_lumbar":n,"verified_sacrum":int(np.sum(y==-2)),
                      "unresolved":int(np.sum(y==-1)),"S1":int(np.sum(y==-3)),
                      "owner_counts":{str(k):int(c) for k,c in zip(ids,counts)},
                      "mixed":len(ids)>1,"dominant_fraction":dominant})
    return owners,pure,audit


def ownership_oracle(reg, truth, owners):
    output=np.full(len(truth),-1,dtype=np.int16)
    for idx,k in zip(reg.vertices,owners):
        output[idx]=k
    return match_instances(truth,output)


def proposal_audit(reg, truth, cfg):
    owners,pure,audit=region_ownership(reg,truth,cfg)
    by_part={}
    for p in PARTS:
        a=[v for v in audit if v["part"]==p]
        known=[v for v in a if v["reliable_lumbar"]>=cfg["proposal_owner_minimum_known"]]
        by_part[str(p)]={"proposals":len(a),"evaluable":len(known),"mixed":sum(v["mixed"] for v in known),
                         "purity_median":float(np.median([v["dominant_fraction"] for v in known])) if known else None}
    return {"coverage":coverage(reg.point_region>=0,truth),"proposals":len(audit),"part":by_part,
            "details":audit,"dominant_owner_oracle":ownership_oracle(reg,truth,owners),
            "perfect_pure_pair_association":ownership_oracle(reg,truth,pure)}


def data(source,v51,out,records,cfg,basis, model,seal):
    path=out/"fitting_semantics"
    path.mkdir(exist_ok=True)
    result={}
    for sid,r in records.items():
        if sid in seal["arms"]["E1-61"]["sessions"]:
            semantic=probabilities(v51,seal,"E1-61",sid)
        else:
            assert r["row"]["role"]=="training"
            semantic=semantic_forward(model,r["xyz"])
            np.save(path/f"{sid}.npy",semantic)
        mask=foreground(semantic,cfg)
        public=raw_sources(source,sid,r)
        dec=propose(r["xyz"],semantic,mask,cfg,basis,source=public)
        result[sid]=(r,semantic,mask,dec,pair_features(dec))
    return result


def pair_labels(reg, truth, feature,cfg):
    i,j,x,_=feature
    _,pure,_=region_ownership(reg,truth,cfg)
    valid=(pure[i]>=0)&(pure[j]>=0)&(x[:,0]<=45)&(x[:,3]<=100)
    positive=pure[i]==pure[j]
    return valid,positive,pure


def fitted_prior(fit,cfg):
    widths,offsets=defaultdict(list),defaultdict(list)
    all_width=[]
    for r,_,_,reg,f in fit.values():
        valid,pos,pure=pair_labels(reg,r["instance"],f,cfg)
        i,j,x,_=f
        a=np.minimum(reg.part[i],reg.part[j])
        b=np.maximum(reg.part[i],reg.part[j])
        vv=valid&pos
        for p,q in set(zip(a[vv],b[vv])):
            widths[f"{p}/{q}"].append(np.quantile(x[vv&(a==p)&(b==q),:3],.75,axis=0))
        if vv.any():
            all_width.append(np.quantile(x[vv,:3],.75,axis=0))
        for p in PARTS:
            residues=[reg.center[k,0]-np.median(reg.xyz[r["instance"]==pure[k],0])
                      for k in np.flatnonzero((pure>=0)&(reg.part==p))]
            if residues:
                offsets[str(p)].append(np.median(residues))
    return {"part_width":{k:np.median(v,axis=0).tolist() for k,v in widths.items()},
            "default_width":np.median(all_width,axis=0).tolist(),
            "offset":{k:float(np.median(v)) for k,v in offsets.items()}}


def fit_lr(fit,cfg):
    from sklearn.linear_model import LogisticRegression

    features,semantic,labels,weights=[],[],[],[]
    source_counts={}
    for sid,(r,_,_,reg,f) in fit.items():
        valid,positive,owner=pair_labels(reg,r["instance"],f,cfg)
        i,j,x,s=f
        ii,jj=i[valid],j[valid]
        yy=positive[valid]
        if not yy.any() or yy.all():
            continue
        lo,hi=np.minimum(owner[ii],owner[jj]),np.maximum(owner[ii],owner[jj])
        category=(reg.part[ii]!=reg.part[jj]).astype(int)+2*(x[valid,5]>4)+4*(x[valid,0]<=12)
        keys=np.column_stack((yy,lo,hi,category))
        _,inv,n=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
        w=1/n[inv]
        for y in (False,True):
            w[yy==y]/=2*w[yy==y].sum()
        source_counts[sid]={"positive":int(yy.sum()),"negative":int((~yy).sum()),
                            "weighted_positive":float(w[yy].sum()),"weighted_negative":float(w[~yy].sum())}
        features.append(x[valid])
        semantic.append(s[valid])
        labels.append(yy)
        weights.append(w)
    if len(source_counts)<cfg["fit_minimum_anatomies_for_L1"]:
        return {},source_counts
    y,w=np.concatenate(labels),np.concatenate(weights)
    w=w/w.mean()
    g,s=np.concatenate(features),np.concatenate(semantic)
    output={}
    for name,use_semantic in (("L1-geometry",False),("L1",True)):
        x=np.column_stack((g,s)) if use_semantic else g
        mu=np.average(x,axis=0,weights=w)
        sigma=np.sqrt(np.average((x-mu)**2,axis=0,weights=w)).clip(1.e-5)
        model=LogisticRegression(C=1.0,max_iter=400,random_state=cfg["seed"]).fit((x-mu)/sigma,y,sample_weight=w)
        output[name]={"semantic":use_semantic,"mean":mu.tolist(),"scale":sigma.tolist(),
                      "coefficients":model.coef_[0].tolist(),"intercept":float(model.intercept_[0])}
    return output,source_counts


def evaluate_pairs(reg,truth,feature,prior,cfg,lr=None):
    valid,pos,_=pair_labels(reg,truth,feature,cfg)
    i,j,x,_=feature
    pred=pair_scores(reg,feature,prior,lr)[i,j]
    result={}
    for name,group in (("all",valid),("close",valid&(x[:,5]<4)),
                       ("same_part",valid&(reg.part[i]==reg.part[j])),
                       ("disconnected_TP_SP",valid&(np.minimum(reg.part[i],reg.part[j])==0)&
                        (np.maximum(reg.part[i],reg.part[j])==2)&(x[:,5]>4)),
                       ("separated_TP",valid&(reg.part[i]==0)&(reg.part[j]==0)&(x[:,1]>15))):
        yes=pos[group]
        prob=(pred[group]+1)/2
        predicted=prob>=.5
        tp=int(np.sum(predicted&yes))
        result[name]={"pairs":len(yes),"positive":int(yes.sum()),"predicted_positive":int(predicted.sum()),"tp":tp,
                      "precision":ratio(tp,predicted.sum()),"recall":ratio(tp,yes.sum()),
                      "F1":ratio(2*tp,predicted.sum()+yes.sum()),
                      "brier":float(np.mean((prob-yes)**2)) if lr is not None and len(yes) else None}
    return result


def choose_config(cal,prior,cfg,arm,lr=None):
    r,p,mask,reg,feature=cal
    x=("smooth","prominence","search","veto","margin")
    grid=product(cfg["profile_smoothing_mm"],cfg["profile_prominence"],cfg["longitudinal_search_mm"],
                 cfg["geometry_veto"] if arm!="G1" else cfg["geometry_veto"][:1],cfg["confidence_margin"])
    trials=[]
    for values in grid:
        pars=dict(zip(x,values))
        d=decode(reg,feature,p,mask,prior,pars,cfg,arm,lr)
        scores=match_instances(r["instance"],d["instance"],d["confidence"])
        trials.append({"parameters":pars,"metrics":scores,"peaks":len(d["peaks"]),"corrections":d["changes"],
                       "refinement_points":int(d["refined"].sum())})
    best=max(trials,key=lambda q:calibration_key(q["metrics"]))
    return {"chosen":best,"trials":trials}


def calibrate(source,v51,v6,out):
    cfg=read_json(PROTOCOL)
    base=sealed(out/"baseline.json")
    check(PROTOCOL,base["protocol_sha256"])
    basis=np.array(base["orientation"]["basis"])
    d,rows=read_samples(source,v6,{"training","calibration"},with_labels=True)
    model,semseal=models_and_seal(v51)
    local=data(source,v51,out,rows,cfg,basis,model,semseal)
    fit={key:row for key,row in local.items() if row[0]["row"]["role"]=="training"}
    prior=fitted_prior(fit,cfg)
    cal=local["s1365"]
    settings={}
    for name in ("G1","G2","G3"):
        settings[name]=choose_config(cal,prior,cfg,name)
        q=settings[name]["chosen"]
        print("calibration",name,q["parameters"],q["metrics"]["scores"]["0.5"],flush=True)
    proposals={}
    for sid,(r,p,m,reg,f) in local.items():
        unsplit=propose(r["xyz"],p,m,cfg,basis,split=False)
        proposals[sid]={"foreground":coverage(m,r["instance"]),
                       "split":proposal_audit(reg,r["instance"],cfg),
                       "unsplit":proposal_audit(unsplit,r["instance"],cfg)}
    ceiling=proposals["s1365"]["split"]["dominant_owner_oracle"]["scores"]["0.5"]["matches"]
    promising=any(k["chosen"]["metrics"]["scores"]["0.5"]["matches"]>=cfg["operational_calibration_minimum_strict_matches"]
                  and k["chosen"]["metrics"]["merge_clusters"]<=2 for n,k in settings.items() if n in ("G2","G3"))
    lr,pair_counts=({}, {})
    if not promising and ceiling>=cfg["proposal_pilot_ceiling"]:
        lr,pair_counts=fit_lr(fit,cfg)
        for name,weights in lr.items():
            settings[name]=choose_config(cal,prior,cfg,"L1",weights)
            q=settings[name]["chosen"]
            print("calibration",name,q["parameters"],q["metrics"]["scores"]["0.5"],flush=True)
    receipt={"settings":settings,"basis":basis.tolist(),"geometry_prior":prior,"conditional_lr":lr,"fitting_pairs":pair_counts,
              "gate":{"operational_minimum_strict":cfg["operational_calibration_minimum_strict_matches"],
                         "proposal_oracle_ceiling":ceiling,"geometric_criterion_met":promising,
                         "L1_trained":bool(lr),"reason":"geometric error and sufficient oracle headroom" if lr else
                         ("geometric criterion met" if promising else "insufficient proposal ceiling or admissible fitting anatomies")},
              "selected_geometry":max(("G1","G2","G3"),key=lambda k:calibration_key(settings[k]["chosen"]["metrics"])),
              "selected_learned":max(lr,key=lambda k:calibration_key(settings[k]["chosen"]["metrics"])) if lr else None,
              "protocol_sha256":file_sha256(PROTOCOL),"v6_dataset_sha256":file_sha256(v6/"dataset.json"),
              "v51_semantic_sha256":file_sha256(v51/"prediction_seal.json"),"baseline_sha256":file_sha256(out/"baseline.json")}
    for n in settings:
        settings[n]["operational_pass"]=settings[n]["chosen"]["metrics"]["scores"]["0.5"]["matches"]>=cfg["operational_calibration_minimum_strict_matches"]
    freeze(out/"fitting_proposals.json",proposals)
    freeze(out/"calibration.json",receipt)


def geometry_for_arm(rec,sem,mask,meta,cfg,arm,reg,feature):
    return decode(reg,feature,sem,mask,meta["geometry_prior"],meta["settings"][arm]["chosen"]["parameters"],
                  cfg,"L1" if arm.startswith("L1") else arm,meta["conditional_lr"].get(arm))


def proposal_metadata(r,reg):
    return [{"id":i,"vertices":len(idx),"part":int(reg.part[i]),"semantics":reg.probability[i].tolist(),
             "center":r["xyz"][idx].mean(0).tolist(),"interval":[reg.lower[i].tolist(),reg.upper[i].tolist()],
             "covariance":reg.covariance[i].tolist(),"principal_direction":reg.direction[i].tolist(),
             "confidence_quantiles":reg.quality_quantiles[i].tolist(),"frames":int(reg.frames[i]),"lanes":int(reg.lanes[i]),
             "points_per_bbox_mm3":float(len(idx)/np.prod((reg.upper[i]-reg.lower[i]).clip(1.5))),
             "parent":int(reg.parent[i])} for i,idx in enumerate(reg.vertices)]


def review_data(reg,x,origin):
    affinity=x["affinity"]
    labels=x["regions"]
    n=len(reg.center)
    positive,negative=[],[]
    for i in range(n):
        if labels[i]<0:
            continue
        same=np.flatnonzero((labels==labels[i])&(np.arange(n)!=i))
        different=np.flatnonzero((labels>=0)&(labels!=labels[i])&(np.abs(reg.center[:,0]-reg.center[i,0])<=24))
        if len(same):
            j=int(same[affinity[i,same].argmax()])
            if affinity[i,j]>0:
                positive.append((i,j,float(affinity[i,j])))
        if len(different):
            j=int(different[affinity[i,different].argmin()])
            if affinity[i,j]<-.35:
                negative.append((i,j,float(affinity[i,j])))
    alternatives=[]
    for i,row in enumerate(x["rank"]):
        idx=np.flatnonzero(np.isfinite(row))
        ranked=idx[np.argsort(-row[idx])[:3]]
        alternatives.append({"initial":int(x["initial"][i]),"final":int(labels[i]),
            "alternatives":[[int(j),round(float(row[j]),3)] for j in ranked],
            "reason":("outside available longitudinal range or pair veto" if not len(idx) else
                      "competing scores or insufficient support" if labels[i]<0 else
                      "split or merge correction" if labels[i]!=x["initial"][i] else "sufficient association margin")})
    return {"profile":x["profile"].round(4).tolist(),"longitudinal_mm":x["bins"].round(3).tolist(),
            "profile_peaks_mm":x["peaks"].round(3).tolist(),"positive_edges":positive,"negative_edges":negative,
            "alternatives":alternatives,"changes":x["changes"],"refined":int(x["refined"].sum()),
            "origin_robot_mm":origin.tolist()}


def infer(source,v51,v6,out):
    cfg=read_json(PROTOCOL)
    meta=sealed(out/"calibration.json")
    check(v6/"dataset.json",meta["v6_dataset_sha256"])
    check(v51/"prediction_seal.json",meta["v51_semantic_sha256"])
    check(PROTOCOL,meta["protocol_sha256"])
    model,semseal=models_and_seal(v51)
    basis=np.array(meta["basis"])
    _,records=read_samples(source,v6,{"training","calibration","evaluation"},with_labels=False)
    keep={s:r for s,r in records.items() if r["row"]["role"]!="training" or s=="s0010"}
    one=out/"actor"
    one.mkdir(exist_ok=True)
    results={}
    chosen={meta["selected_geometry"],meta["selected_learned"]}-{None}
    for sid,r in keep.items():
        xyz=r["xyz"]
        start=perf_counter()
        sem=probabilities(v51,semseal,"E1-61",sid)
        r2=probabilities(v51,semseal,"R2-61",sid)
        public=raw_sources(source,sid,r)
        mask=foreground(sem,cfg)
        reg=propose(xyz,sem,mask,cfg,basis,source=public)
        f=pair_features(reg)
        work={"region":reg.point_region,"E1":sem,"R2":r2,"foreground":mask}
        annotations={"regions":proposal_metadata(r,reg),"arms":{}}
        origin=xyz.mean(0,dtype=float)
        for arm in meta["settings"]:
            d=geometry_for_arm(r,sem,mask,meta,cfg,arm,reg,f)
            work[arm]=d["instance"]
            work[arm+"_confidence"]=d["confidence"]
            work[arm+"_refined"]=d["refined"]
            work[arm+"_region_initial"]=d["initial"]
            work[arm+"_region_final"]=d["regions"]
            annotations["arms"][arm]=review_data(reg,d,origin)
        if r["row"]["role"]=="evaluation":
            pert=perturbed_views(xyz,r["lane"],sem,cfg["seed"])
            rot=Rotation.from_euler("xyz",[10,-12,15],degrees=True).as_matrix()
            for name,(coords,ix) in pert.items():
                transform=basis@rot.T if name=="rotation" else basis
                aligned=((coords-coords.mean(0,dtype=float))@transform.T@basis).astype(np.float32)
                soft=semantic_forward(model,aligned)
                fg=foreground(soft,cfg)
                inverse=np.full(len(xyz),-1)
                inverse[ix]=np.arange(len(ix))
                back=inverse[public["map"]]
                keep_raw=back>=0
                selected={"map":back[keep_raw],"frame":public["frame"][keep_raw],"lane":public["lane"][keep_raw]}
                regional=propose(coords,soft,fg,cfg,transform,source=selected)
                ff=pair_features(regional)
                work[f"{name}__indices"]=ix
                for arm in sorted(chosen):
                    dd=geometry_for_arm(r,soft,fg,meta,cfg,arm,regional,ff)
                    work[f"{name}__{arm}"]=dd["instance"]
        arrays=one/f"{sid}.npz"
        story=one/f"{sid}_regions.json"
        np.savez_compressed(arrays,**work)
        freeze(story,annotations)
        results[sid]={"arrays_sha256":file_sha256(arrays),"regions_sha256":file_sha256(story),
                      "seconds":perf_counter()-start,"cloud_sha256":r["row"]["cloud_sha256"]}
        print("sealed",sid,"proposals",len(reg.vertices),{k:len(np.unique(v[v>=0])) for k,v in work.items() if k in meta["settings"]},flush=True)
    freeze(out/"prediction_seal.json",{"sessions":results,"calibration_sha256":file_sha256(out/"calibration.json"),
           "protocol_sha256":file_sha256(PROTOCOL),"actor_input":"measured XYZ, verified public axes, raw frame/lane provenance and frozen E1/R2"})


def raw_profile_control(reg,mask,cfg,meta):
    pars=meta["settings"]["G1"]["chosen"]["parameters"]
    bins,_,_=profile(reg,pars,cfg)
    if not len(bins):
        return np.full(len(mask),-1),np.zeros(len(mask))
    index=np.argmin(np.abs(reg.xyz[mask,0,None]-bins),axis=1)
    sigma=pars["smooth"]/cfg["profile_bin_mm"]
    density=gaussian_filter1d(np.bincount(index,minlength=len(bins)).astype(float),sigma)
    peaks=find_peaks(density,distance=cfg["profile_peak_separation_mm"]/cfg["profile_bin_mm"],
                     prominence=pars["prominence"]*density.max())[0]
    labels,confidence,_=assign_regions(reg,bins[peaks],None,meta["geometry_prior"],pars,"G1")
    return point_labels(reg,labels,confidence,mask,cfg["minimum_instance_vertices"])[:2]


def score(source,v51,v6,out):
    cfg=read_json(PROTOCOL)
    meta=sealed(out/"calibration.json")
    seal=sealed(out/"prediction_seal.json")
    check(out/"calibration.json",seal["calibration_sha256"])
    check(v6/"dataset.json",meta["v6_dataset_sha256"])
    check(PROTOCOL,meta["protocol_sha256"])
    base=sealed(out/"baseline.json")
    _,records=read_samples(source,v6,{"training","calibration","evaluation"},with_labels=True)
    basis=np.array(meta["basis"])
    semseal=sealed(v51/"prediction_seal.json")
    results={}
    proposals={}
    retained={}
    for sid,row in seal["sessions"].items():
        r=records[sid]
        xyz,truth=r["xyz"],r["instance"]
        file=out/"actor"/f"{sid}.npz"
        check(file,row["arrays_sha256"])
        note=out/"actor"/f"{sid}_regions.json"
        check(note,row["regions_sha256"])
        with np.load(file,allow_pickle=False) as z:
            sem,mask=z["E1"],z["foreground"]
            retained[sid]={
                name:bool(np.array_equal(z[short],probabilities(v51,semseal,name,sid)))
                for name,short in (("E1-61","E1"),("R2-61","R2"))
            }
            assert all(retained[sid].values())
            reg=propose(xyz,sem,mask,cfg,basis)
            np.testing.assert_array_equal(z["region"],reg.point_region)
            raw=propose(xyz,sem,mask,cfg,basis,split=False)
            oracle_fg=truth>=0
            # Keep the actor proposals fixed for one foreground intervention. In a second
            # intervention the oracle changes the available measured vertices at proposal time.
            owner,_,_=region_ownership(reg,truth,cfg)
            fixed=reg.point_region.copy()
            fixed_owner=np.where(fixed>=0,np.r_[-1,owner][fixed+1],-1)
            ideal_parent=np.where(oracle_fg,fixed_owner,-1)
            oracle_reg=propose(xyz,sem,oracle_fg,cfg,basis)
            diag=proposal_audit(reg,truth,cfg)
            geom=meta["selected_geometry"]
            dd=geometry_for_arm(r,sem,oracle_fg,meta,cfg,geom,oracle_reg,pair_features(oracle_reg))
            unsplit=geometry_for_arm(r,sem,mask,meta,cfg,geom,raw,pair_features(raw))
            unchanged=np.where(oracle_fg,z[geom],-1)
            proposals[sid]={"foreground":coverage(mask,truth),"split":diag,
                "unsplit":proposal_audit(raw,truth,cfg),"fixed_actor_proposals_perfect_foreground":match_instances(truth,ideal_parent),
                "perfect_foreground_actual_assignment_fixed":match_instances(truth,unchanged),
                "perfect_foreground_regroup":match_instances(truth,dd["instance"],dd["confidence"]),
                "actual_grouping_unsplit_proposals":match_instances(truth,unsplit["instance"],unsplit["confidence"])}
            ddensity,cdensity=raw_profile_control(reg,mask,cfg,meta)
            density=match_instances(truth,ddensity,cdensity)
            density.update(anatomical_errors(r,ddensity,cdensity,density,cfg["region_radius_mm"]))
            density.update(anatomy=r["row"]["anatomy"],role=r["row"]["role"])
            results.setdefault("G1-raw-density",{})[sid]=density
            ff=pair_features(reg)
            for arm in meta["settings"]:
                estimate,confidence=z[arm],z[arm+"_confidence"]
                match=match_instances(truth,estimate,confidence)
                match.update(anatomical_errors(r,estimate,confidence,match,cfg["region_radius_mm"]))
                match.update(anatomy=r["row"]["anatomy"],role=r["row"]["role"])
                if arm!="G1":
                    match["pair_classification"]=evaluate_pairs(reg,truth,ff,meta["geometry_prior"],cfg,meta["conditional_lr"].get(arm))
                if arm in ("G3","L1","L1-geometry"):
                    before=z[arm+"_region_initial"]
                    early=np.full(len(xyz),-1,dtype=int)
                    group_size=np.bincount(before[before>=0],weights=reg.size[before>=0])
                    accepted=(before>=0)&(np.r_[0.,group_size][before+1]>=cfg["minimum_instance_vertices"])
                    for i in np.flatnonzero(accepted):
                        early[reg.vertices[i]]=before[i]
                    match["initial_grouping"]=match_instances(truth,early)
                    match["refined_points"]=int(z[arm+"_refined"].sum())
                    regular=z[arm+"_refined"]
                    match["after_correction_before_refinement"]=match_instances(truth,np.where(regular,-1,estimate))
                for key in z.files:
                    fields=key.split("__")
                    if len(fields)==2 and fields[1]==arm:
                        ii=z[fields[0]+"__indices"]
                        prediction=z[key]
                        match.setdefault("robustness",{})[fields[0]]={
                            "retained":len(ii),"reference":match_instances(truth[ii],prediction)["scores"]["0.5"],
                            "matched_base":match_instances(truth[ii],estimate[ii])["scores"]["0.5"],
                            "stability":match_instances(estimate[ii],prediction)["scores"]["0.5"]}
                results.setdefault(arm,{})[sid]=match
    # The archived public-input arrays are used for principal comparisons. Check the
    # actual frozen checkpoints also reproduce the calibration outputs on CPU.
    from torch import set_num_threads
    set_num_threads(2)
    replay={}
    for name in ("E1-61","R2-61"):
        network,checkpoint=frozen(v51/"models"/name,v51,"cpu")
        p=forward(network,checkpoint["arm"],records["s1365"]["xyz"],read_json(V51_CONFIG),read_json(V5_CONFIG),"cpu")[0]["probability"]
        old=probabilities(v51,semseal,name,"s1365")
        replay[name]={"same_argmax":int(np.sum(p.argmax(1)==old.argmax(1))),"vertices":len(p),
                      "max_absolute_probability_delta":float(np.max(np.abs(p-old)))}
    comparative={**base["arms"],**results}
    m={k:{"sessions":v,"retrospective":aggregate({s:r for s,r in v.items() if r["role"]=="evaluation"})}
       for k,v in comparative.items()}
    freeze(out/"proposal_evaluation.json",proposals)
    freeze(out/"evaluation.json",{"arms":m,"semantic_preserved_exact":retained,
           "calibration_semantic_checkpoint_replay":replay,"geometry_selected":meta["selected_geometry"],"learned_selected":meta["selected_learned"],
           "predictions_sha256":file_sha256(out/"prediction_seal.json"),
           "proposal_evaluation_sha256":file_sha256(out/"proposal_evaluation.json")})
    for k,v in m.items():
        rr=v["retrospective"]["0.5"]
        print(k,rr["matches"],rr["macro"]["PQ"],flush=True)


def diagnose_peaks(source,v51,v6,out):
    """Intervene on the seed positions in the evaluator with fixed actor proposals."""
    cfg=read_json(PROTOCOL)
    meta=sealed(out/"calibration.json")
    ps=sealed(out/"prediction_seal.json")
    check(out/"calibration.json",ps["calibration_sha256"])
    check(v6/"dataset.json",meta["v6_dataset_sha256"])
    check(v51/"prediction_seal.json",meta["v51_semantic_sha256"])
    _,rows=read_samples(source,v6,{"training","calibration","evaluation"},with_labels=True)
    basis=np.array(meta["basis"])
    prior=meta["geometry_prior"]
    pars=meta["settings"]["G2"]["chosen"]["parameters"]
    report={}
    for sid,row in ps["sessions"].items():
        r=rows[sid]
        y=r["instance"]
        file=out/"actor"/f"{sid}.npz"
        check(file,row["arrays_sha256"])
        with np.load(file,allow_pickle=False) as z:
            probabilities,fg=z["E1"],z["foreground"]
            reg=propose(r["xyz"],probabilities,fg,cfg,basis)
            np.testing.assert_array_equal(z["region"],reg.point_region)
            _,_,actor_seeds=profile(reg,pars,cfg)
            affinity=pair_scores(reg,pair_features(reg),prior)
            known=np.unique(y[y>=0])
            verified=np.array([np.median(reg.xyz[y==k,0]) for k in known])
            label,conf,_=assign_regions(reg,verified,affinity,prior,pars,"G2")
            prediction,c,_=point_labels(reg,label,conf,fg,cfg["minimum_instance_vertices"])
            current=match_instances(y,z["G2"],z["G2_confidence"])
            result=match_instances(y,prediction,c)
            verified_only=match_instances(y,np.where(y>=0,prediction,-1))
            nearest=np.min(np.abs(verified[:,None]-actor_seeds),axis=1).tolist() if len(actor_seeds) else []
            report[sid]={"reference_median_locations_mm":verified.tolist(),"actual_peak_locations_mm":actor_seeds.tolist(),
                         "reference_to_nearest_peak_mm":nearest,"actor":current,"oracle_peaks_same_actor_proposals":result,
                         "oracle_peaks_and_perfect_membership_filter":verified_only}
            print(sid, current["scores"]["0.5"]["matches"], result["scores"]["0.5"]["matches"],flush=True)
    freeze(out/"peak_diagnostic.json",{"sessions":report,"calibration_sha256":file_sha256(out/"calibration.json"),
           "prediction_seal_sha256":file_sha256(out/"prediction_seal.json"),
           "scope":"evaluator only; only the peak positions are replaced by known measured-owner medians"})

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","v51","v6","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("stage",choices=("calibrate","infer","score","peak-diagnostic"))
    a=parser.parse_args()
    {"calibrate":calibrate,"infer":infer,"score":score,"peak-diagnostic":diagnose_peaks}[a.stage](
        a.source,a.v51,a.v6,a.out)
