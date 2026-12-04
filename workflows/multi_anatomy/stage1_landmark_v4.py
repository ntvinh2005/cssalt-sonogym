"""Calibrate geometric laterality and test the prerequisites for V4 counting."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax
from scipy.spatial.transform import Rotation

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_model_b import evaluation_summary
from .stage1_landmark_v2 import evidence, evaluate_scored
from .stage1_landmark_v2_data import PROTOCOL as V2_CONFIG, SIDES, identity, public_cloud
from .stage1_landmark_v2_model import LandmarkV2, neighborhood_features
from .stage1_landmark_v3_inputs import evaluator_session, frozen_inputs, held_evidence
from .stage1_landmark_v3_oracle import distinct, log_probability, pool_bounds
from .stage1_landmark_v4_audit import CODES, EXPERIMENT, fixed_basis
from .stage1_landmark_v4_geometry import analyze, local_frame, part_regions, relative_side, sequence_hypotheses

KEYS=("part","level","side")


def frozen_evidence(v1,v2,audit,predictions,roles):
    import torch

    cfg=read_json(V2_CONFIG)
    frozen=read_json(v2/"models/V2-C/frozen.json")
    if file_sha256(V2_CONFIG)!=frozen["protocol_sha256"]:
        raise ValueError("V2 feature configuration changed")
    model=LandmarkV2("V2-C",audit["landmarks"],cfg)
    model.load_state_dict(torch.load(v2/"models/V2-C/checkpoint.pt",weights_only=True,map_location="cpu"))
    model.eval()
    for session,entry in audit["sessions"].items():
        if entry["source_role"] not in roles:
            continue
        cloud,xyz,home=public_cloud(v1,entry,session)
        if entry["source_role"]=="evaluation":
            dense=held_evidence(v2,predictions,session)
        else:
            with torch.inference_mode():
                features=torch.from_numpy(neighborhood_features(xyz,cfg["radii_mm"]))
                _,p,factors=evidence(xyz,model(features,torch.from_numpy(xyz)),audit["landmarks"],cfg)
            dense={"landmark":p,**factors}
        yield session,cloud,dense


def side_metrics(truth,pred):
    known=truth>=0
    matrix=np.zeros((3,4),int)
    np.add.at(matrix,(truth[known],np.where(pred[known]>=0,pred[known],3)),1)
    row=matrix.sum(1)
    total=int(row.sum())
    known_recall=np.diag(matrix[:,:3])[row>0]/row[row>0]
    return {"labelled":total,"decisions":int(matrix[:,:3].sum()),"correct":int(np.trace(matrix[:,:3])),
            "unknown":int(matrix[:,3].sum()),"balanced_accuracy_with_unknown_as_miss":float(np.mean(known_recall)) if total else None,
            "confusion_L_R_M_UNKNOWN":matrix.tolist(),
            "per_side":{key:{"true":int(row[i]),"precision":float(matrix[i,i]/matrix[:,i].sum()) if matrix[:,i].sum() else None,
                             "recall":float(matrix[i,i]/row[i]) if row[i] else None} for i,key in enumerate(SIDES)}}


def anchor_score(anchor, ray):
    verified=ray[anchor] if len(anchor) else np.empty(0,int)
    known=verified>=0
    sacrum=int((verified==CODES["sacrum"]).sum())
    denom=int(known.sum())
    total=int((ray==CODES["sacrum"]).sum())
    return {"points":len(anchor),"verified":denom,"sacral_hits":sacrum,"sacral_points_in_cloud":total,
            "precision":sacrum/denom if denom else None,"recall":sacrum/total if total else None,
            "verified_fraction":denom/len(anchor) if len(anchor) else 0.,
            "label_counts":{str(k):int(v) for k,v in zip(*np.unique(verified[known],return_counts=True))}}


def count_result(geometry, cfg, enabled):
    result=sequence_hypotheses(geometry,cfg)
    result["absolute_accepted"]=bool(enabled and result["counting_candidate"])
    if not enabled:
        result["reasons"].append("calibration did not validate the sacrum-to-consecutive-lumbar sequence")
    result["absolute_labels"]={str(a["vertex"]):a["if_consecutive"] for a in result["tentative"]} if result["absolute_accepted"] else {}
    return result


def new_calls(cloud,xyz,dense,names,side,side_prob,cfg):
    tree=cKDTree(xyz)
    result={}
    combined=[]
    for j,name in enumerate(names):
        part,level,want=identity(name)
        p=dense["landmark"][:,j]
        changed=log_probability(p).copy()
        changed[:-1]+=log_probability(side_prob[:,want])-log_probability(dense["side"][:,want])
        norm=softmax(changed)
        combined.append(norm)
        ix=int(norm[:-1].argmax())
        seen=float(norm[tree.query_ball_point(xyz[ix],cfg["geometry_confidence_radius_mm"])].sum())
        gate_part=int(dense["part"][ix].argmax())==part
        gate_level=dense["level"][ix,level]-dense["level"][ix,1-level]>=cfg["historical_level_margin"]
        gate_side=bool(side[ix]==want)
        failed=[tag for tag,ok in (("part",gate_part),("historical level",gate_level),("geometric laterality",gate_side)) if not ok]
        result[name]={"top_index":ix,"confidence":seen,"none":float(norm[-1]),"anatomical_gate":not failed,
                      "gate_failures":failed,"factors":{"part":dense["part"][ix].tolist(),"level":dense["level"][ix].tolist(),
                      "side":side_prob[ix].tolist()},"observations":int(cloud["observations"][ix]),"frames":int(cloud["frames"][ix]),
                      "lanes":int(cloud["lanes"][ix]),"frame":int(cloud["frame"][ix]),"lane":int(cloud["lane"][ix]),
                      "pixel_row":int(cloud["pixel_row"][ix]),"pixel_col":int(cloud["pixel_col"][ix]),
                      "xyz_base_mm":xyz[ix].tolist()}
    return result,np.stack(combined,axis=1)


def accept(call,threshold):
    return bool(call["anatomical_gate"] and call["confidence"]>=threshold and call["confidence"]>call["none"])


def score(name,obs,cloud,labels,ray,valid,call,p):
    side=identity(name)[2]
    opposite=obs.get(name[:-1]+("R" if side==0 else "L")) if side<2 else None
    return evaluate_scored(obs[name],opposite,valid[name],ray,labels,call,cloud["xyz_mm"],p,p is not None)


def setup(v1,v2,out):
    validate_seal(out/"observability.json")
    audit,previous=frozen_inputs(v1,v2)
    archive=read_json(out/"observability.json")
    if archive["orientation_sha256"]!=file_sha256(EXPERIMENT/"orientation.json") or set(archive["sessions"])!=set(audit["sessions"]):
        raise ValueError("Orientation declaration or cohort changed after audit")
    return audit,previous,read_json(EXPERIMENT/"protocol.json"),fixed_basis(read_json(EXPERIMENT/"orientation.json"))


def calibrate(v1,v2,prior,out):
    audit,prev,cfg,basis=setup(v1,v2,out)
    names=audit["landmarks"]
    cases=list(frozen_evidence(v1,v2,audit,prev,{"calibration"}))
    if len(cases)!=1 or cases[0][0]!="s1365":
        raise ValueError("Expected the original calibration partition")
    session,cloud,dense=cases[0]
    obs,_,labels,ray,valid,strict=evaluator_session(v1,prior,audit,session)
    geom,points,anchor=analyze(cloud["xyz_mm"],dense["part"],cloud["frame"],cloud["lane"],basis,cfg)
    candidates=[]
    for margin in cfg["side_margin_options_mm"]:
        classified,prob,_,_=relative_side(points,geom["midline"],margin,cfg["midline_padding_mm"])
        stats=side_metrics(labels[:,2],classified)
        candidates.append({"margin":margin,"metrics":stats})
    margin=max(candidates,key=lambda c:((c["metrics"]["decisions"]/max(1,c["metrics"]["labelled"]))>=
                  cfg["side_minimum_calibration_coverage"],c["metrics"]["balanced_accuracy_with_unknown_as_miss"] or 0.,
                  c["metrics"]["correct"],c["margin"]))["margin"]
    side,prob,_,_=relative_side(points,geom["midline"],margin,cfg["midline_padding_mm"])
    calls,combined=new_calls(cloud,cloud["xyz_mm"],dense,names,side,prob,cfg)
    outcomes={name:score(name,obs,cloud,labels,ray,valid,{**calls[name],"accepted":False},combined[:,i])
              for i,name in enumerate(names)}
    total=sum(x["oracle_observability"]=="OBSERVED_SUPPORTED" for x in outcomes.values())
    grid=[]
    for cut in np.linspace(0,1,round(1/cfg["localization_threshold_stride"])+1):
        survivors=[name for name in names if accept(calls[name],cut) and outcomes[name]["ref_available"]]
        hit=sum(outcomes[name].get("top_point_within_5mm",False) for name in survivors)
        grid.append({"threshold":float(cut),"reviewed_accepts":len(survivors),"hits":hit,"supported":total,
                     "f1":2*hit/max(1,len(survivors)+total),"precision":hit/max(1,len(survivors))})
    choice=max(grid,key=lambda row:(row["f1"],row["precision"],row["threshold"]))
    anchor_eval=anchor_score(anchor,ray)
    anchor_good=(anchor_eval["precision"] is not None and anchor_eval["precision"]>=cfg["anchor_min_calibration_precision"]
                 and (anchor_eval["recall"] or 0.)>=cfg["anchor_min_calibration_recall"]
                 and anchor_eval["verified_fraction"]>=cfg["anchor_min_verified_fraction"])
    chain=sequence_hypotheses(geom,cfg)
    strict_chain=(len(chain["tentative"])==2 and
                  all(row["vertex"] in strict[f"{row['if_consecutive']}_SP"] for row in chain["tentative"]))
    enabled=bool(anchor_good and chain["counting_candidate"] and strict_chain)
    path=out/"calibration.json"
    state={"session":session,"roles":audit["partition"],"protocol_sha256":file_sha256(EXPERIMENT/"protocol.json"),
           "orientation_sha256":file_sha256(EXPERIMENT/"orientation.json"),"observability_sha256":file_sha256(out/"observability.json"),
           "side_margin_trials":candidates,"side_margin_mm":margin,"threshold_trials":grid,"operating_point":choice,
           "anchor":{"calibration":anchor_eval,"passes":anchor_good},
           "sequence":{"calibration":chain,"two_strict_SP_localizations":strict_chain,"absolute_enabled":enabled},
           "per_landmark":outcomes}
    write_json(path,state)
    write_seal(path)
    print("V4-S calibration",choice,"side margin",margin,flush=True)
    print("Anchor calibration",anchor_eval,"count",state["sequence"],flush=True)


def robust_checks(cloud,dense,basis,geom,points,anchor_indices,margin,cfg,calls,threshold):
    xyz=cloud["xyz_mm"]
    parts=dense["part"]
    f,l=cloud["frame"],cloud["lane"]
    prev,_,_,_=relative_side(points,geom["midline"],margin,cfg["midline_padding_mm"])
    out={}
    for name,new,orientation in (
        ("translation",xyz+[17,-13,21],basis),
        ("rotation",xyz@Rotation.from_euler("xyz",[25,-13,20],degrees=True).as_matrix().T,
         basis@Rotation.from_euler("xyz",[25,-13,20],degrees=True).as_matrix().T),
    ):
        view,local,_=analyze(new,parts,f,l,orientation,cfg)
        side,prob,_,_=relative_side(local,view["midline"],margin,cfg["midline_padding_mm"])
        transformed,_=new_calls(cloud,new,dense,list(calls),side,prob,cfg)
        out[name]={"same_side_codes":int((side==prev).sum()),"denominator":len(side),
                   "same_SP_vertex_order":[x["index"] for x in view["sp"]]==[x["index"] for x in geom["sp"]],
                   "same_sacrum_vertex":(view["sacrum"] or {}).get("representative")== (geom["sacrum"] or {}).get("representative"),
                   "same_landmark_winners":sum(transformed[key]["top_index"]==c["top_index"] for key,c in calls.items()),
                   "same_acceptance":sum(accept(transformed[key],threshold)==c["accepted"] for key,c in calls.items()),
                   "intended_landmarks":len(calls)}
    unknown,_,_,_=relative_side(points,geom["midline"],margin,cfg["midline_padding_mm"],False)
    out["missing_orientation"]={"classified":int((unknown>=0).sum()),"absolute_accepted":False}
    mask_cases={"one_side_removed":points[:,0]>=np.median(points[:,0])}
    if len(anchor_indices):
        take=np.ones(len(xyz),bool);take[anchor_indices]=False
        mask_cases["caudal_hypothesis_removed"]=take
    if geom["sp"]:
        t=geom["sp"][len(geom["sp"])//2]["point"][1]
        mask_cases["intermediate_SP_band_removed"]=np.abs(points[:,1]-t)>cfg["sp_longitudinal_separation_mm"]*.5
    no_sp=parts.copy()
    no_sp[:,2]=0.
    missing,local,_=analyze(xyz,no_sp,f,l,basis,cfg)
    classified,_,_,_=relative_side(local,missing["midline"],margin,cfg["midline_padding_mm"])
    out["missing_all_SP_evidence"]={"midline":missing["midline"] is not None,"classified":int((classified>=0).sum())}
    lane=np.unique(l)[len(np.unique(l))//2]
    mask_cases["one_lane_removed"]=l!=lane
    for name,keep in mask_cases.items():
        view,pred,alternative=analyze(xyz[keep],parts[keep],f[keep],l[keep],basis,cfg)
        asg,_,_,_=relative_side(pred,view["midline"],margin,cfg["midline_padding_mm"])
        seq=sequence_hypotheses(view,cfg)
        out[name]={"retained_vertices":int(keep.sum()),"SP_proposals":len(view["sp"]),
                   "classified_side_vertices":int((asg>=0).sum()),"same_codes_on_retained":int((asg==prev[keep]).sum()),
                   "anchor_proposal":view["sacrum"] is not None,"sequence_candidate":seq["counting_candidate"],
                   "sequence_reasons":seq["reasons"]}
    return out


def hierarchy(xyz,distribution,cfg):
    tree=cKDTree(xyz)
    regional={}
    for radius in cfg["retrieval_radii_mm"]:
        primary=distinct(distribution,xyz,tree,radius,cfg["retrieval_regions"])
        candidates=[]
        for ix in primary:
            close=np.asarray(tree.query_ball_point(xyz[ix],radius/2),int)
            order=close[np.argsort(-distribution[close],kind="stable")]
            candidates.extend(order[:cfg["vertices_per_region"]].tolist())
        regional[str(radius)]={"primary":primary.tolist(),"hierarchical":list(dict.fromkeys(candidates))}
    return regional


def predict(v1,v2,prior,out):
    audit,prev,cfg,basis=setup(v1,v2,out)
    cal_file=out/"calibration.json"
    validate_seal(cal_file)
    cal=read_json(cal_file)
    if (cal["roles"]!=audit["partition"] or cal["protocol_sha256"]!=file_sha256(EXPERIMENT/"protocol.json")
            or cal["observability_sha256"]!=file_sha256(out/"observability.json")):
        raise ValueError("Calibration receipt does not match current actor context")
    if cal["sequence"]["absolute_enabled"]:
        raise ValueError("A verified counting prerequisite requires a separately scored absolute arm")
    sessions={}
    names=audit["landmarks"]
    output=out/"actor"
    output.mkdir(exist_ok=True)
    margin=cal["side_margin_mm"]
    threshold=cal["operating_point"]["threshold"]
    for session,cloud,dense in frozen_evidence(v1,v2,audit,prev,{"training","calibration","evaluation"}):
        start=perf_counter()
        xyz=cloud["xyz_mm"]
        g,points,anchor=analyze(xyz,dense["part"],cloud["frame"],cloud["lane"],basis,cfg)
        side,p,_,d=relative_side(points,g["midline"],margin,cfg["midline_padding_mm"])
        geo,_,_,_=relative_side(points,g["geometry_baseline"],margin,cfg["midline_padding_mm"])
        calls,composite=new_calls(cloud,xyz,dense,names,side,p,cfg)
        for call in calls.values():
            call["accepted"]=accept(call,threshold)
            if not call["accepted"] and not call["gate_failures"]:
                call["gate_failures"]=["frozen confidence or NONE"]
        retrieval={name:hierarchy(xyz,composite[:-1,i],cfg) for i,name in enumerate(names)}
        abstract=part_regions(points,dense["part"],cloud["frame"],cloud["lane"],cfg)
        payload=output/f"{session}.npz"
        np.savez_compressed(payload,part=dense["part"],learned_side=dense["side"],geometric_side=side,
                            geometry_baseline=geo,side_probability=p,side_distance=d,landmark=composite,anchor=anchor)
        runtime=perf_counter()-start
        sessions[session]={**g,"counting":count_result(g,cfg,False),"calls":calls,"retrieval":retrieval,"generic_parts":abstract,
                           "threshold":threshold,"runtime_seconds":runtime,"payload_sha256":file_sha256(payload),
                           "robustness":robust_checks(cloud,dense,basis,g,points,anchor,margin,cfg,calls,threshold) if
                                      audit["sessions"][session]["source_role"]=="evaluation" else None}
        print(session,"SP",len(g["sp"]),"midline",g["midline"] is not None,
              "anchor",len(anchor),"anonymous",len(g["sp"]),flush=True)
    path=out/"predictions.json"
    write_json(path,{"calibration_sha256":file_sha256(cal_file),"actor_only":True,
                     "fixed_orientation_basis_R_S_P":basis.tolist(),"sessions":sessions})
    write_seal(path)


def oracle_side(obs,points,origin,basis,margin,cfg):
    anchors=[r["reference_base_mm"] for name,r in obs.items() if name.endswith("_SP") and r["annotation_reviewed"]]
    if len(anchors)<2:
        return None
    from .stage1_landmark_v4_geometry import fit_line

    line=fit_line((np.asarray(anchors)-origin)@basis.T,cfg)
    if line is None:
        return None
    return relative_side(points,line,margin,cfg["midline_padding_mm"])[0]


def verified_proposals(g,points,labels,ray,strict,cfg):
    position=cKDTree(points)
    report=[]
    for peak in g["sp"]:
        index=peak["index"]
        neighbors=np.asarray(position.query_ball_point(points[index],cfg["sp_neighborhood_mm"]),int)
        counts={name:int((ray[neighbors]==code).sum()) for name,code in CODES.items()}
        supported=[(n,key) for key,n in counts.items() if n]
        top=max(supported,default=(0,None))
        total=sum(counts.values())
        level=top[1] if total>=4 and top[0]/total>=.75 else None
        report.append({"index":index,"known_rays":total,"counts":counts,"majority_level":level,
                       "verified_SP_identities":[k for k in ("L4_SP","L5_SP") if index in strict[k]],
                       "SP_labelled_under_review":bool(labels[index,0]>=0),"labelled_anatomical_part":int(labels[index,0]) if labels[index,0]>=0 else None})
    return report


def instance_oracles(g,proposals,ray,points,strict):
    ordered=[p["majority_level"] for p in proposals if p["majority_level"] is not None]
    recognized=[CODES[name] for name in ordered]
    comparable=[a<b for i,a in enumerate(recognized) for b in recognized[i+1:] if a!=b]
    counts=Counter(ordered)
    # This is a measured S1 envelope diagnostic, not an S1 landmark or actor boundary.
    s1=points[ray==CODES["S1"],1]
    surrogate=float(np.quantile(s1,.95)) if len(s1) else None
    after=[] if surrogate is None else [p["index"] for p in g["sp"] if p["point"][1]>surrogate]
    first_two=len(after)>=2 and after[0] in strict["L5_SP"] and after[1] in strict["L4_SP"]
    target_vertices={k:len(strict[k]) for k in ("L4_TP_R","L4_SAP_R","L5_TP_R","L5_SAP_R")}
    return {"part_proposal_count":len(proposals),"majority_labelled_proposals":len(ordered),
            "duplicates_among_labelled":sum(n-1 for n in counts.values()),"relative_order_pair_count":len(comparable),
            "ordered_pairs":sum(comparable),"labelled_S1_envelope_q95_mm":surrogate,
            "oracle_anchor_first_two_strict_SP":bool(first_two),
            "strict_SP_regions_containing_actor_proposal":sum(
                any(k in p["verified_SP_identities"] for p in proposals) for k in ("L4_SP","L5_SP")),
            "strict_SP_regions_available":sum(len(strict[k])>0 for k in ("L4_SP","L5_SP")),
            "L4_L5_majority_groups_present":counts["L4"]>0 and counts["L5"]>0,
            "ordered_distinct_majority_groups":[CODES[key] for key in ordered],
            "oracle_level_and_side_right_verified_vertices":target_vertices}


def evaluate(v1,v2,prior,out):
    audit,_,cfg,basis=setup(v1,v2,out)
    pred_file=out/"predictions.json"
    cal_file=out/"calibration.json"
    validate_seal(pred_file)
    validate_seal(cal_file)
    pred=read_json(pred_file)
    cal=read_json(cal_file)
    if pred["calibration_sha256"]!=file_sha256(cal_file):
        raise ValueError("Predictions do not use the sealed calibration")
    sessions,landmarks={},[]
    for session,actor in pred["sessions"].items():
        entry=audit["sessions"][session]
        data_file=out/"actor"/f"{session}.npz"
        if file_sha256(data_file)!=actor["payload_sha256"]:
            raise ValueError(f"{session}: actor prediction hashes differ")
        obs,cloud,labels,ray,valid,strict=evaluator_session(v1,prior,audit,session)
        points,origin=local_frame(cloud["xyz_mm"],basis)
        with np.load(data_file,allow_pickle=False) as payload:
            values={k:payload[k] for k in payload.files}
        part=values["part"]
        withheld=oracle_side(obs,points,origin,basis,cal["side_margin_mm"],cfg)
        metrics={"learned":side_metrics(labels[:,2],values["learned_side"].argmax(1)),
                 "geometry":side_metrics(labels[:,2],values["geometry_baseline"]),
                 "SP":side_metrics(labels[:,2],values["geometric_side"]),
                 "oracle_reviewed_SP":None if withheld is None else side_metrics(labels[:,2],withheld)}
        valid_part=labels[:,0]>=0
        cm=np.zeros((3,3),int)
        np.add.at(cm,(labels[valid_part,0],part[valid_part].argmax(1)),1)
        calcaudal=points[:,1]<=np.quantile(points[:,1],.25)
        proposals=verified_proposals(actor,points,labels,ray,strict,cfg)
        sequence=actor["counting"]
        candidate_points=[q["vertex"] for q in sequence["tentative"]]
        paired_correct=len(candidate_points)==2 and candidate_points[0] in strict["L5_SP"] and candidate_points[1] in strict["L4_SP"]
        evidence_oracles=instance_oracles(actor,proposals,ray,points,strict)
        target=actor["midline"]
        midline=[]
        for name,row in obs.items():
            if name.endswith("_SP") and row["annotation_reviewed"] and target is not None:
                p=np.asarray([(np.array(row["reference_base_mm"])-origin)@basis.T])
                code,_,valid_extent,d=relative_side(p,target,cal["side_margin_mm"],cfg["midline_padding_mm"])
                midline.append({"name":name,"distance_mm":abs(float(d[0])),"within_supported_extent":bool(valid_extent[0])})
        sessions[session]={"case":entry["anatomy"],"role":entry["source_role"],"laterality":metrics,
                           "same_ray_part_confusion_TP_SAP_SP":cm.tolist(),
                           "sacrum_hypothesis":anchor_score(values["anchor"],ray),
                           "caudal_quartile_comparator":anchor_score(np.flatnonzero(calcaudal),ray),
                           "instance_evidence":proposals,"instance_oracles":evidence_oracles,
                           "sequence_candidate":sequence["counting_candidate"],
                           "tentative_L5_L4_matches_strict":bool(paired_correct),
                           "absolute_accepted":sequence["absolute_accepted"],"reviewed_SP_midline":midline}
        for name,r in obs.items():
            call=actor["calls"].get(name,{"top_index":None,"accepted":False,"confidence":0.,"none":1.,
                                          "anatomical_gate":False,"gate_failures":["identity deferred"]})
            active=name in audit["landmarks"]
            p=values["landmark"][:,audit["landmarks"].index(name)] if active else None
            row=score(name,obs,cloud,labels,ray,valid,call,p)
            row["strict_accepted"]=bool(call["accepted"] and call["top_index"] in strict[name])
            row["strict_if_accepted"]=bool(call["top_index"] is not None and call["top_index"] in strict[name])
            row["role"]=entry["source_role"]
            if active:
                row["candidate_ceiling"]={key:{kind:pool_bounds(np.array(indices),valid[name],strict[name],[5,10,20]).get("strict_rank")
                                           for kind,indices in pools.items()} for key,pools in actor["retrieval"][name].items()}
            if not active and name.endswith("_R"):
                group=("TP","SAP","SP")[identity(name)[0]]
                generic=[x["index"] for x in actor["generic_parts"][group] if values["geometric_side"][x["index"]]==1]
                row["exploratory_right_generic_candidates"]=len(generic)
                row["exploratory_strict_cortical_hits"]=int(np.isin(generic,strict[name]).sum())
            landmarks.append({**row,"method":"V4-S"})
        print(session,"V4-S accepts",sum(q["accepted"] for q in actor["calls"].values()),"anchor precision",
              sessions[session]["sacrum_hypothesis"]["precision"],"count candidate",sequence["counting_candidate"],flush=True)
    evaluation=[r for r in landmarks if r["role"]=="evaluation"]
    summary=evaluation_summary([{**r,"method":"B1"} for r in evaluation],[],audit["landmarks"])["metrics"]["B1"]
    summary["strict_accepted"]=sum(r["strict_accepted"] for r in evaluation)
    for arm in ("learned","geometry","SP","oracle_reviewed_SP"):
        per_anatomy={}
        for anatomy in audit["partition"]["evaluation"]:
            arrays=[v["laterality"][arm]["confusion_L_R_M_UNKNOWN"] for v in sessions.values()
                    if v["case"]==anatomy and v["laterality"][arm] is not None]
            if not arrays:
                continue
            matrix=np.sum(arrays,axis=0)
            vals=np.diag(matrix[:,:3])
            counts=matrix.sum(1)
            per_anatomy[anatomy]={"balanced":float(np.mean(vals[counts>0]/counts[counts>0])) if counts.sum() else None,
                                  "labelled":int(counts.sum()),"decisions":int(matrix[:,:3].sum()),
                                  "correct":int(vals.sum()),"confusion":matrix.tolist()}
        summary.setdefault("laterality_macro",{})[arm]={"by_anatomy":per_anatomy,
            "balanced_accuracy":float(np.mean([v["balanced"] for v in per_anatomy.values() if v["balanced"] is not None]))
                                if any(v["balanced"] is not None for v in per_anatomy.values()) else None}
    support=[r for r in evaluation if r["oracle_observability"]=="OBSERVED_SUPPORTED" and "candidate_ceiling" in r]
    summary["strict_ceiling"]={radius:{key:{str(k):sum(r["candidate_ceiling"][radius][key] is not None
                    and r["candidate_ceiling"][radius][key]<=k for r in support) for k in (20,80)}
                    for key in ("primary","hierarchical")} for radius in ("4","8")}
    reviewed=[r for r in evaluation if r["ref_available"] and accept(r["prediction"],0.)]
    ranked=sorted(reviewed,key=lambda r:(-r["prediction"]["confidence"],r["session"],r["landmark"]))
    summary["risk_coverage"]=[{"budget":j,"strict":sum(r["strict_if_accepted"] for r in ranked[:j]),
                "hits":sum(r.get("top_point_within_5mm",False) for r in ranked[:j]),
                "unsupported":sum(r["oracle_observability"]!="OBSERVED_SUPPORTED" for r in ranked[:j])}
                for j in range(len(ranked)+1)]
    path=out/"evaluation.json"
    write_json(path,{"summary":summary,"sessions":sessions,"landmarks":landmarks,"prediction_sha256":file_sha256(pred_file),
                     "blocked_arms":{"V4-L":"consecutive anchor not validated","V4-SL":"consecutive anchor not validated",
                                    "V4-Full":"consecutive anchor not validated"}})
    write_seal(path)
    with (out/"per_landmark.csv").open("w",newline="") as stream:
        fields=list(dict.fromkeys(k for r in landmarks for k in r if k not in ("prediction","rank_analysis")))+["accepted","confidence","none","gate_failures"]
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in landmarks:
            flat={**row,**row["prediction"]}
            writer.writerow({key:flat.get(key) for key in fields})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("calibrate","predict","evaluate"))
    for key in ("v1","v2","prior","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    {"calibrate":calibrate,"predict":predict,"evaluate":evaluate}[a.step](a.v1,a.v2,a.prior,a.out)
