"""Calibrate and score candidate-only changes with fixed V6.1 G2 association."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v61_geometry import pair_features, pair_scores, propose
from .stage1_landmark_v61_study import models_and_seal, semantic_forward
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_evaluate import aggregate, anatomical_errors
from .stage1_landmark_v6_grouping import calibration_key, match_instances, ratio
from .stage1_landmark_v6_infer import perturbed_views
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v62_audit import PROTOCOL, V61, actor_inputs, peak_metrics, read_frozen, reference_medians
from .stage1_landmark_v62_hypotheses import assign_peaks, generate


def inputs(v61,v51,manifest,semseal,audit,sid,r,cfg,basis):
    old=actor_inputs(v61,v51,manifest,semseal,sid)
    if sid in audit["fitting_probability_sha256"]:
        check(v61/"fitting_semantics"/f"{sid}.npy",audit["fitting_probability_sha256"][sid])
    observed=propose(r["xyz"],old["E1"],old["foreground"],cfg,basis)
    if "region" in old:
        np.testing.assert_array_equal(observed.point_region,old["region"])
    return old,observed


def ownership(r,estimate,scores,reg=None):
    truth, sem = r["instance"],r["semantic"]
    matched={item["reference"]:item["prediction"] for item in scores["matches"]["0.5"]}
    expected=np.full(len(truth),-2)
    for k,v in matched.items():
        expected[truth==k]=v
    def tally(mask):
        assigned=estimate[mask]>=0
        correct=(estimate[mask]==expected[mask])&assigned
        return {"verified":int(mask.sum()),"correct":int(correct.sum()),
                "wrong_or_unmatched_owner":int(np.sum(assigned&~correct)),"unassigned":int((~assigned).sum())}
    parts={}
    detail={}
    known=(truth>=0)&np.isin(sem,[0,1])
    for p,name in enumerate(("TP","SAP")):
        choose=known&(sem==p)
        parts[name]=tally(choose)
        for code in np.unique(r["owner_level"][choose]):
            for side in (-1,0,1):
                mask=choose&(r["owner_level"]==code)&(r["side"]==side)
                if mask.any():
                    detail[f"{name}:{code}:{side}"]=tally(mask)
    regions={}
    if reg is not None:
        for i,idx in enumerate(reg.vertices):
            m=np.zeros(len(truth),bool)
            m[idx]=True
            if np.any(m&known):
                regions[str(i)]=tally(m&known)
    return {"parts":parts,"level_and_side":detail,"proposals":regions}


def evaluation_rows(r,est,conf,cfg,reg=None):
    m=match_instances(r["instance"],est,conf)
    m.update(anatomical_errors(r,est,conf,m,cfg["region_radius_mm"]))
    m.update(anatomy=r["row"]["anatomy"],role=r["row"]["role"],
             broader_target=ownership(r,est,m,reg))
    return m


def decode_session(r,old,reg,cfg,protocol,prior,pars,spread):
    proposals,raw_votes,corrected,weights=generate(reg,old["foreground"],pars,cfg,protocol,prior,spread)
    affinity=pair_scores(reg,pair_features(reg),prior)
    results={k:assign_peaks(reg,h["peaks"],old["foreground"],affinity,prior,pars,cfg) for k,h in proposals.items()}
    if "G2" in old:
        np.testing.assert_array_equal(results["H1"][0],old["G2"])
        np.testing.assert_allclose(results["H1"][1],old["G2_confidence"],atol=1.e-7,rtol=0)
    return proposals,results,(raw_votes,corrected,weights)


def task_key(result):
    q=result["broader_target"]["parts"]
    rate=[ratio(v["correct"],v["verified"]) for v in q.values() if v["verified"]]
    return float(np.mean(rate)) if rate else 0.,calibration_key(result)[0],-result["merge_clusters"]


def calibrate(source,v51,v6,v61,out):
    cfg,protocol=read_json(V61),read_json(PROTOCOL)
    parent,manifest,_=read_frozen(v61,v6,v51)
    audit=sealed(out/"audit.json")
    check(PROTOCOL,audit["protocol_sha256"])
    check(v61/"calibration.json",audit["parent_calibration_sha256"])
    basis=np.array(parent["basis"])
    prior=parent["geometry_prior"]
    pars=parent["settings"]["G2"]["chosen"]["parameters"]
    spread={k:entry["between_anatomy_mad_mm"] for k,entry in audit["offset_distributions"].items()}
    semseal=sealed(v51/"prediction_seal.json")
    _,records=read_samples(source,v6,{"training","calibration"},with_labels=True)
    all_rows={}
    for sid,r in records.items():
        old,reg=inputs(v61,v51,manifest,semseal,audit,sid,r,cfg,basis)
        h,d,_=decode_session(r,old,reg,cfg,protocol,prior,pars,spread)
        _,reference=reference_medians(reg,r["instance"])
        all_rows[sid]={}
        for k,(est,conf,_,_) in d.items():
            row=evaluation_rows(r,est,conf,cfg)
            row["candidate"]=peak_metrics(h[k]["peaks"],reference,protocol["candidate_distance_mm"])
            all_rows[sid][k]=row
    cal=all_rows["s1365"]
    arm=protocol["primary_arms"]
    primary=sorted(arm,key=lambda n:calibration_key(cal[n]),reverse=True)
    task=sorted(arm,key=lambda n:task_key(cal[n]),reverse=True)
    readiness={k:(v["scores"]["0.5"]["matches"]>=protocol["minimum_strict_matches"]
                     and v["merge_clusters"]<=protocol["maximum_merge_clusters"]) for k,v in cal.items()}
    for k,v in cal.items():
        print("s1365",k,v["candidate"]["thresholds"]["10.0"]["matches"],
              v["scores"]["0.5"]["matches"],v["merge_clusters"],round(task_key(v)[0],4),flush=True)
    freeze(out/"calibration.json",{"protocol_sha256":file_sha256(PROTOCOL),"audit_sha256":file_sha256(out/"audit.json"),
           "frozen_v61_calibration_sha256":file_sha256(v61/"calibration.json"),
           "frozen_v61_predictions_sha256":file_sha256(v61/"prediction_seal.json"),
           "frozen_v51_semantic_sha256":file_sha256(v51/"prediction_seal.json"),
           "frozen_v6_dataset_sha256":file_sha256(v6/"dataset.json"),
           "parts_offset_mm":prior["offset"],"between_anatomy_mad_mm":spread,"g2_parameters":pars,
           "primary_ranking":primary,"task_ranking":task,"selected_operational_candidate":primary[0],
           "readiness":readiness,"fitting_and_calibration":all_rows})


def verify_calibration(source_parent,v6,v51,out):
    cal=sealed(out/"calibration.json")
    for f,k in ((PROTOCOL,"protocol_sha256"),(out/"audit.json","audit_sha256"),
                (source_parent/"calibration.json","frozen_v61_calibration_sha256"),
                (source_parent/"prediction_seal.json","frozen_v61_predictions_sha256"),
                (v6/"dataset.json","frozen_v6_dataset_sha256"),(v51/"prediction_seal.json","frozen_v51_semantic_sha256")):
        check(f,cal[k])
    return cal


def infer(source,v51,v6,v61,out):
    cfg,protocol=read_json(V61),read_json(PROTOCOL)
    cal=verify_calibration(v61,v6,v51,out)
    parent,manifest,_=read_frozen(v61,v6,v51)
    audit=sealed(out/"audit.json")
    basis=np.array(parent["basis"])
    prior=parent["geometry_prior"]
    pars=cal["g2_parameters"]
    spread=cal["between_anatomy_mad_mm"]
    model,semseal=models_and_seal(v51)
    _,samples=read_samples(source,v6,{"training","calibration","evaluation"},with_labels=False)
    directory=out/"actor"
    directory.mkdir(exist_ok=True)
    sealed_files={}
    for sid,r in samples.items():
        old,reg=inputs(v61,v51,manifest,semseal,audit,sid,r,cfg,basis)
        h,est,(raw,corrected,weights)=decode_session(r,old,reg,cfg,protocol,prior,pars,spread)
        workspace={"E1":old["E1"],"foreground":old["foreground"],"region":reg.point_region}
        if "R2" in old:
            workspace["R2"]=old["R2"]
        note={"raw_votes_mm":raw.tolist(),"corrected_votes_mm":corrected.tolist(),"vote_weight":weights.tolist(),
              "region_part":reg.part.tolist(),"region_parent":reg.parent.tolist(),"arms":{}}
        for k,(p,confidence,group,rank) in est.items():
            workspace.update({k:p,k+"_confidence":confidence,k+"_region":group,k+"_rank":rank})
            item=h[k]
            note["arms"][k]={"bins":item["bins"].round(6).tolist(),"curves":item["curves"].round(7).tolist(),
                            "peaks":item["peaks"].tolist(),"decisions":item["decisions"]}
        if r["row"]["role"]=="evaluation":
            xyz=r["xyz"]
            views=perturbed_views(xyz,r["lane"],old["E1"],protocol["robustness_seed"])
            views.pop("reduced_longitudinal")
            rot=Rotation.from_euler("xyz",[10,-12,15],degrees=True).as_matrix()
            choose=set(("H1",cal["selected_operational_candidate"]))
            for key,(coords,ix) in views.items():
                rotation=rot if key=="rotation" else np.eye(3)
                transform=basis@rotation.T
                aligned=((coords-coords.mean(0,dtype=float))@transform.T@basis).astype(np.float32)
                soft=semantic_forward(model,aligned)
                mask=(1-soft[:,3])>=cfg["non_sacral_cutoff"]
                new=propose(coords,soft,mask,cfg,transform)
                pp,*_=generate(new,mask,pars,cfg,protocol,prior,spread)
                affinity=pair_scores(new,pair_features(new),prior)
                workspace[f"{key}__indices"]=ix
                # Evaluation can compare longitudinal positions in the original cloud-centred frame.
                translation=(coords-xyz[ix]@rotation.T).mean(0,dtype=float)
                shift=(coords.mean(0,dtype=float)-(xyz.mean(0,dtype=float)@rotation.T+translation))@transform[0]
                for k in choose:
                    p,*_=assign_peaks(new,pp[k]["peaks"],mask,affinity,prior,pars,cfg)
                    workspace[f"{key}__{k}"]=p
                    workspace[f"{key}__{k}__peaks"]=pp[k]["peaks"]+shift
        arrays=directory/f"{sid}.npz"
        story=directory/f"{sid}_hypotheses.json"
        np.savez_compressed(arrays,**workspace)
        freeze(story,note)
        sealed_files[sid]={"arrays_sha256":file_sha256(arrays),"hypotheses_sha256":file_sha256(story),
                           "cloud_sha256":r["row"]["cloud_sha256"]}
        print("sealed",sid,{k:len(v["peaks"]) for k,v in h.items()},flush=True)
    freeze(out/"prediction_seal.json",{"calibration_sha256":file_sha256(out/"calibration.json"),
           "sessions":sealed_files,"scope":"actor hypotheses and instance assignments using frozen E1 and fixed G2"})


def adjacent_decomposition(r, reg, estimate, peak, rank, tol):
    truth=r["instance"]
    levels=r["owner_level"]
    ids,med=reference_medians(reg,truth)
    mapping={ids[ref]:p for p,ref,_ in peak_metrics(peak,med,[tol])["thresholds"][str(tol)]["pairs"]}
    counts=defaultdict(int)
    examples=[]
    for code in range(27,31):
        a,b=[np.flatnonzero((truth>=0)&(levels==k)) for k in (code,code+1)]
        if not len(a) or not len(b):
            continue
        distance,near=cKDTree(reg.xyz[b]).query(reg.xyz[a])
        order=np.argsort(distance)[:80]
        for i,j in zip(a[order],b[near[order]]):
            counts["available"]+=1
            if estimate[i]<0 or estimate[j]<0:
                counts["unresolved"]+=1
            elif estimate[i]!=estimate[j]:
                counts["separated"]+=1
            else:
                counts["wrong_same"]+=1
                ri,rj=reg.point_region[[i,j]]
                p,q=mapping.get(truth[i]),mapping.get(truth[j])
                if ri==rj:
                    why="within_mixed_proposal"
                elif p is None or q is None:
                    why="different_proposals_missing_distinct_nearby_peaks"
                elif np.isfinite(rank[ri,p]) and np.isfinite(rank[rj,q]):
                    why="different_proposals_both_nearby_peaks_admissible"
                else:
                    why="different_proposals_nearby_peaks_but_veto_or_outside_search"
                counts[why]+=1
                if len(examples)<16:
                    examples.append({"points":[int(i),int(j)],"regions":[int(ri),int(rj)],"cause_class":why})
    keys=("available","unresolved","separated","wrong_same","within_mixed_proposal","different_proposals_missing_distinct_nearby_peaks",
          "different_proposals_both_nearby_peaks_admissible","different_proposals_nearby_peaks_but_veto_or_outside_search")
    return {**{k:counts[k] for k in keys},"assigned":counts["separated"]+counts["wrong_same"],"examples":examples}


def score(source,v51,v6,v61,out):
    cfg,protocol=read_json(V61),read_json(PROTOCOL)
    cal=verify_calibration(v61,v6,v51,out)
    parent,manifest,previous=read_frozen(v61,v6,v51)
    audit=sealed(out/"audit.json")
    receipt=sealed(out/"prediction_seal.json")
    check(out/"calibration.json",receipt["calibration_sha256"])
    basis=np.array(parent["basis"])
    prior=parent["geometry_prior"]
    pars=cal["g2_parameters"]
    semseal=sealed(v51/"prediction_seal.json")
    _,samples=read_samples(source,v6,{"training","calibration","evaluation"},with_labels=True)
    results={}
    for sid,r in samples.items():
        old,reg=inputs(v61,v51,manifest,semseal,audit,sid,r,cfg,basis)
        stamp=receipt["sessions"][sid]
        p=out/"actor"/f"{sid}.npz"
        f=out/"actor"/f"{sid}_hypotheses.json"
        check(p,stamp["arrays_sha256"])
        check(f,stamp["hypotheses_sha256"])
        data=sealed(f)
        y=r["instance"]
        _,med=reference_medians(reg,y)
        arms=dict(data["arms"])
        arms["Oracle"]={"peaks":med.tolist(),"decisions":[]}
        affinity=pair_scores(reg,pair_features(reg),prior)
        with np.load(p,allow_pickle=False) as z:
            assert np.array_equal(old["E1"],z["E1"])
            assert np.array_equal(old["foreground"],z["foreground"])
            assert np.array_equal(reg.point_region,z["region"])
            for k,notes in arms.items():
                peaks=np.array(notes["peaks"])
                if k=="Oracle":
                    est,conf,_,rank=assign_peaks(reg,peaks,z["foreground"],affinity,prior,pars,cfg)
                else:
                    est,conf,rank=z[k],z[k+"_confidence"],z[k+"_rank"]
                item=evaluation_rows(r,est,conf,cfg,reg)
                item["candidate"]=peak_metrics(peaks,med,protocol["candidate_distance_mm"])
                item["candidate_evidence"]=notes["decisions"]
                item["adjacent_decomposition"]=adjacent_decomposition(r,reg,est,peaks,rank,10.)
                if sid=="s1365" and k!="Oracle":
                    assert item["scores"]==cal["fitting_and_calibration"][sid][k]["scores"]
                if k=="H1" and sid in previous["arms"]["G2"]["sessions"]:
                    assert item["scores"]==previous["arms"]["G2"]["sessions"][sid]["scores"]
                if k=="Oracle" and sid in audit["historical"]:
                    assert item["scores"]==audit["historical"][sid]["Oracle"]
                for field in z.files:
                    name=field.split("__")
                    if len(name)!=2 or name[1]!=k:
                        continue
                    perturb=name[0]
                    ix=z[perturb+"__indices"]
                    pp=z[field]
                    temp_peaks=z[field+"__peaks"]
                    m=match_instances(y[ix],pp)
                    on_same=match_instances(y[ix],est[ix])
                    item.setdefault("robustness",{})[perturb]={
                        "retained":len(ix),"observed":m["scores"],"on_same_vertices":on_same["scores"],
                        "merge_clusters":m["merge_clusters"],"missed_at_050":m["missed_at_050"],
                        "instance_stability":match_instances(est[ix],pp)["scores"]["0.5"],
                        "peak_stability":peak_metrics(temp_peaks,peaks,protocol["candidate_distance_mm"]),
                        "peaks_in_original_frame_mm":temp_peaks.tolist()}
                results.setdefault(k,{})[sid]=item
    sections={}
    for k,rows in results.items():
        data=aggregate({s:r for s,r in rows.items() if r["role"]=="evaluation"})
        sections[k]={"sessions":rows,"retrospective":data}
        print(k,"strict",data["0.5"]["matches"],"PQ",data["0.5"]["macro"]["PQ"],flush=True)
    freeze(out/"evaluation.json",{"arms":sections,"historical_comparators":{
        k:previous["arms"][k] for k in ("I0-S","G1-raw-density","G2")},
        "selected_operational_candidate":cal["selected_operational_candidate"],
        "calibration_sha256":file_sha256(out/"calibration.json"),"predictions_sha256":file_sha256(out/"prediction_seal.json")})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","v51","v6","v61","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("stage",choices=("calibrate","infer","score"))
    a=parser.parse_args()
    {"calibrate":calibrate,"infer":infer,"score":score}[a.stage](a.source,a.v51,a.v6,a.v61,a.out)
