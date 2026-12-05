"""Verify the frozen V6.1 experiment and audit part-offset distributions."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v61_audit import PROTOCOL as V61, axis_receipt, foreground, probabilities
from .stage1_landmark_v61_geometry import PARTS, assign_regions, decode, pair_features, pair_scores, point_labels, profile, propose
from .stage1_landmark_v61_study import fitted_prior, raw_profile_control, region_ownership
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_grouping import match_instances, ratio
from .stage1_landmark_v6_infer import semantic_geometry
from .stage1_landmark_v6_train import freeze

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v6_2/protocol.json")


def read_frozen(v61, v6, v51):
    calibration = sealed(v61/"calibration.json")
    check(V61, calibration["protocol_sha256"])
    check(v6/"dataset.json", calibration["v6_dataset_sha256"])
    check(v51/"prediction_seal.json", calibration["v51_semantic_sha256"])
    prior = sealed(v61/"prediction_seal.json")
    check(v61/"calibration.json", prior["calibration_sha256"])
    comparison = sealed(v61/"evaluation.json")
    check(v61/"prediction_seal.json", comparison["predictions_sha256"])
    return calibration, prior, comparison


def actor_inputs(v61, v51, receipt, semseal, sid):
    if sid in receipt["sessions"]:
        f = v61/"actor"/f"{sid}.npz"
        check(f, receipt["sessions"][sid]["arrays_sha256"])
        with np.load(f, allow_pickle=False) as z:
            soft = z["E1"]
            assert np.array_equal(soft, probabilities(v51,semseal,"E1-61",sid))
            return {k:z[k] for k in ("E1","R2","foreground","region","G1","G2","G1_confidence","G2_confidence")}
    path = v61/"fitting_semantics"/f"{sid}.npy"
    semantic = np.load(path,allow_pickle=False)
    return {"E1":semantic, "foreground":foreground(semantic,read_json(V61))}


def reference_medians(reg,truth):
    owners = np.unique(truth[truth>=0])
    return owners, np.array([np.median(reg.xyz[truth==i,0]) for i in owners])


def peak_metrics(prediction, reference, tolerances):
    distances = np.abs(prediction[:,None]-reference)
    i,j = linear_sum_assignment(distances)
    errors = distances[i,j]
    result = {"candidates":len(prediction),"references":len(reference),"count_error":len(prediction)-len(reference),
              "continuous_matches":len(errors),"median_mm":float(np.median(errors)) if len(errors) else None,
              "max_mm":float(errors.max()) if len(errors) else None,
              "continuous_errors_mm":errors.tolist(),"thresholds":{}}
    for tol in tolerances:
        # Maximize the number of admissible pairs and then minimize their error.
        penalty = 1+max(len(prediction),len(reference))*float(distances.max(initial=0))
        i,j = linear_sum_assignment(distances+penalty*(distances>tol))
        ok = distances[i,j]<=tol
        cp,rp=i[ok],j[ok]
        duplicate=sum(bool(np.any(distances[k,rp]<=tol)) for k in set(range(len(prediction)))-set(cp))
        # Several surface medians relying on the same candidate is a distinct ambiguity.
        near_many = int(np.sum((distances<=tol).sum(1)>1))
        result["thresholds"][str(tol)] = {
            "matches":len(cp),"precision":ratio(len(cp),len(prediction)),"recall":ratio(len(cp),len(reference)),
            "missing":len(reference)-len(cp),"unmatched_candidates":len(prediction)-len(cp),
            "duplicates_near_matched_reference":duplicate,
            "unmatched_outside_matched_neighborhoods":len(prediction)-len(cp)-duplicate,
            "candidates_covering_multiple_reference_neighborhoods":near_many,
            "pairs":[[int(p),int(q),float(distances[p,q])] for p,q in zip(cp,rp)]}
    return result


def offset_rows(fitting,cfg):
    rows=[]
    for sid,(record,_,_,reg,_) in fitting.items():
        y=record["instance"]
        owner,_,details=region_ownership(reg,y,cfg)
        names,med=reference_medians(reg,y)
        medians=dict(zip(names,med))
        for i,idx in enumerate(reg.vertices):
            k=owner[i]
            if k<0:
                continue
            verified=idx[y[idx]==k]
            sides=record["side"][verified]
            available=record["side"][y==k]
            counts=np.array([(sides==x).sum() for x in (0,1)])
            side=int(counts.argmax()) if counts.max()>=.70*len(verified) else -1
            bilateral=min((available==0).sum(),(available==1).sum())>=12
            rows.append({"anatomy":sid,"region":i,"part":int(reg.part[i]),"owner":int(k),
                         "raw_mm":float(reg.center[i,0]),"reference_mm":float(medians[k]),
                         "offset_mm":float(reg.center[i,0]-medians[k]),"side_offline":side,
                         "bilateral_reference_support":bool(bilateral),"purity":details[i]["dominant_fraction"],
                         "measured_vertices":len(idx),"verified_vertices":len(verified),
                         "owner_measured_vertices":int(np.sum(y==k))})
    return rows


def distribution(rows, parent_offsets):
    result={}
    for part in PARTS:
        keep=[r for r in rows if r["part"]==part and r["purity"]>=.85]
        anatomy=defaultdict(list)
        for row in keep:
            anatomy[row["anatomy"]].append(row["offset_mm"])
        centers={k:float(np.median(v)) for k,v in anatomy.items()}
        center=float(np.median(list(centers.values())))
        assert np.isclose(center,parent_offsets[str(part)],atol=1.e-8)
        inter=np.array(list(centers.values()))
        pair=sorted((r["offset_mm"],1/len(anatomy[r["anatomy"]])) for r in keep)
        y,w=np.array(pair).T
        c=(np.cumsum(w)-.5*w)/w.sum()
        mad_order=np.argsort(np.abs(y-center))
        event_w=w[mad_order]
        within_mad=float(np.interp(.5,(np.cumsum(event_w)-.5*event_w)/event_w.sum(),np.abs(y-center)[mad_order]))
        result[str(part)]={"anatomies":len(anatomy),"regions":len(keep),"center_mm":center,
                          "balanced_region_iqr_mm":np.interp([.25,.75],c,y).tolist(),
                          "balanced_region_mad_mm":within_mad,
                          "anatomy_medians_mm":centers,
                          "between_anatomy_mad_mm":float(np.median(np.abs(inter-center))),
                          "between_anatomy_range_mm":[float(inter.min()),float(inter.max())],
                          "strata":{}}
        for name,mask in (("left",lambda r:r["side_offline"]==0),("right",lambda r:r["side_offline"]==1),
                          ("bilateral",lambda r:r["bilateral_reference_support"]),
                          ("one_side_or_unknown",lambda r:not r["bilateral_reference_support"]),
                          ("small_owner_support",lambda r:r["owner_measured_vertices"]<240),
                          ("larger_owner_support",lambda r:r["owner_measured_vertices"]>=240),
                          ("mixed_0.5_to_0.85",lambda r:.5<=r["purity"]<.85),
                          ("high_purity",lambda r:r["purity"]>=.85)):
            aa=defaultdict(list)
            for row in rows:
                if row["part"]==part and mask(row):
                    aa[row["anatomy"]].append(row["offset_mm"])
            values=[np.median(v) for v in aa.values()]
            result[str(part)]["strata"][name]={"regions":sum(map(len,aa.values())),"anatomies":len(aa),
                                    "anatomy_balanced_median_mm":float(np.median(values)) if values else None}
    return result


def cross_part(rows, offsets):
    buckets=defaultdict(lambda:defaultdict(list))
    for r in rows:
        if r["purity"]>=.85:
            buckets[(r["anatomy"],r["owner"])][r["part"]].append(r["raw_mm"])
    by_pair=defaultdict(list)
    for group,part in buckets.items():
        med={k:float(np.median(v)) for k,v in part.items()}
        for a,b in combinations(sorted(med),2):
            d=med[a]-med[b]
            c=d-offsets[str(a)]+offsets[str(b)]
            by_pair[f"{a}/{b}"].append({"session":group[0],"owner":group[1],"raw_gap_mm":abs(d),"corrected_gap_mm":abs(c)})
    return dict(by_pair)


def audit(source,v51,v6,v61,out):
    cfg=read_json(V61)
    protocol=read_json(PROTOCOL)
    parent,receipt,previous=read_frozen(v61,v6,v51)
    manifest,rows=read_samples(source,v6,{"training","calibration","evaluation"},with_labels=True)
    basis=np.array(parent["basis"])
    orientation=axis_receipt(v6.parent,rows)
    assert np.array_equal(basis,orientation["basis"])
    semseal=sealed(v51/"prediction_seal.json")
    for checkpoint in ("E1-61","R2-61"):
        p=v51/"models"/checkpoint
        meta=sealed(p/"frozen.json")
        check(p/"checkpoint.pt",manifest["semantic_checkpoints"][checkpoint])
        assert set(meta["roles"]["fitting"])==set(manifest["partition"]["training"])
        assert meta["roles"]["calibration"]==manifest["partition"]["calibration"]
    prior=parent["geometry_prior"]
    setting=parent["settings"]["G2"]["chosen"]["parameters"]
    medians=sealed(v61/"peak_diagnostic.json")
    check(v61/"prediction_seal.json",medians["prediction_seal_sha256"])
    base=sealed(v6/"I0-S.json")["selected"]["parameters"]
    v6_seal=sealed(v6/"prediction_seal.json")
    fitting,initial,rerun,digests={},{},{},{}
    for sid,r in rows.items():
        old=actor_inputs(v61,v51,receipt,semseal,sid)
        p,m=old["E1"],old["foreground"]
        reg=propose(r["xyz"],p,m,cfg,basis)
        y=r["instance"]
        if "region" in old:
            np.testing.assert_array_equal(old["region"],reg.point_region)
        part=r["row"]["role"]
        if part=="training":
            fitting[sid]=(r,p,m,reg,pair_features(reg))
            if "region" not in old:
                digests[sid]=file_sha256(v61/"fitting_semantics"/f"{sid}.npy")
        if part!="evaluation":
            _,_,peaks=profile(reg,setting,cfg)
            initial[sid]=peak_metrics(peaks,reference_medians(reg,y)[1],protocol["candidate_distance_mm"])
        if "region" not in old:
            continue
        pos,conf=semantic_geometry(r["xyz"],p,base)
        file=v6/"predictions"/f"I0-S-{sid}.npz"
        check(file,v6_seal["arms"]["I0-S"]["sessions"][sid]["sha256"])
        with np.load(file,allow_pickle=False) as z:
            np.testing.assert_array_equal(pos,z["instance"])
            np.testing.assert_allclose(conf,z["confidence"],rtol=0,atol=1.e-7)
        output={"I0-S":match_instances(y,pos,conf)}
        feature=pair_features(reg)
        for k in ("G1","G2"):
            pars=parent["settings"][k]["chosen"]["parameters"]
            result=decode(reg,feature,p,m,prior,pars,cfg,k)
            np.testing.assert_array_equal(result["instance"],old[k])
            np.testing.assert_allclose(result["confidence"],old[k+"_confidence"],rtol=0,atol=1.e-7)
            output[k]=match_instances(y,result["instance"],result["confidence"])
        output["G1-raw-density"]=match_instances(y,*raw_profile_control(reg,m,cfg,parent))
        for k,item in output.items():
            assert item["scores"]==previous["arms"][k]["sessions"][sid]["scores"],(sid,k)
        owners,truth_peaks=reference_medians(reg,y)
        labels,q,_=assign_regions(reg,truth_peaks,pair_scores(reg,feature,prior),prior,setting,"G2")
        op,oc,_=point_labels(reg,labels,q,m,cfg["minimum_instance_vertices"])
        output["Oracle"]=match_instances(y,op,oc)
        assert output["Oracle"]["scores"]==medians["sessions"][sid]["oracle_peaks_same_actor_proposals"]["scores"]
        rerun[sid]={k:a["scores"] for k,a in output.items()}
        print(sid,{k:v["scores"]["0.5"]["matches"] for k,v in output.items()},flush=True)
    fit=fitted_prior(fitting,cfg)
    assert fit==prior
    obs=offset_rows(fitting,cfg)
    d=distribution(obs,prior["offset"])
    cal=rows["s1365"]
    c=actor_inputs(v61,v51,receipt,semseal,"s1365")
    rr=propose(cal["xyz"],c["E1"],c["foreground"],cfg,basis)
    cal_obs=offset_rows({"s1365":(cal,c["E1"],c["foreground"],rr,None)},cfg)
    freeze(out/"audit.json",{"historical":rerun,"historical_proposals_and_assignments_exact":True,
           "orientation":orientation,"historical_fitting_prior_reproduced":True,"offset_distributions":d,"fitting_offset_rows":obs,
           "calibration_offset_rows":cal_obs,"cross_part_fitting":cross_part(obs,prior["offset"]),
           "cross_part_calibration":cross_part(cal_obs,prior["offset"]),"initial_candidates":initial,
           "fitting_probability_sha256":digests,"parent_calibration_sha256":file_sha256(v61/"calibration.json"),
           "protocol_sha256":file_sha256(PROTOCOL)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","v51","v6","v61","out"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    audit(a.source,a.v51,a.v6,a.v61,a.out)
