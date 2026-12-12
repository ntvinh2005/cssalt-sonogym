"""Evaluate Model C, observability, ideal landmarks and perturbations on sealed R2 maps."""

import argparse
from collections import Counter
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v138_run import config
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, parameter_source
from .stage1_landmark_v19_evaluate import COMPARISONS, SCOPES, boot, case_catastrophe, summarize, write_csv
from .stage1_landmark_v20_evaluate import binary_stats
from .stage1_landmark_v21 import ACTUAL, PROTOCOL, card_edges, scene, s1_associations
from .stage1_landmark_v21_factors import candidate_evidence, legacy, pick, shifted, structured
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_transition_v152_data import CASE_LABELS, SPEC
from .stage1_transition_v152_evaluate import AXIS, average_precision, held_prediction, localization, recognition
from .stage1_transition_v152_model import load_case, observation_filter, projected


ORACLES = ("O1", "O1-lumbar", "O2", "O2-U3", "O2-score", "O3", "O3-score", "O4", "O4-local",
           "O5-ideal", "O5-observed")
ARMS = (*ACTUAL,*ORACLES)
PAIR_STRATA = ("all","identical_support","uniform_shift","relative_grouping","different_l5",
               "outside_l5","addition_only","reassignment","removal")


def detector_reproduction(root,out,cfg):
    src = root / cfg["detector"]
    frozen = sealed(src/"inference_freeze.json")
    old_eval = sealed(src/"evaluator.json")
    lineage = sealed(out/"detector_lineage.json")
    spec = read_json(SPEC)
    arms = {}
    localization_rows = []
    for arm in ("C1","C2"):
        checkpoint = lineage["arms"][arm]
        config_rows = {"complete":[], "full":[]}
        comparison = {}
        points = {"L5":[], "S1":[], "midpoint":[]}
        for sid in lineage["split"]["held"]:
            # V15.2 image arrays are only loaded for replaying the historical evaluator.
            a = load_case(src,sid,True)
            pred = held_prediction(src,frozen,arm,sid)
            recorded = sealed(src/"actor"/f"{sid}.json")["arms"][arm]["measurement"]
            region = sealed(root/cfg["v150"]/"observability"/sid/"inventory.json")["reference_support"]
            comparison[sid] = {}
            for scope in ("complete","full"):
                complete = scope=="complete"
                scored = recognition(a,pred,checkpoint["threshold"],complete)
                local = localization(a,pred,checkpoint["threshold"],spec,recorded,region,complete)
                old = old_eval["cases"][sid]
                if json_value(scored)!=old["recognition"][arm][scope] or json_value(local)!=old["localization"][arm][scope]:
                    raise ValueError(f"Historical Model C evaluator differs {sid}/{arm}/{scope}")
                comparison[sid][scope] = {**scored,"location":local}
                eligible = (a["category"] != 0)
                if complete:
                    eligible &= (a["windows"][:,0]>=0)&np.isfinite(pred["score"])
                config_rows[scope].append((a["category"][eligible]==1,np.nan_to_num(pred["score"][eligible],nan=-1)))
            mask = observation_filter(pred,checkpoint["threshold"],spec) & (a["category"]==1)
            e = (projected(a,pred["uv"])[mask]-a["xyz"][mask])*AXIS
            for name,q in zip(points,(e[:,0],e[:,1],e.mean(1)),strict=True):
                points[name].extend(q)
            location= comparison[sid]["full"]["location"]
            for name,row in location["errors"].items():
                world=row["world_cranial_lateral_posterior_mm"]
                localization_rows.append({"sid":sid,"arm":arm,"target":name,"center_mm":location.get("center_error_mm"),
                                         "availability":recorded["reason"], **(world or {})})
        totals = {}
        for scope,rows in config_rows.items():
            ap = average_precision(*[np.concatenate(x) for x in zip(*rows,strict=True)])
            archived = old_eval["recognition"][arm][scope]
            np.testing.assert_allclose(ap,archived["pooled_AP"],rtol=1e-12)
            confusions={}
            for c in CASE_LABELS:
                confusions[c] = {k:sum(comparison[s][scope]["counts"][c][k] for s in comparison)
                                 for k in ("total","inferred","detected")}
            totals[scope] = {**archived,"confusions":confusions}
        from .stage1_transition_v152_evaluate import error_stats
        arms[arm] = {"totals":totals,"cases":comparison,
                      "pooled_errors_mm":{name:error_stats(np.asarray(q)) for name,q in points.items()}}
    historical = {k:old_eval["numbering"][k] for k in ("B0","B2/U2/5","B2/U3/5","B3/U3/5")}
    write_csv(out/"detector_localization.csv",localization_rows)
    receipt(out/"detector_reproduction.json",{"arms":arms,"legacy_numbering":historical,
            "source_sha256":file_sha256(src/"evaluator.json"),"job":os.getenv("SLURM_JOB_ID")})
    print("Reproduced frozen C1/C2 recognition and localization",flush=True)


def visibility(root,cfg,sid,fit):
    old_path = root/cfg["v150"]/"observability"/sid/"inventory.json"
    old=sealed(old_path)
    path=root/cfg["v154"]/"annotations"/f"{sid}.json"
    annotation=sealed(path)
    check(old_path,annotation["old_inventory_sha256"])
    check(path.with_suffix(".npz"),annotation["arrays_sha256"])
    a=npz(path.with_suffix(".npz"))
    fov,first,echo,qualified=(a["status"][:,0]>=k for k in (3,4,5,6))
    np.testing.assert_array_equal(a["frame"],[f["frame"] for f in old["frames"]])
    frames=[r for r,m in zip(old["frames"],qualified,strict=True) if m]
    cells=set()
    for f in frames:
        beam=np.asarray(f["rotation"])[:,2]
        angles=[np.arctan2(beam[1],beam[0]),np.arcsin(np.clip(beam[2],-1,1))]
        cells.add(tuple(np.r_[np.floor(np.asarray(f["origin_mm"])/8),np.floor(np.asarray(angles)/np.deg2rad(12))]))
    region=old["reference_support"]
    ideal = structured(a["geometry_27"]*AXIS,region["half_extent_robot_mm"],fit["fit_endpoint_offset"],
                       center=np.asarray(region["center_robot_mm"])*AXIS) if region is not None else None
    local=structured(a["xyz"][qualified,0]*AXIS,fit["fitting_extent"],fit["fit_endpoint_offset"],
                     lanes=a["lane"][qualified],minimum_lanes=cfg["minimum_observed_lanes"])
    competing = structured(a["geometry_28"]*AXIS,fit["fitting_extent"],fit["fit_endpoint_offset"])
    q=a["xyz"][qualified,0]
    result = {"frames":len(qualified),"legacy_fov":old["counts"]["fov"],"strict_fov":int(fov.sum()),
              "first_hit":int(first.sum()),"echo":int(echo.sum()),"qualified":int(qualified.sum()),
              "competing_gap_frames":int((a["status"][:,1:]==6).any(1).sum()),
              "ambiguous_pairs":int((a["status"][:,0]==5).sum()),"lane_frames":dict(Counter(a["lane"][qualified])),
              "view_cells_8mm_12deg":len(cells),"observed_extent_mm":np.ptp(q.reshape(-1,3),axis=0) if len(q) else None,
              "local_minus_full_center_mm":local["center"]-ideal["center"] if local and ideal else None,
              "proxy_annotations_sha256":annotation["arrays_sha256"],"visibility_sha256":file_sha256(old_path)}
    if len(q):
        result["observed_frames"]=a["frame"][qualified]
        result["observed_uv"]=a["uv"][qualified,0]
    return result,ideal,local,competing


def pair_table(old,pool,signals):
    result=[]
    for row in old["pairs"]:
        left,right = [pool[row[k]] for k in ("left","right")]
        common = left.keys() & right.keys()
        a = {i for i,l in left.items() if l==5}
        b = {i for i,l in right.items() if l==5}
        pa,pb=(signals[k] for k in (row["left"],row["right"]))
        families=pa["family"].keys() & pb["family"].keys()
        shifts={right[i]-left[i] for i in common}
        value=float(np.mean([pa["family"][p]-pb["family"][p] for p in families])) if len(families)>=2 else None
        result.append({"left":row["left"],"right":row["right"],"common_delta":row["common_delta"],
                       "complete_delta":row["complete_delta"],"all":True,"identical_support":left.keys()==right.keys(),
                       "uniform_shift":row["exact_shift"],"relative_grouping":len(shifts)>1,"different_l5":a!=b,
                       "outside_l5":any(left.get(i)!=right.get(i) for i in (left.keys()|right.keys())-(a|b)),
                       "addition_only":not any(shifts) and (left.keys()<right.keys() or right.keys()<left.keys()),
                       "reassignment":any(shifts),"removal":left.keys()-right.keys()!=set() or right.keys()-left.keys()!=set(),
                       "landmark_families":sorted(families),
                       "margins":{"V20":row["margins"]["N1"],"S2":row["margins"]["S2"],"C1":value}})
    return result


def evaluate_case(root,out,cfg,sid,v17):
    start=perf_counter()
    v20,_,card,stage,pool,nodes,scores,_,stamp=scene(root,cfg,sid)
    current=sealed(out/"actor"/f"{sid}.json")
    check(PROTOCOL,current["protocol"])
    if current["v20_actor"]!=stamp:
        raise ValueError("R2 seal mismatch")
    old=sealed(root/cfg["v20"]/"evaluator"/f"{sid}.json")
    if old["actor_sha256"]!=stamp or old["pool_oracle"]!=max(v["native"] for v in old["candidate_metrics"].values()):
        raise ValueError("Frozen R2 native oracle changed")
    source=root/cfg["v19"]/"evaluator"/f"{sid}.json"
    previous=sealed(source)
    if old["perfect"]!=previous["perfect"] or old["candidate_metrics"]!=previous["candidate_metrics"]:
        raise ValueError("Frozen R2 cluster oracle changed")
    fit=sealed(out/"bridge"/f"{stage}.json")
    vis,ideal,local,wrong=visibility(root,cfg,sid,fit)
    poses=card_edges(card)
    base=current["choices"]["O0"]
    prior=parameter_source(root,v17,stage,"R2")[0]["prior"]
    maximum=config()[2]["absolute_anchor_limit"]
    estimates={}
    def land(obs,mode,perturb=False):
        return candidate_evidence(pool,base,nodes,fit["offsets"],obs,mode,cfg,edges=poses,perturb=perturb)
    choices=dict(current["choices"])
    choices["Sacrum-only"]=v20["ranks"]["S5"][0]
    choices["O1"]=old["oracle_id"]
    get=lambda i:old["candidate_metrics"][str(i)]
    choices["O1-lumbar"]=max(pool,key=lambda i:(get(i)["lumbar"],-i))
    for source,obs in (("ideal",ideal),("observed",local)):
        legacy_ids,replay=legacy(pool,base,nodes,fit["offsets"],obs,cfg["longitudinal_uncertainty_mm"],prior,maximum,scores)
        arm="O2" if source=="ideal" else "O3"
        estimates[source]={"legacy":replay,"mid":land(obs,"mid"),"two":land(obs,"two"),"local":land(obs,"local")}
        choices[arm]=legacy_ids["U2"]
        if source=="ideal":
            choices["O2-U3"]=legacy_ids["U3"]
        choices[arm+"-score"]=pick(estimates[source]["mid"],base,cfg)
        choices["O4" if source=="ideal" else "O4-local"]=pick(
            estimates[source]["two" if source=="ideal" else "local"],base,cfg)
        compatible=[k for k,p in estimates[source]["two" if source=="ideal" else "local"].items() if p["compatible"]]
        # A separate no-landmark stratum preserves the interpretation of O5.
        ceiling=max(compatible,key=lambda k:(get(k)["native"],-k),default=None)
        choices[f"O5-{source}"]=ceiling if ceiling is not None else base
        estimates[source]["ceiling_candidate"]=ceiling
        estimates[source]["compatible_candidates"]=compatible
        estimates[source]["compatible_lumbar_candidate"]=max(compatible,key=lambda k:(get(k)["lumbar"],-k),default=None)
    sensitivity={}
    for axis,name in enumerate(("cranial","lateral","posterior")):
        for d in cfg["perturbations_mm"]:
            if d==0 and axis!=0:
                continue
            obs=shifted(ideal,np.eye(3)[axis]*d)
            terms=land(obs,"two",perturb=True)
            sensitivity[f"{name}/{d:+}"]={"unrestricted":pick(terms,base,cfg),"guarded":pick(terms,base,cfg,guarded=True)}
    wrong_terms=land(wrong,"two",perturb=True)
    wrong_pick=pick(wrong_terms,base,cfg)
    wrong_verified=pick(wrong_terms,base,cfg,guarded=True)
    sensitivity["wrong_L4-L5"]={"unrestricted":wrong_pick,"guarded":wrong_verified}
    for name in ("missing_L5","missing_S1","one_lane"):
        sensitivity[name]={"unrestricted":base,"guarded":base}
    nominal=choices["O4"]
    nominal_verified=sensitivity["cranial/+0"]["guarded"]
    sensitivity["competing_modes"]={"unrestricted":nominal,
          "guarded":nominal_verified if ideal and wrong and nominal_verified==wrong_verified else base}
    num={"sid":sid,"cohort":old["cohort"],"visibility":vis,"landmark_available":current["structured"] is not None,
         "detector_scope":current["detector"]["scope"],"actor_sha256":file_sha256(out/"actor"/f"{sid}.json"),
         "seconds":perf_counter()-start}
    for k in ("denominators","comparators","baseline","shared_same","perfect","pool_oracle"):
        num[k]=old[k]
    def metrics(i):
        result=get(i)
        return {"id":i,**result,"native_regret":old["pool_oracle"]-result["native"],
                "top3":result["native"],"top5":result["native"],"rank_best":None,
                "newly_catastrophic":{c:case_catastrophe(result,{"fixed_lumbar":old["baseline"][c]["lumbar"]},
                                                         old["denominators"]["lumbar"],.2) for c in COMPARISONS}}
    num["selection"]={k:metrics(i) for k,i in choices.items()}
    num["sensitivity"]={k:{t:metrics(i) for t,i in v.items()} for k,v in sensitivity.items()}
    num["geometry"]={"ideal":ideal,"observed":local}
    num["origins"]={"O2":s1_associations(ideal,card["anchors"]),"O3":s1_associations(local,card["anchors"])}
    num["correspondence"]=estimates
    local_signals=current["landmark_scores"]["local"]
    num["pairs"]=pair_table(old,pool,{int(k):v for k,v in local_signals.items()})
    num["reassignment"]=[]
    if current["detector"]["scope"]=="held":
        for row in old["events"]:
            if row["event"]!="reassigned" or row["success"] is None:
                continue
            entry=local_signals[str(row["candidate"])]
            path=entry["paths"].get(str(row["node"]))
            num["reassignment"].append({"node":row["node"],"candidate":row["candidate"],
                "truth":row["success"],"margin":entry["robust_gain"] if path and entry["compatible"] else None,
                "S2":row["S2"],"V20":row["robust"]})
    receipt(out/"evaluator"/f"{sid}.json",num)
    print(sid,vis["qualified"],choices,flush=True)


def summarize_pairs(rows,cfg):
    output=[]
    for target in ("common_delta","complete_delta"):
        for stratum in PAIR_STRATA:
            subset=[[p for p in row["pairs"] if p[stratum] and abs(p[target])>=cfg["minimum_pair_native_difference"]]
                    for row in rows]
            relevant=sum(map(len,subset))
            paired=[[p for p in rr if p["margins"]["C1"] is not None] for rr in subset]
            usable=[rr for rr in paired if rr]
            used=sum(map(len,usable))
            for method in ("S2","V20","C1"):
                per=[]
                ties=0
                confident_wrong=0
                for rr in usable:
                    margins=np.array([p["margins"][method]*np.sign(p[target]) for p in rr])
                    baseline=np.array([p["margins"]["S2"]*np.sign(p[target]) for p in rr])
                    accuracy=lambda a: ((a>1e-9)+.5*(abs(a)<=1e-9)).mean()
                    per.append((accuracy(margins),accuracy(baseline),len(rr)))
                    ties+=int((abs(margins)<=1e-9).sum())
                    confident_wrong+=int((margins < -cfg["minimum_landmark_gain"]).sum())
                output.append({"target":target,"stratum":stratum,"method":method,"eligible":relevant,"used":used,
                               "anatomies":len(usable),"available":used/relevant if relevant else None,
                               "macro":float(np.mean([p for p,q,n in per])) if per else None,
                               "pooled":sum(p*n for p,q,n in per)/used if used else None,"ties":ties,
                               "delta_s2_ci":boot([(p-q,1) for p,q,n in per],cfg),
                               "incorrect_confident":confident_wrong if method=="C1" else None,
                               "sample_gate":len(usable)>=cfg["minimum_discrimination_anatomies"]})
    return output


def compact_scope(name,rows,cfg):
    if not rows:
        return []
    totals=summarize(rows,cfg,ARMS)
    return [{"cohort":name,"arm":method,**{k:v for k,v in t.items() if k not in COMPARISONS},
             **{f"{c}_{s}_{k}":v for c in COMPARISONS if c in t for s in SCOPES for k,v in t[c][s].items()},
             **{f"{c}_catastrophes":t[c]["catastrophes"] for c in COMPARISONS if c in t}}
            for method,t in totals.items()]


def bottlenecks(rows,out):
    detector=sealed(out/"detector_reproduction.json")["arms"]["C1"]["cases"]
    results=[]
    for r in rows:
        sid=r["sid"]
        a=sealed(out/"actor"/f"{sid}.json")
        m=r["selection"]
        local=a["landmark_scores"]["local"][str(m["joint"]["id"])]
        history=detector.get(sid,{}).get("full",{})
        available=int(r["geometry"]["observed"] is not None)
        ceiling=m["O1-lumbar"]["lumbar"]-m["O0"]["lumbar"]
        cluster_gap=r["perfect"]-r["pool_oracle"]
        trace=[]
        if ceiling<=2:
            trace.append("little fixed lumbar headroom")
        if not available:
            trace.append("insufficient echo-qualified multi-lane support")
        if not r["correspondence"]["ideal"]["compatible_candidates"]:
            trace.append("no ideal-compatible maps under the fitted correspondence")
        if cluster_gap>=100:
            trace.append("candidate availability gap")
        if r["detector_scope"]!="held":
            trace.append("no compatible held detector evaluation")
        elif not a["structured"]:
            trace.append(a["detector"]["availability"])
        if m["joint"]["lumbar"]>m["O0"]["lumbar"] and m["E5"]["id"]==m["O0"]["id"]:
            trace.append("joint benefit blocked by evidence or path guard")
        if not trace:
            trace.append("landmark score and candidate grouping need separate inspection")
        results.append({"anatomy":sid,"flags":"; ".join(trace),"echo_qualified":r["visibility"]["qualified"],
                        "independent_lanes":len(r["visibility"]["lane_frames"]),
                        "detector_scope":r["detector_scope"],"detector_true_positive_frames":history.get("true_positive"),
                        "detector_center_error_mm":history.get("location",{}).get("center_euclidean_mm"),
                        "cluster_minus_candidate_native":cluster_gap,"lumbar_headroom":ceiling,
                        "joint_candidate":m["joint"]["id"],"joint_net_lumbar":m["joint"]["lumbar"]-m["O0"]["lumbar"],
                        "joint_robust_margin":local["robust_gain"],"associated_l5":local["supported_l5"],
                        "joint_unsupported_changes":sum(path is None for path in local["paths"].values()),
                        "final_gain":m["E5"]["vs_same"]["lumbar"]["gained"],
                        "final_damage":m["E5"]["vs_same"]["lumbar"]["damaged"]})
    return results


def summarize_run(out,cfg):
    rows=[sealed(p) for p in sorted((out/"evaluator").glob("s*.json"))]
    if len(rows)!=44 or sum(r["visibility"]["frames"] for r in rows)!=37405:
        raise ValueError("V21 did not account for all 44 aligned scans and 37,405 frames")
    scopes={"D28":[r for r in rows if r["cohort"]=="D28"],"all_44":rows,
            "calibration":[r for r in rows if r["cohort"]=="calibration"],
            "retrospective":[r for r in rows if r["cohort"]=="retrospective"],
            "detector_held":[r for r in rows if r["detector_scope"]=="held"]}
    all_totals=[entry for name, rr in scopes.items() for entry in compact_scope(name,rr,cfg)
                if name=="detector_held" or entry["arm"] not in ACTUAL[5:]]
    d28={r["arm"]:r for r in all_totals if r["cohort"]=="D28"}
    if [d28[k]["native"] for k in ("O0","S2","F4","S6","O1")]!=[28652,29821,27398,28674,32040]:
        raise ValueError("V21 baseline comparator reproduction differs")
    paired=summarize_pairs(scopes["detector_held"],cfg)
    event=[]
    for r in scopes["detector_held"]:
        use=[q for q in r["reassignment"] if all(q[k] is not None for k in ("margin","S2","V20"))]
        for arm,cut in (("margin",cfg["minimum_landmark_gain"]),("S2",0.),("V20",.04)):
            event.append({"anatomy":r["sid"],"arm":arm,"available":len(use),"eligible":len(r["reassignment"]),
                          **binary_stats([q["truth"] for q in use],[q[arm] for q in use],cut)})
    candidates=[]
    for r in rows:
        for name,q in r["selection"].items():
            candidates.append({"sid":r["sid"],"cohort":r["cohort"],"detector_scope":r["detector_scope"],
                               "local_available":r["geometry"]["observed"] is not None,
                               "ideal_compatible_count":len(r["correspondence"]["ideal"]["compatible_candidates"]),
                               "observed_compatible_count":len(r["correspondence"]["observed"]["compatible_candidates"]),
                               "arm":name,"candidate":q["id"],**{s:q[s] for s in ("native","full","lumbar","native_assigned","native_regret")},
                               **{f"{s}_den":v for s,v in r["denominators"].items()},
                               **{f"{c}_{s}_{k}":v for c in COMPARISONS for s in SCOPES for k,v in q[c][s].items()}})
    vis=[{"sid":r["sid"],"cohort":r["cohort"],"geometry":r["geometry"]["ideal"] is not None,
          "model_c_eligible":r["detector_scope"]=="held","model_c_localized":r["landmark_available"],
          **{k:v for k,v in r["visibility"].items() if k not in ("observed_frames","observed_uv")}} for r in rows]
    stress=[]
    for name in rows[0]["sensitivity"]:
        for mode in ("unrestricted","guarded"):
            for cohort in ("D28","all_44"):
                subset=scopes[cohort]
                z=[r["sensitivity"][name][mode] for r in subset]
                stress.append({"test":name,"mode":mode,"cohort":cohort,
                               "changed":sum(a["id"]!=r["selection"]["O0"]["id"] for a,r in zip(z,subset,strict=True)),
                               "native":sum(a["native"] for a in z),"full":sum(a["full"] for a in z),
                               "lumbar":sum(a["lumbar"] for a in z),"regret_native":sum(a["native_regret"] for a in z),
                               "gain_lumbar":sum(a["vs_same"]["lumbar"]["gained"] for a in z),
                               "damage_lumbar":sum(a["vs_same"]["lumbar"]["damaged"] for a in z),
                               "catastrophes":[r["sid"] for a,r in zip(z,subset,strict=True) if a["newly_catastrophic"]["vs_same"]]})
    ceilings={}
    for name,group in scopes.items():
        ceilings[name]={}
        for scope in ("ideal","observed"):
            actually=[(r,r["correspondence"][scope]["ceiling_candidate"]) for r in group
                      if r["correspondence"][scope]["ceiling_candidate"] is not None]
            ceilings[name][scope]={"compatible_anatomies":len(actually),
                    "unrestricted_native_on_same_anatomies":sum(r["pool_oracle"] for r,k in actually),
                    "compatible_native":sum(r["selection"][f"O5-{scope}"]["native"] for r,k in actually),
                    "native_den":sum(r["denominators"]["native"] for r,k in actually)}
    folder=out/"results"
    folder.mkdir(exist_ok=True)
    for name, values in (("per_cohort",all_totals),("per_anatomy",candidates),("observability",vis),
                         ("pairs",paired),("reassignment",event),("sensitivity",stress),("bottlenecks",bottlenecks(rows,out))):
        write_csv(folder/f"{name}.csv",values)
    receipt(folder/"summary.json",{"totals":all_totals,"pairs":paired,"stress":stress,"ceilings":ceilings,
            "visibility":{k:{n:sum(r["visibility"][n] for r in rr) for n in
                         ("frames","legacy_fov","strict_fov","first_hit","echo","qualified","competing_gap_frames")}
                         for k,rr in scopes.items()},
            "reassignment":event,"actor_counts":{n:sum(sealed(p)["graph_counts"][n] for p in (out/"actor").glob("s*.json"))
                            for n in ("maps","nodes","edges")},"job":os.getenv("SLURM_JOB_ID")})
    print("Completed V21 evaluation and sensitivity tables",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("detector","cases","summarize"))
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    settings=read_json(PROTOCOL)
    if args.action=="detector":
        detector_reproduction(args.root,args.out,settings)
    elif args.action=="summarize":
        summarize_run(args.out,settings)
    else:
        _,v17,manifest=inputs(args.root,V18)
        for sid in sorted(manifest["cases"])[args.shard::args.workers]:
            evaluate_case(args.root,args.out,settings,sid,v17)
