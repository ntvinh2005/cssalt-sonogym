"""Summarize anatomical identity, preservation, and registration receipts."""

from collections import Counter
from itertools import combinations
from math import ceil

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import sealed
from .stage1_landmark_v19_evaluate import boot, write_csv
from .stage1_landmark_v26 import phase_cases
from .stage1_landmark_v29 import ARMS, MODEL_SOURCE
from .stage1_landmark_v29_data import BASELINES
from .stage1_landmark_v81_data import receipt

DOLLARS = ("matched","part","side","level","part_side","lumbar","lumbar_den","full","full_den",
           "side_assigned","clustered","perfect_part","perfect_side","perfect_level","perfect_part_side",
           "perfect_part_level","perfect_side_level","partition_oracle","native","native_den","native_assigned",
           "sacrum_consumed","native_cluster_oracle","candidate_oracle","pool_with_baseline_oracle",
           "reference_transfer_agreement","reference_transfer_unavailable","side_correct_both_reference_domains",
           "side_wrong_when_reference_transfers_agree","side_mismatch_reference_transfer_disagrees")
CASE_STUDIES = ("s1372","s1391","s1123","s1379","s1233","s1395","s0762","s1405","s1374","s0928","s0727")


def stats(rows, comparator, cfg):
    keys = [k for k in DOLLARS if all(k in x for _, x in rows)]
    values = {k:sum(x[k] for _,x in rows) for k in keys}
    fractions = sorted(x["lumbar"]/x["lumbar_den"] for _,x in rows)
    size = values["lumbar_den"]
    values.update(anatomies=len(rows),pooled=values["lumbar"]/size,macro=float(np.mean(fractions)),
                  worst=min(fractions),median=float(np.median(fractions)),
                  tail=float(np.mean(fractions[:ceil(len(rows)/4)])),
                  native_accuracy=values["native"]/values["native_den"],
                  part_conditional=values["part"]/max(1,values["matched"]),
                  side_conditional=values["side"]/max(1,values["matched"]),
                  level_conditional=values["level"]/max(1,values["matched"]),
                  below20=sum(5*x["lumbar"]<x["lumbar_den"] for _,x in rows))
    values.update({f"above{t}":sum(100*x["lumbar"]>t*x["lumbar_den"] for _,x in rows) for t in (70,75,80,85,90)})
    values["weighted_counts"] = {k:dict(sum((Counter(x[k]) for _,x in rows),Counter()))
                                  for k in ("intersections","confusion","side_errors")}
    b = {"bootstrap_draws":cfg["bootstrap"]["draws"],"bootstrap_seed":cfg["bootstrap"]["seed"]}
    for label,c in comparator.items():
        before = [c[sid] for sid,_ in rows]
        after = [x for _,x in rows]
        for scope in ("full","lumbar"):
            delta = [x[scope]-old[scope] for x,old in zip(after,before,strict=True)]
            values[f"{label}_{scope}_gain"] = sum(delta)
            values[f"{label}_{scope}_paired_pooled_ci"] = boot(list(zip(delta,[x[scope+"_den"] for x in after],strict=True)),b)
            if all(f"vs_{label}" in x for x in after):
                kept = sum(x[f"vs_{label}"][scope]["preserved"] for x in after)
                damage = sum(x[f"vs_{label}"][scope]["damaged"] for x in after)
                values[f"{label}_{scope}_preservation"] = kept/max(1,kept+damage)
                values[f"{label}_{scope}_damaged"] = damage
                values[f"{label}_{scope}_gained"] = sum(x[f"vs_{label}"][scope]["gained"] for x in after)
        values[f"{label}_catastrophes"] = [sid for (sid,x),old in zip(rows,before,strict=True)
                                            if 5*x["lumbar"]<x["lumbar_den"]<=5*old["lumbar"]]
        values[f"{label}_improved_anatomies"] = sum(x["lumbar"]>old["lumbar"] for x,old in zip(after,before,strict=True))
        strong, pp = cfg["promotion"]["strong_case_threshold_percent"],cfg["promotion"]["strong_case_max_loss_pp"]
        values[f"{label}_strong_damage"] = [sid for (sid,x),old in zip(rows,before,strict=True) if
                           100*old["lumbar"]>=strong*x["lumbar_den"] and 100*(old["lumbar"]-x["lumbar"])>pp*x["lumbar_den"]]
    if "instance" in rows[0][1]:
        for key in ("reference","matched_50","matched_75","fragmented","merged","clusters","tiny","singletons",
                    "covered_points","reference_points","duplicate_excess_substantial"):
            values["instance_"+key] = sum(x["instance"][key] for _,x in rows)
        for cls in ("TP","SAP","SP","Sacrum"):
            part = ("TP","SAP","SP","Sacrum").index(cls)
            g = [x["semantic"]["parts"][part] for _,x in rows]
            tp,fp,fn = [sum(r[k] for r in g) for k in ("tp","fp","fn")]
            values[f"{cls}_F1"] = 2*tp/max(1,2*tp+fp+fn)
            values[f"{cls}_precision"] = tp/max(1,tp+fp)
            values[f"{cls}_recall"] = tp/max(1,tp+fn)
            values[f"{cls}_IoU"] = tp/max(1,tp+fp+fn)
        old = comparator["A0"]
        diff = [x["selected_anchor_error_mm"]-old[sid]["selected_anchor_error_mm"] for sid,x in rows
                if x["selected_anchor_error_mm"] is not None and old[sid]["selected_anchor_error_mm"] is not None]
        values["anchor_max_error_increase_mm"] = max(diff,default=0.)
        values["lost_anchors"] = sum(x["selected_anchor_mm"] is None and old[sid]["selected_anchor_mm"] is not None
                                      for sid,x in rows)
    return values


def graph_receipts(out, model, fold, sid):
    c = sealed(out/"actor"/model/fold/f"{sid}.json")
    status = {arm:{k:x[k] for k in ("selected","reason","absolute","accepted","guard")}
              for arm,x in c["alternatives"].items()}
    rows = []
    for arm,data in c["alternatives"].items():
        for k,x in enumerate(data["trials"]):
            time = x["iterations"]
            theta = x["theta"]
            rows.append({"model":model,"fold":fold,"sid":sid,"arm":arm,"initialization":k,
                 "selected":k==data["selected"],"reason":data["reason"],"accepted":data["accepted"],
                 "guard":data["guard"],"anchor":x["start"]["anchor"],"mode":x["start"]["mode"],
                 "energy":x["objective"]["total"],"fit_z_mm":theta[8],"axial_scale":theta[1],
                 "transverse_scale":theta[2],"l5_translation_mm":theta[0]-x["start"]["s"],
                 "level_shift_mm":max(map(abs,theta[3:8])),
                 "semantic_energy":x["objective"]["semantic"],"geometry_energy":x["objective"]["geometry"],
                 "topology_energy":x["objective"]["topology"],"anchor_energy":x["objective"]["anchor"],
                 "deformation_energy":x["objective"]["deformation"],"null_energy":x["objective"]["null"],
                 "iterations":len(time),"seconds":sum(t["seconds"] for t in time),
                 "certified":sum(t["certified"] for t in time),"time_limit":sum(t["status"]==1 for t in time),
                 "incumbents":sum(t.get("incumbent",True) for t in time),
                 "worst_gap":max((t["gap"] for t in time if t["gap"] is not None),default=None),
                 "last_gap":time[-1]["gap"],"job":c["job"]})
    return status,rows


def advancement(table,cfg):
    results = {}
    p = cfg["promotion"]
    for model in cfg["experimental_models"]:
        results[model] = {}
        for arm in ("A1","A2","A3","A4","A4G"):
            m = table[model,arm,"all"]
            baseline = table[model,"A0","all"]
            hist = [table[model,arm,c] for c in ("calibration","retrospective")]
            criteria = {"joint_gain":m["A0_lumbar_gain"]>=p["minimum_gain"],
                        "multiple_anatomies":m["A0_improved_anatomies"]>=p["minimum_improved_anatomies"],
                        "above_E0":m["E0_lumbar_gain"]>0,
                        "lower_tail":m["tail"]>baseline["tail"],
                        "positive_paired_lower_bound":m["E0_lumbar_paired_pooled_ci"][0]>0,
                        "full_and_lumbar_preservation":min(m[f"{ref}_{key}_preservation"]
                            for ref in ("A0","E0") for key in ("full","lumbar"))>=p["preservation"],
                        "zero_catastrophes":not any(m[f"{ref}_catastrophes"] for ref in ("A0","E0")),
                        "historical":all(x[f"{ref}_lumbar_gain"]>=-p["historical_max_joint_loss"]
                                         for x in hist for ref in ("A0","E0")),
                        "strong_cases":not any(m[f"{ref}_strong_damage"] for ref in ("A0","E0")),
                        "sacrum_anchor":not m["lost_anchors"] and m["sacrum_consumed"]==0 and
                        m["anchor_max_error_increase_mm"]<=p["max_anchor_error_increase_mm"]}
            results[model][arm] = {"criteria":criteria,"end_to_end":all(criteria.values())}
    return results


def summarize(root,out,plan,cfg):
    _ = root
    targets = phase_cases(plan,"held")
    baseline = {sid:sealed(out/"baseline"/f"{sid}.json")["metrics"] for _,sid in targets}
    held = {}
    solvers,cases,oracle,preservation_rows = [],[],[],[]
    for model in cfg["experimental_models"]:
        for fold,sid in targets:
            row = sealed(out/"evaluator"/model/fold/f"{sid}.json")
            held[model,sid] = row["scores"]
            status,run = graph_receipts(out,model,fold,sid)
            solvers.extend(run)
            for arm,score in row["scores"].items():
                record = {"model":model,"arm":arm,"fold":fold,"sid":sid,"cohort":row["cohort"]}
                cases.append({**record,**{k:score.get(k) for k in DOLLARS},
                      "joint_pct":100*score["lumbar"]/score["lumbar_den"],"seconds":row["seconds"],
                      "strict50":score["instance"]["matched_50"],"strict75":score["instance"]["matched_75"],
                      "fragmented":score["instance"]["fragmented"],"clusters":score["instance"]["clusters"],
                      "tiny":score["instance"]["tiny"], "anchor_mm":score["selected_anchor_mm"],
                      "anchor_error_mm":score["selected_anchor_error_mm"],
                      **{k:v for k,v in status.get(arm,{}).items()},
                      **{f"side_{k}":v for k,v in score["side_errors"].items()},
                      **{f"intersection_{k}":score["intersections"].get(k,0) for k in (f"{i:03b}" for i in range(8))},
                      **{f"{key}_{scope}_{g}":n for key in ("A0","E0","R2")
                      for scope,values in score[f"vs_{key}"].items() for g,n in values.items()}})
                for ref in ("A0","E0","R2"):
                    for scope,v in score[f"vs_{ref}"].items():
                        preservation_rows.append({**record,"comparator":ref,"scope":scope,**v})
                for t in score.get("candidate_grades",[]):
                    oracle.append({**record,**t})
    for _,sid in targets:
        for arm,score in baseline[sid].items():
            cases.append({"model":"baseline","arm":arm,"sid":sid,"cohort":plan["cases"][sid]["cohort"],
                          **{k:score.get(k) for k in DOLLARS},
                          "joint_pct":100*score["lumbar"]/score["lumbar_den"],
                          **{f"side_{k}":v for k,v in score["side_errors"].items()},
                          **{f"intersection_{k}":score["intersections"].get(k,0) for k in (f"{i:03b}" for i in range(8))}})
    table = {}
    for cohort in (*cfg["cohorts"],"all"):
        ids = [sid for _,sid in targets if cohort=="all" or plan["cases"][sid]["cohort"]==cohort]
        cmp = {a:{s:baseline[s][a] for s in ids} for a in ("E0","R2")}
        for arm in BASELINES:
            table["baseline",arm,cohort] = stats([(s,baseline[s][arm]) for s in ids],cmp,cfg)
        for model in cfg["experimental_models"]:
            comp = {**cmp,"A0":{s:held[model,s]["A0"] for s in ids}}
            for arm in ARMS:
                table[model,arm,cohort] = stats([(s,held[model,s][arm]) for s in ids],comp,cfg)
    results = out/"results"
    results.mkdir(exist_ok=True)
    rows = [{"model":model,"arm":arm,"cohort":c,**v} for (model,arm,c),v in table.items()]
    confusion = []
    for row in rows:
        for name,ls in row["weighted_counts"].items():
            for key,value in ls.items():
                confusion.append({k:row[k] for k in ("model","arm","cohort")} | {"kind":name,"cell":key,"count":value})
    fitting = sealed(out/"frame_selection.json")
    comparisons = []
    for route in fitting["routes"]:
        for arm in ("A3","A4"):
            candidates = route["scores"][arm].get("registration_diagnostics",[])
            anchored = [r for r in candidates if r["anchor"] is not None]
            for a,b in combinations(anchored,2):
                comparisons.append({"fold":route["fold"],"sid":route["sid"],"arm":arm,
                    "energy_delta":a["energy"]-b["energy"],"joint_delta":a["joint"]-b["joint"],
                    "higher_quality_at_lower_energy":(a["energy"]-b["energy"])*(a["joint"]-b["joint"])<0})
    for name,data in (("per_anatomy",cases),("per_cohort",rows),("error_decomposition",confusion),
                      ("template_solves",solvers),("joint_candidates",oracle),("preservation",preservation_rows),
                      ("fitting_discrimination",comparisons)):
        write_csv(results/f"{name}.csv",data)
    worst = sorted(((s,baseline[s]["V27"]["lumbar"]/baseline[s]["V27"]["lumbar_den"]) for _,s in targets),
                   key=lambda item:item[1])[:10]
    decision = advancement(table,cfg)
    receipt(results/"summary.json",{"cohorts":rows,"decision":decision,"worst_primary":worst,
                 "diagnostic_cases":CASE_STUDIES,"baseline":file_sha256(out/"baseline_verified.json"),
                 "frame_selection":file_sha256(out/"frame_selection.json"),"fits":len(fitting["routes"]),
                 "comparisons":comparisons})
    print("Computed reports",len(cases),len(table),len(solvers),flush=True)
