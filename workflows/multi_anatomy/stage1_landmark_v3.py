"""Calibrate and score structured decoding on the frozen matched opportunities."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_model_b import evaluation_summary
from .stage1_landmark_v2 import evaluate_scored
from .stage1_landmark_v2_data import identity, public_cloud
from .stage1_landmark_v3_decoder import ARMS, accept, decode, measured_candidates
from .stage1_landmark_v3_inputs import (
    EXPERIMENT, cal_evidence, evaluator_session, frozen_inputs, held_evidence,
)
from .stage1_landmark_v3_oracle import distinct, pool_bounds


def score(name, rows, cloud, labels, ray, eligible, call, distribution):
    side=identity(name)[2]
    opposite=rows.get(name[:-1]+("R" if side==0 else "L")) if side in (0,1) else None
    return evaluate_scored(rows[name],opposite,eligible[name],ray,labels,call,cloud["xyz_mm"],
                           distribution,distribution is not None and call["top_index"] is not None)


def calibration(v1, v2, prior, out):
    oracle_path=out/"oracle_diagnosis.json"
    validate_seal(oracle_path)
    cfg_path=EXPERIMENT/"decoder.json"
    cfg=read_json(cfg_path)
    audit,_=frozen_inputs(v1,v2)
    names=audit["landmarks"]
    validate_seal(v1/"model_b_calibration.json")
    roster=read_json(v1/"model_b_calibration.json")
    if roster["anatomies"] != audit["partition"]["calibration"] or roster["landmarks"] != names:
        raise ValueError("Calibration annotations differ from permitted anatomy and vocabulary")
    opportunities=defaultdict(list)
    for session,dense,_ in cal_evidence(v1,v2,audit):
        if session not in roster["sessions"]:
            raise ValueError("Unexpected calibration session")
        rows,cloud,labels,ray,eligible,strict=evaluator_session(v1,prior,audit,session)
        _,xyz,_=public_cloud(v1,audit["sessions"][session],session)
        pools=measured_candidates(cloud,xyz,dense,names,cfg)
        for arm in ARMS:
            decoded=decode(pools,dense["edges"],cfg,arm)
            for col,name in enumerate(names):
                call=decoded["calls"][name]
                record=score(name,rows,cloud,labels,ray,eligible,{**call,"accepted":False},dense["landmark"][:,col])
                opportunities[arm].append({"session":session,"landmark":name,"reviewed":record["ref_available"],
                    "supported":bool(record["oracle_observability"]=="OBSERVED_SUPPORTED"),"call":call,
                    "strict_if_accepted":bool(call["top_index"] in strict[name]),
                    "match_if_accepted":record.get("top_point_within_5mm",False)})
    picked={}
    for arm,rows in opportunities.items():
        rows=[row for row in rows if row["reviewed"]]
        n_supported=sum(r["supported"] for r in rows)
        grid=[]
        steps=round(1/cfg["threshold_grid_step"])
        for i in range(steps+1):
            threshold=i/steps
            survivors=[r for r in rows if accept(r["call"],threshold)]
            right=sum(r["match_if_accepted"] for r in survivors)
            precision=right/len(survivors) if survivors else 0.
            f1=2*right/max(1,len(survivors)+n_supported)
            grid.append({"threshold":threshold,"reviewed":len(rows),"supported":n_supported,"accepted":len(survivors),
                         "geometric_matches":right,"f1":f1,"precision":precision,
                         "strict_matches":sum(r["strict_if_accepted"] for r in survivors),
                         "unsupported_accepts":sum(not r["supported"] for r in survivors)})
        chosen=max(grid,key=lambda r:(r["f1"],r["precision"],r["threshold"]))
        picked[arm]={"operating_point":chosen,"grid":grid,"calibration_opportunities":opportunities[arm]}
        print(arm, "calibration",chosen,flush=True)
    path=out/"frozen_decoder.json"
    write_json(path,{"model_a_dependency_sha256":audit["model_a_dependencies_sha256"],"calibration":audit["partition"]["calibration"],
                     "V2_C_frozen_sha256":file_sha256(v2/"models/V2-C/frozen.json"),
                     "oracle_report_sha256":file_sha256(oracle_path),"calibration_manifest_sha256":file_sha256(v1/"model_b_calibration.json"),
                     "V3_protocol_sha256":file_sha256(cfg_path),"landmarks":names,"configuration":cfg,"arms":picked})
    write_seal(path)


def predict(v1, v2, prior, out):
    audit,frozen_v2=frozen_inputs(v1,v2)
    path=out/"frozen_decoder.json"
    validate_seal(path)
    freeze=read_json(path)
    if (freeze["V3_protocol_sha256"]!=file_sha256(EXPERIMENT/"decoder.json")
            or freeze["V2_C_frozen_sha256"]!=file_sha256(v2/"models/V2-C/frozen.json")
            or freeze["model_a_dependency_sha256"]!=audit["model_a_dependencies_sha256"]
            or freeze["calibration"]!=audit["partition"]["calibration"]):
        raise ValueError("Decoder configuration or frozen checkpoint changed")
    cfg=freeze["configuration"]
    data={}
    for session,entry in audit["sessions"].items():
        if entry["source_role"]!="evaluation":
            continue
        started=perf_counter()
        cloud,xyz,_=public_cloud(v1,entry,session)
        dense=held_evidence(v2,frozen_v2,session)
        pools=measured_candidates(cloud,xyz,dense,freeze["landmarks"],cfg)
        shared=perf_counter()-started
        outputs={}
        for arm in ARMS:
            started=perf_counter()
            decoded=decode(pools,dense["edges"],cfg,arm)
            threshold=freeze["arms"][arm]["operating_point"]["threshold"]
            for call in decoded["calls"].values():
                call["accepted"]=accept(call,threshold)
                if not call["accepted"] and call["failure_reason"] is None:
                    call["failure_reason"]="NONE probability" if call["confidence"]<=call["none"] else "calibrated confidence threshold"
            outputs[arm]={**decoded,"threshold":threshold,"seconds":perf_counter()-started}
        data[session]={"anatomy":entry["anatomy"],"pool_seconds":shared,"candidates":pools,"arms":outputs}
    target=out/"predictions.json"
    write_json(target,{"actor_only":True,"frozen_decoder_sha256":file_sha256(path),
                       "V2_predictions_sha256":file_sha256(v2/"predictions.json"),"sessions":data})
    write_seal(target)


def baseline_b1(v1, audit, session_xyz):
    import torch

    from .stage1_landmark_model_b import PointLandmarks

    names=audit["landmarks"]
    path=v1/"model_b/checkpoint.pt"
    model=PointLandmarks(len(names))
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    model.eval()
    receipt=read_json(v1/"model_b/frozen.json")
    historical=read_json(v1/"held_out_predictions.json")["sessions"]
    for session,xyz in session_xyz.items():
        with torch.inference_mode():
            probability=model(torch.from_numpy(xyz)).softmax(0).numpy()
        top=probability[:-1].argmax(0)
        neighbors=cKDTree(xyz).query_ball_point(xyz[top],3.)
        calls={}
        for col,name in enumerate(names):
            confidence=float(probability[neighbors[col],col].sum())
            none=float(probability[-1,col])
            call={"top_index":int(top[col]),"confidence":confidence,"none":none,"anatomical_gate":True,
                  "accepted":bool(confidence>=receipt["threshold"] and confidence>none)}
            old=historical[session]["B1"][name]
            if call["accepted"]!=old["accepted"] or old["accepted"] and call["top_index"]!=old["cloud_index"]:
                raise ValueError("Frozen B1 no longer reproduces")
            calls[name]=call
        yield session, ({"landmark":probability},calls)


def operating_curves(records):
    reviewed=[r for r in records if r["ref_available"]]
    supported=sum(r["oracle_observability"]=="OBSERVED_SUPPORTED" for r in records)
    candidates=[r for r in reviewed if accept(r["prediction"],0.)]
    ranked=sorted(candidates,key=lambda r:(-r["prediction"]["confidence"],r["session"],r["landmark"]))
    curve=[]
    for n in range(len(ranked)+1):
        selected=ranked[:n]
        hit=sum(r.get("top_point_within_5mm",False) for r in selected)
        strict=sum(r.get("strict_if_accepted",False) for r in selected)
        curve.append({"accepted_reviewed":n,"correct":hit,"verified":strict,"precision":hit/n if n else None,
                      "risk":1-hit/n if n else None,"coverage":n/len(reviewed) if reviewed else None,
                      "supported_recall":hit/supported if supported else None,
                      "unsupported_accepts":sum(r["oracle_observability"]!="OBSERVED_SUPPORTED" for r in selected),
                      "minimum_retained_confidence":selected[-1]["prediction"]["confidence"] if n else None})
    return curve


def evaluate(v1, v2, prior, out):
    audit,v2_predictions=frozen_inputs(v1,v2)
    names=audit["landmarks"]
    target=out/"predictions.json"
    freeze=out/"frozen_decoder.json"
    validate_seal(target)
    validate_seal(freeze)
    package=read_json(target)
    if package["frozen_decoder_sha256"]!=file_sha256(freeze):
        raise ValueError("Predictions were not produced by the sealed decoder")
    cfg=read_json(freeze)["configuration"]
    oracle=read_json(out/"oracle_diagnosis.json")
    validate_seal(v1/"held_out_evaluation.json")
    validate_seal(v2/"evaluation.json")
    old_v1=read_json(v1/"held_out_evaluation.json")["summary"]["metrics"]["B1"]
    evaluated_v2=read_json(v2/"evaluation.json")
    if evaluated_v2["prediction_sha256"]!=file_sha256(v2/"predictions.json"):
        raise ValueError("V2 scores do not match the sealed archived predictions")
    old_v2=evaluated_v2["summary"]
    session_xyz={s:public_cloud(v1,audit["sessions"][s],s)[1] for s in package["sessions"]}
    b1=dict(baseline_b1(v1,audit,session_xyz))
    output=[]
    for session,prediction in package["sessions"].items():
        rows,cloud,labels,ray,eligible,strict=evaluator_session(v1,prior,audit,session)
        xyz=session_xyz[session]
        tree=cKDTree(xyz)
        baseline={"B1":b1[session]}
        for key in ("V2-C","V2-C+Home"):
            dense=held_evidence(v2,v2_predictions,session,key)
            baseline[key]=(dense,v2_predictions["sessions"][session]["arms"][key]["calls"])
        v2_dense=baseline["V2-C"][0]
        for arm in ("B1","V2-C","V2-C+Home",*ARMS):
            dense,calls=baseline[arm] if arm in baseline else (v2_dense,prediction["arms"][arm]["calls"])
            for name in rows:
                is_trained=name in names
                call=calls.get(name,{"top_index":None,"accepted":False,"confidence":0.,"none":1.,
                                     "anatomical_gate":False,"failure_reason":"deferred localization"})
                if is_trained:
                    col=names.index(name)
                    distribution=dense["landmark"][:,col]
                    pool=distinct(distribution[:-1],xyz,tree,cfg["region_radius_mm"],cfg["candidates_per_landmark"])
                    ceiling=pool_bounds(pool,eligible[name],strict[name],[1,5,10,20])
                else:
                    distribution,ceiling=None,None
                result=score(name,rows,cloud,labels,ray,eligible,call,distribution)
                idx=call["top_index"]
                output.append({**result,"method":arm,"trainable":is_trained,
                               "retrieval_ceiling":ceiling,"strict_if_accepted":bool(idx is not None and idx in strict[name]),
                               "strict_accepted":bool(call["accepted"] and idx in strict[name]),
                               "qualified_candidates":int(len(strict[name]))})
    summaries, curves = {}, {}
    for arm in ("B1","V2-C","V2-C+Home",*ARMS):
        rows=[r for r in output if r["method"]==arm]
        results=evaluation_summary([{**r,"method":"B1"} for r in rows],[],names)["metrics"]["B1"]
        candidates=[r for r in rows if r["trainable"] and r["oracle_candidate_available"]]
        results["distinct_retrieval"]={str(k):{kind:sum(r["retrieval_ceiling"][kind][str(k)] for r in candidates)
                                               for kind in ("eligible","strict")} for k in (1,5,10,20)}
        results["strict_accepted"] = sum(r["strict_accepted"] for r in rows)
        results["candidate_and_assignment_failures"]={
            "strict_missing_from_pool":sum(not r["retrieval_ceiling"]["strict"]["20"] for r in candidates),
            "strict_available_but_selected_other":sum(r["retrieval_ceiling"]["strict"]["20"]
                and not r["strict_if_accepted"] and r["prediction"].get("selected",True) for r in candidates),
            "strict_available_but_NONE":sum(r["retrieval_ceiling"]["strict"]["20"]
                and not r["prediction"].get("selected",True) for r in candidates),
            "strict_selected_but_rejected":sum(r["strict_if_accepted"] and not r["prediction"]["accepted"] for r in candidates),
        }
        by_anatomy={}
        for anatomy in audit["partition"]["evaluation"]:
            local=[r for r in rows if r["anatomy"]==anatomy]
            by_anatomy[anatomy]={"intended":len(local),"supported":sum(r["oracle_observability"]=="OBSERVED_SUPPORTED" for r in local),
                                 "supported_trainable":sum(r["oracle_observability"]=="OBSERVED_SUPPORTED" and r["trainable"] for r in local),
                                 "matches_5mm":sum(r["matched_5mm"] for r in local),"strict":sum(r["strict_accepted"] for r in local),
                                 "accepted":sum(r["prediction"]["accepted"] for r in local)}
        results["per_anatomy"]=by_anatomy
        results["supported_recall_anatomy_macro"]=float(np.mean([z["matches_5mm"]/z["supported"] for z in by_anatomy.values() if z["supported"]]))
        if arm in ARMS:
            records=[x["arms"][arm] for x in package["sessions"].values()]
            results["configuration"]={"duplicate_vertex_assignments":sum(r["duplicate_vertices"] for r in records),
                "measured_assignments":sum(c["selected"] for r in records for c in r["calls"].values()),
                "level_log_odds_by_session":{s:r["arms"][arm]["alternative_level_hypothesis"]["level_log_odds"] for s,r in package["sessions"].items()},
                "median_pool_seconds":float(np.median([r["pool_seconds"] for r in package["sessions"].values()])),
                "median_decode_seconds":float(np.median([r["seconds"] for r in records]))}
        print(arm,"matches",results["all_intended"]["matches"],"strict",results["strict_accepted"],
              "accepts",results["all_intended"]["accepted"],"regions",results["distinct_retrieval"]["20"],flush=True)
        summaries[arm]=results
        curves[arm]=operating_curves(rows)
    for arm,expected in [("B1",old_v1),("V2-C",old_v2["V2-C"]),("V2-C+Home",old_v2["V2-C+Home"])]:
        actual=summaries[arm]["all_intended"]
        for key in ("accepted","matches","verified_observed_point_5mm","unsupported_reviewed"):
            if actual[key]!=expected["all_intended"][key]:
                raise ValueError(f"{arm} metrics changed for {key}")
    path=out/"evaluation.json"
    write_json(path,{"predictions_sha256":file_sha256(target),"oracle_diagnosis_sha256":file_sha256(out/"oracle_diagnosis.json"),
                     "summary":summaries,"risk_coverage":curves,
                     "comparable_reviewed_budget_max":min(len(x)-1 for x in curves.values()),
                     "rows":output,"oracle_graph_check":oracle["graph"]})
    write_seal(path)
    with (out/"per_landmark.csv").open("w",newline="") as stream:
        keys=[k for k in output[0] if k not in ("prediction","rank_analysis","retrieval_ceiling")]
        keys+=["accepted","selected","top_index","confidence","none","failure_reason","strict_pool_rank","eligible_pool_rank"]
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        for row in output:
            entry={**row,**row["prediction"]}
            ceiling=row["retrieval_ceiling"] or {}
            entry.update(strict_pool_rank=ceiling.get("strict_rank"),eligible_pool_rank=ceiling.get("eligible_rank"))
            writer.writerow({k:entry.get(k) for k in keys})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","predict","evaluate"))
    for name in ("v1","v2","prior","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    {"calibrate":calibration,"predict":predict,"evaluate":evaluate}[args.stage](args.v1,args.v2,args.prior,args.out)
