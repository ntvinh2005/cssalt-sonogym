"""Train, seal and evaluate the matched Model B V2 ablations."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_model_b import POSITIVE, evaluation_summary, calibration_curve
from .stage1_landmark_observability import LEVEL_CODES
from .stage1_landmark_v2_data import (
    BASE_PROTOCOL, LEVELS, PARTS, PROTOCOL, SIDES, TOP_K, grouped_rows, identity, make_supervision,
    public_cloud, rank_landmark, target_candidates,
)
from .stage1_landmark_v2_model import LandmarkV2, losses, neighborhood_features
from .stage1_multilane_clouds import read_cloud


def input_audit(out):
    path = out / "input_audit.json"
    validate_seal(path)
    audit = read_json(path)
    if audit["configuration_sha256"] != file_sha256(PROTOCOL):
        raise ValueError("Experiment protocol changed after supervision")
    return audit


def make_sample(xyz, targets, labels, keep, cfg):
    reduced = np.concatenate((targets[:-1][keep], targets[-1:]), axis=0)
    removed = (targets.sum(0)>0) & (reduced.sum(0)==0)
    reduced[-1,removed] = 1.
    reduced /= np.maximum(reduced.sum(0), 1e-8)
    points = xyz[keep]
    features = neighborhood_features(points, cfg["radii_mm"])
    return tuple(map(torch.from_numpy, (features,points,reduced,labels[keep])))


def datasets(source, out, audit, cfg):
    rng = np.random.default_rng(cfg["seed"])
    result = {}
    for role in ("training","calibration"):
        case_data = {}
        for session, record in audit["roles"][role].items():
            if record["anatomy"] not in audit["partition"][role]:
                raise ValueError("Unapproved fitting or calibration session")
            cloud, xyz, _ = public_cloud(source, audit["sessions"][session], session)
            path = out / "supervision" / f"{session}.npz"
            if file_sha256(path) != record["supervision_sha256"]:
                raise ValueError("Supervision changed")
            with np.load(path, allow_pickle=False) as labels:
                target, factors = labels["targets"], labels["labels"]
            masks = [np.ones(len(xyz), dtype=bool)]
            if role == "training":
                for _ in range(2):
                    lane = rng.choice(np.unique(cloud["lane"]))
                    keep = (rng.random(len(xyz)) >= cfg["dropout_fraction"]) & (cloud["lane"] != lane)
                    masks.append(keep)
            case_data[session] = [make_sample(xyz, target, factors, mask, cfg) for mask in masks]
            print("Prepared neighborhoods", role, session, [len(sample[0]) for sample in case_data[session]],
                  flush=True)
        result[role] = case_data
    return result


def evidence(xyz, output, names, cfg):
    probability = output["landmark"].softmax(0).detach().cpu().numpy()
    tree = cKDTree(xyz)
    idx = probability[:-1].argmax(0)
    neighbors = tree.query_ball_point(xyz[idx], cfg["confidence_radius_mm"])
    factors = {key:output[key].softmax(1).detach().cpu().numpy() for key in ("part","level","side") if key in output}
    results = {}
    for col, name in enumerate(names):
        point = int(idx[col])
        part, level, side = identity(name)
        call = {"top_index":point, "confidence":float(probability[neighbors[col],col].sum()),
                "none":float(probability[-1,col]), "anatomical_gate":True,
                "failure_reason":None}
        if factors:
            support = {key:val[point].tolist() for key,val in factors.items()}
            part_ok = np.argmax(support["part"]) == part
            side_ok = np.argmax(support["side"]) == side
            margin = support["level"][level]-support["level"][1-level]
            call.update(factors=support, part_recognized=bool(part_ok), side_recognized=bool(side_ok),
                        level_recognized=bool(margin >= cfg["minimum_level_margin"]), level_margin=margin)
            failed = [tag for tag in ("part","level","side") if not call[tag+"_recognized"]]
            call["anatomical_gate"] = not failed
            if failed:
                call["failure_reason"] = "ambiguous or incompatible " + ", ".join(failed)
            if "point_region" in output:
                node = int(output["point_region"][point])
                call["region_proposal"] = int(output["nodes"][node])
        results[name] = call
    return results, probability, factors


def accepted(call, threshold):
    return call["anatomical_gate"] and call["confidence"] >= threshold and call["confidence"] > call["none"]


def fit(source, prior, out):
    validate_seal(out / "baseline_diagnosis.json")
    audit = input_audit(out)
    names, cfg = audit["landmarks"], read_json(PROTOCOL)
    data = datasets(source, out, audit, cfg)
    # Only the original calibration-side rows enter checkpoint and threshold selection.
    calib = source / "model_b_calibration.json"
    validate_seal(calib)
    calibration = read_json(calib)
    if calibration["anatomies"] != audit["partition"]["calibration"] or set(calibration["sessions"]) != set(data["calibration"]):
        raise ValueError("Wrong calibration seal")
    root = out / "models"
    root.mkdir(exist_ok=True)
    for arm in cfg["arms"]:
        started = perf_counter()
        torch.manual_seed(cfg["seed"])
        rng = np.random.default_rng(cfg["seed"])
        model = LandmarkV2(arm,names,cfg)
        optimizer = torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
        path = root / arm
        path.mkdir(exist_ok=False)
        cases = sorted(data["training"])
        history = []
        best = float("inf")
        for epoch in range(1,cfg["epochs"]+1):
            model.train()
            metrics = defaultdict(list)
            for session in rng.permutation(cases):
                variants = data["training"][session]
                features, xyz, targets, labels = variants[rng.integers(len(variants))]
                move = torch.from_numpy(rng.uniform(-cfg["translation_mm"],cfg["translation_mm"],3).astype(np.float32))
                optimizer.zero_grad(set_to_none=True)
                loss, terms = losses(model(features,xyz+move),targets,labels,cfg)
                loss.backward()
                optimizer.step()
                for key,value in {"total":loss,**terms}.items():
                    metrics[key].append(float(value.detach()))
            model.eval()
            with torch.inference_mode():
                selection = [losses(model(f, x), targets, labels, cfg)[1]["localization"].item()
                             for [(f,x,targets,labels)] in data["calibration"].values()]
            score = float(np.mean(selection))
            history.append({"epoch":epoch,"training_losses":{k:float(np.mean(v)) for k,v in metrics.items()},
                            "selection_loss":score})
            if score < best:
                best, selected = score, epoch
                torch.save(model.state_dict(),path / "checkpoint.pt")
        model.load_state_dict(torch.load(path/"checkpoint.pt",weights_only=True,map_location="cpu"))
        model.eval()
        samples=[]
        with torch.inference_mode():
            for session,[(features,xyz,_,_)] in data["calibration"].items():
                calls, _, _ = evidence(xyz.numpy(), model(features,xyz), names, cfg)
                for name, call in calls.items():
                    reference = calibration["sessions"][session][name]
                    if reference["state"] < 0:
                        continue
                    positive = reference["state"] == POSITIVE
                    error = np.linalg.norm(xyz[call["top_index"]].numpy()-reference["reference_home_mm"])
                    correct = positive and error <= 5
                    confidence = call["confidence"] if call["anatomical_gate"] else -1.
                    samples.append((confidence,call["none"],positive,correct))
        curve = calibration_curve(samples)
        selected_point = max(curve,key=lambda row:(row["f1"],row["precision"],row["threshold"]))
        receipt = path / "frozen.json"
        write_json(path/"history.json",history)
        write_json(path/"calibration.json",curve)
        write_json(receipt,{"arm":arm,"landmarks":names,"parameter_count":sum(p.numel() for p in model.parameters()),
                            "fitting_seconds":perf_counter()-started,"best_epoch":selected,
                            "threshold":selected_point["threshold"], "calibration":selected_point,
                            "checkpoint_sha256":file_sha256(path/"checkpoint.pt"),"roles":audit["partition"],
                            "protocol_sha256":file_sha256(PROTOCOL),"input_audit_sha256":file_sha256(out/"input_audit.json")})
        write_seal(receipt)
        print(arm, selected, selected_point, flush=True)


def vertebral_groups(same_probability):
    groups = []
    for node in range(len(same_probability)):
        group = next((g for g in groups if (same_probability[node,g] >= .55).all()),None)
        if group is None:
            groups.append([node])
        else:
            group.append(node)
    assignment = np.full(len(same_probability),-1,dtype=np.int16)
    for i,group in enumerate(g for g in groups if len(g)>1):
        assignment[group] = i
    return assignment


def predict(source, prior, out):
    audit = input_audit(out)
    names, cfg = audit["landmarks"], read_json(PROTOCOL)
    models = {}
    for arm in cfg["arms"]:
        path = out / "models" / arm
        validate_seal(path/"frozen.json")
        info = read_json(path/"frozen.json")
        if (info["roles"] != audit["partition"] or info["protocol_sha256"] != file_sha256(PROTOCOL)
                or info["input_audit_sha256"] != file_sha256(out/"input_audit.json")
                or file_sha256(path/"checkpoint.pt") != info["checkpoint_sha256"]):
            raise ValueError("Model B V2 seal mismatch")
        net = LandmarkV2(arm,names,cfg)
        net.load_state_dict(torch.load(path/"checkpoint.pt",weights_only=True,map_location="cpu"))
        models[arm]=(net.eval(),info)
    records = {}
    path = out / "predictions"
    path.mkdir(exist_ok=True)
    for session, entry in audit["sessions"].items():
        if entry["source_role"] != "evaluation":
            continue
        cloud, xyz, _ = public_cloud(source,entry,session)
        started = perf_counter()
        features = torch.from_numpy(neighborhood_features(xyz,cfg["radii_mm"]))
        feature_time = perf_counter()-started
        records[session] = {"public_feature_seconds":feature_time,"anatomy":entry["anatomy"],"arms":{}}
        for arm,(model,info) in models.items():
            started = perf_counter()
            with torch.inference_mode():
                result = model(features,torch.from_numpy(xyz))
                calls, distribution, factors = evidence(xyz,result,names,cfg)
            arrays = {"landmark":distribution,**factors}
            if "nodes" in result:
                edges = result["edges"].softmax(-1).numpy()
                arrays.update(nodes=result["nodes"].numpy(),edges=edges,
                              groups=vertebral_groups(edges[...,0]),point_region=result["point_region"].numpy())
            for call in calls.values():
                ix = call["top_index"]
                call["accepted"] = accepted(call,info["threshold"])
                if call["accepted"]:
                    call.update(xyz_base_mm=cloud["xyz_mm"][ix].tolist(), xyz_home_mm=xyz[ix].tolist(),
                                frame=int(cloud["frame"][ix]), lane=int(cloud["lane"][ix]),
                                pixel_row=int(cloud["pixel_row"][ix]), pixel_col=int(cloud["pixel_col"][ix]),
                                observations=int(cloud["observations"][ix]), frames=int(cloud["frames"][ix]),
                                lanes=int(cloud["lanes"][ix]), model_a_confidence=float(cloud["score"][ix]))
            seconds = perf_counter()-started
            translations = {}
            for shift in cfg["diagnostic_translations_mm"]:
                moved = (xyz+np.asarray(shift)).astype(np.float32)
                with torch.inference_mode():
                    shifted, _, _ = evidence(moved,model(features,torch.from_numpy(moved)),names,cfg)
                translations[str(shift)] = {name:{"index":c["top_index"],"confidence":c["confidence"],
                                                   "accepted":accepted(c,info["threshold"])} for name,c in shifted.items()}
            file = path / f"{session}_{arm}.npz"
            np.savez_compressed(file,**arrays)
            records[session]["arms"][arm]={"calls":calls,"prediction_sha256":file_sha256(file),
                                             "seconds":seconds,"translations":translations,
                                             "frozen_sha256":file_sha256(out / "models" / arm / "frozen.json")}
    receipt = out / "predictions.json"
    write_json(receipt,{"actor_only":True,"sessions":records,"landmarks":names})
    write_seal(receipt)


def classification(truth, prediction, names):
    known = truth>=0
    matrix = np.zeros((len(names),len(names)),int)
    np.add.at(matrix,(truth[known],prediction[known]),1)
    per_class={}
    for i,name in enumerate(names):
        hit, true, pred = int(matrix[i,i]), int(matrix[i].sum()), int(matrix[:,i].sum())
        per_class[name] = {"precision":hit/pred if pred else None,"recall":hit/true if true else None,
                           "f1":2*hit/(true+pred) if true else None,"reviewed":true,
                           "predictions":pred,"correct":hit}
    f1_values=[d["f1"] for d in per_class.values() if d["f1"] is not None]
    return {"names":names,"confusion":matrix.tolist(),"per_class":per_class,
            "reviewed":int(matrix.sum()),"accuracy":float(np.trace(matrix)/matrix.sum()) if matrix.sum() else None,
            "macro_f1":float(np.mean(f1_values)) if f1_values else None}


def evaluate_scored(row, opposite, candidates, ray, labels, call, xyz, distribution, calibrated):
    name = row["landmark"]
    supported = row["observability"] == "OBSERVED_SUPPORTED"
    reference = row["annotation_reviewed"]
    record = {"session":row["session"],"anatomy":row["anatomy"],"landmark":name,"ref_available":reference,
              "oracle_observability":row["observability"],"oracle_candidate_available":bool(len(candidates)),
              "candidate_count":len(candidates),"limiting_evidence":row["limiting_evidence"],
              "prediction":call,"error_mm":None,"distance_to_uncertainty_mm":None,
              "unsupported_prediction":bool(call["accepted"] and reference and not supported),
              "wrong_level":None,"wrong_side":None,"matched_2mm":False,"matched_5mm":False,"matched_10mm":False,
              "verified_observed_point":False,"rank_analysis":None}
    if not calibrated:
        return record
    top = call["top_index"]
    detail = rank_landmark(distribution,candidates,xyz,top,call["accepted"],row,ray,labels,calibrated)
    record["rank_analysis"] = detail
    if not reference:
        return record
    err = detail["top_anchor_distance_mm"]
    if opposite is not None and opposite["annotation_reviewed"]:
        away = float(np.linalg.norm(xyz[top]-opposite["reference_base_mm"]))
        side = bool(away<=5. and away<err) if away<=5. or err<=5. else None
    else:
        side = None
    record["top_point_within_5mm"] = bool(supported and err<=5 and not detail["wrong_level"] and not side)
    if not call["accepted"]:
        return record
    record.update(error_mm=err,distance_to_uncertainty_mm=max(0.,err-row["annotation"]["region_radius_mm"]),
                  wrong_level=detail["wrong_level"],wrong_side=side)
    for radius in (2,5,10):
        record[f"matched_{radius}mm"]=bool(supported and err<=radius and not detail["wrong_level"] and not side)
    record["verified_observed_point"]=bool(supported and err<=5 and detail["wrong_level"] is False and top in candidates)
    return record


def risk_coverage(rows):
    result = []
    for threshold in np.linspace(0,1,21):
        scored = [row for row in rows if row["rank_analysis"] is not None and row["ref_available"]
                  and accepted(row["prediction"],float(threshold))]
        correct = sum(row["top_point_within_5mm"] for row in scored)
        result.append({"diagnostic_threshold":float(threshold),"accepted_reviewed":len(scored),"correct":correct,
                       "risk":1-correct/len(scored) if scored else None,
                       "coverage_of_intended_reviewed":len(scored)/max(1,sum(r["ref_available"] for r in rows))})
    return result


def evaluate(source, prior, out):
    audit=input_audit(out)
    pred_path = out / "predictions.json"
    validate_seal(pred_path)
    predictions = read_json(pred_path)
    names=predictions["landmarks"]
    config=read_json(BASE_PROTOCOL)
    all_rows, anatomy_metrics = [], defaultdict(dict)
    supervision = {}
    for session, rows in grouped_rows(source).items():
        if session not in predictions["sessions"]:
            continue
        entry = audit["sessions"][session]
        cloud, _, _ = public_cloud(source,entry,session)
        oracle_path = prior / "matched/clouds" / session / "evaluator/R2_raw.npz"
        if file_sha256(oracle_path) != entry["r2_sha256"]:
            raise ValueError("R2 evaluator changed after supervision")
        oracle = read_cloud(oracle_path)
        _, labels, supervision[session], ray = make_supervision(rows,cloud,oracle,names)
        strata = np.zeros(len(labels), np.int8)
        matches={}
        for row in rows:
            key = row["landmark"]
            _, matches[key], _ = target_candidates(row,cloud,oracle,config)
            part, level, side = identity(key)
            evidence_idx = matches[key]
            supported_idx = evidence_idx[(labels[evidence_idx] == [part,level,side]).all(axis=1)]
            frames = row.get("geometric_support",{}).get("R2",{}).get("distinct_frames",0)
            strata[supported_idx] = 1 if frames <= 5 else 2
        by_name = {r["landmark"]:r for r in rows}
        for arm, record in predictions["sessions"][session]["arms"].items():
            file = out / "predictions" / f"{session}_{arm}.npz"
            if file_sha256(file) != record["prediction_sha256"]:
                raise ValueError("Sealed predictions changed")
            with np.load(file,allow_pickle=False) as payload:
                values={k:payload[k] for k in payload.files}
            metrics={}
            if "part" in values:
                for col,(key,vocab) in enumerate((("part",PARTS),("level",LEVELS),("side",SIDES))):
                    metrics[key] = classification(labels[:,col],values[key].argmax(1),vocab)
                metrics["part_by_observed_frame_support"] = {
                    key:classification(labels[strata==i,0],values["part"][strata==i].argmax(1),PARTS)
                    for i,key in ((1,"3_to_5_frames"),(2,"6_or_more_frames"))}
            if "nodes" in values:
                groups = labels[values["nodes"],1]
                pair = (groups[:,None]>=0)&(groups[None]>=0)&np.triu(np.ones((len(groups),len(groups)),bool),1)
                same = (groups[:,None]==groups[None]).astype(np.int8)
                relation = np.where(same,0,np.where(groups[:,None]<groups[None],1,2))
                decisions=values["edges"].argmax(2)
                metrics["region_pair_grouping"] = classification(same[pair],(decisions[pair]==0).astype(int),
                                                                  ("separate","same"))
                group = values["groups"]
                predicted_known = (group[:,None]>=0)&(group[None]>=0)&pair
                predicted_same = (group[:,None]==group[None])&predicted_known
                metrics["assigned_group_pair_coverage"] = {"assigned":int(predicted_known.sum()),"reviewed":int(pair.sum()),
                    "same_group_hits":int((predicted_same & same.astype(bool)).sum()),
                    "predicted_same_group":int(predicted_same.sum()),"reviewed_same_level":int(same[pair].sum())}
                metrics["region_relative_order"] = classification(relation[pair],decisions[pair],
                                                                   ("same","L4_to_L5","L5_to_L4"))
            anatomy_metrics[arm][session] = metrics
            for row in rows:
                name=row["landmark"]
                side=identity(name)[2]
                opposite=by_name.get(name[:-1]+("R" if side==0 else "L")) if side in (0,1) else None
                call=record["calls"].get(name,{"accepted":False,"reason":"identity lacks matched localization calibration"})
                scored=evaluate_scored(row,opposite,matches[name],ray,labels,call,cloud["xyz_mm"],
                                       values["landmark"][:,names.index(name)] if name in names else None,
                                       name in names)
                all_rows.append({**scored,"method":arm})
    historical = read_json(source/"held_out_evaluation.json")
    summaries={}
    for arm in read_json(PROTOCOL)["arms"]:
        records=[r for r in all_rows if r["method"]==arm]
        # Reuse the legacy matched denominator and expose the same summary under the arm name.
        summary=evaluation_summary([{**r,"method":"B1"} for r in records],[],names)["metrics"]["B1"]
        opportunities=[r["rank_analysis"] for r in records if r["rank_analysis"] and r["oracle_candidate_available"]]
        summary["retrieval"]={str(k):sum(r["retrieval"][str(k)] for r in opportunities) for k in TOP_K}
        summary["retrieval_denominator"]=len(opportunities)
        summary["risk_coverage"]=risk_coverage(records)
        for group in ("part","level","side"):
            available = {session:stats[group] for session,stats in anatomy_metrics[arm].items() if group in stats}
            idx = {anatomy:[s for s in available if audit["sessions"][s]["anatomy"]==anatomy]
                   for anatomy in audit["partition"]["evaluation"]}
            grouped = {}
            for anatomy,sessions in idx.items():
                if not sessions:
                    continue
                matrix=np.sum([available[s]["confusion"] for s in sessions],axis=0)
                true,pred=np.indices(matrix.shape)
                grouped[anatomy]=classification(np.repeat(true.ravel(),matrix.ravel()),
                                                np.repeat(pred.ravel(),matrix.ravel()),available[sessions[0]]["names"])
            if grouped:
                summary[group+"_per_anatomy"]=grouped
                for m in ("macro_f1","accuracy"):
                    values=[x[m] for x in grouped.values() if x[m] is not None]
                    summary[group+"_anatomy_macro_"+m]=float(np.mean(values)) if values else None
        summaries[arm]=summary
        print(arm, "retrieval",summary["retrieval"],"accepted",summary["all_intended"]["accepted"],
              "matched",summary["all_intended"]["matches"],flush=True)
    receipt=out/"evaluation.json"
    write_json(receipt,{"prediction_sha256":file_sha256(pred_path),"baseline":historical["summary"],
                        "summary":summaries,"supervision_evaluation":supervision,
                        "point_and_graph_metrics":anatomy_metrics,"rows":all_rows})
    write_seal(receipt)
    with (out / "per_landmark.csv").open("w",newline="") as stream:
        fields=[k for k in all_rows[0] if k not in ("prediction","rank_analysis")]
        fields.extend(("accepted","confidence","none","top_index","best_eligible_rank","top_anchor_distance_mm",
                       "confidence_failure","ranking_failure"))
        # Keep unrestricted vertex identity flags separate from accepted-output errors.
        fields.extend(("top_wrong_part","top_wrong_laterality","top_wrong_level"))
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for r in all_rows:
            rank=dict(r["rank_analysis"] or {})
            for key in ("wrong_part","wrong_laterality","wrong_level"):
                rank["top_"+key]=rank.pop(key,None)
            flat={**r,**r["prediction"],**rank}
            writer.writerow({key:flat.get(key) for key in fields})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("fit","predict","evaluate"))
    for name in ("source","prior","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    {"fit":fit,"predict":predict,"evaluate":evaluate}[args.step](args.source,args.prior,args.out)
