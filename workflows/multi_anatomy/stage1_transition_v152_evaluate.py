"""Seal detector-only replacements, then score them against held references."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v134a_evaluate import paired_targets, summary
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v138_graph import cohorts, items
from .stage1_landmark_v138_run import config, measured
from .stage1_landmark_v141 import ARM
from .stage1_landmark_v142 import frozen_actor
from .stage1_landmark_v143 import compare
from .stage1_landmark_v150_oracle import GAIN, MAX_COST, MIN_FAMILIES, landmark_arms
from .stage1_landmark_v151 import (
    choose, comparability, extrema, load_actor, load_stage, point_costs, score_case,
)
from .stage1_transition_v152_data import CASE_LABELS, PIXEL_MM, SPEC
from .stage1_transition_v152_model import (
    ARMS, aggregate_landmark, load_case, observation_filter, projected,
)

AXIS = np.array([-1, 1, 1])
V151 = "stage1-model-b-v15-1-20261209"


def verify(n,pool,index,offsets,landmark,radii):
    decisions = {}
    traces = {}
    if landmark is None or index is None:
        return {"choices":{f"{gate}/{r}":None for gate in ("U2","U3") for r in radii},
                "reason":"no accepted landmark" if landmark is None else "no baseline hypothesis",
                "candidates":traces}
    center, extent = landmark
    matches = [None if i == index else compare(n,pool[index],h,[]) for i,h in enumerate(pool)]
    checks = {gate:[comparability(m,gate) for m in matches] for gate in (False,True)}
    shared, terms = point_costs(pool,index,n.by_id,offsets,center,extent)
    for r in radii:
        values = {i:extrema(pool,index,i,n.by_id,offsets,center,extent,(r,0,0),shared[i],terms)
                  for i,h in enumerate(pool) if len(shared[i]) >= MIN_FAMILIES and not checks[False][i]}
        for arm,gate in (("U2",True),("U3",False)):
            name = f"{arm}/{r}"
            chosen = choose(pool,values,checks[gate])
            decisions[name] = chosen
            rows = []
            for i,h in enumerate(pool):
                failures = list(checks[gate][i])
                if len(shared[i]) < MIN_FAMILIES:
                    failures.append("fewer than two comparable L5 families")
                gain,cost = values.get(i,(None,None))
                if gain is not None and gain < GAIN:
                    failures.append("gain below 0.5")
                if cost is not None and cost > MAX_COST:
                    failures.append("cost above 2.5")
                rows.append({"index":i,"gain":gain,"cost":cost,"s2_score":h["score"],
                             "families":shared[i],"rejections":failures})
            traces[name] = rows
    return {"choices":decisions,"candidates":traces,"comparability":matches}


def held_prediction(out,freeze,arm,sid):
    path = out/"predictions"/"held"/arm/f"{sid}.npz"
    card_path = path.with_suffix(".json")
    check(card_path,freeze["cases"][arm][sid])
    card = sealed(card_path)
    if card["policy_sha256"] != freeze["policy_sha256"]:
        raise ValueError("Inference was produced under a different sealed policy")
    check(path,card["sha256"])
    return npz(path)


def integrate(root,out):
    d = sealed(out/"split.json")
    cfg = read_json(SPEC)
    check(SPEC,d["protocol_sha256"])
    policy = sealed(out/"policy.json")
    freeze = sealed(out/"inference_freeze.json")
    check(out/"policy.json",freeze["policy_sha256"])
    role,base,_,_,setup,ctx,release,actor_seal = load_stage(root,"fold-1")
    if role!="D28" or sorted(ctx["validation"])!=sorted(d["held"]):
        raise ValueError("Archived candidate fold differs from frozen detector holdout")
    hashes = {}
    for sid in d["held"]:
        card = frozen_actor(release,actor_seal,sid)
        n = Numbering(measured(base,sid,ARM),setup["prior"],*config())
        pool = [{**h,"labels":{int(i):v for i,v in h["labels"].items()}} for h in card["pool"]]
        index = card["arms"]["B0"]["selected"]
        a = load_case(out,sid,False)
        results = {}
        for arm in ARMS:
            pred = held_prediction(out,freeze,arm,sid)
            np.testing.assert_array_equal(a["frame"],pred["frame"])
            threshold = policy["arms"][arm]["threshold"]
            evidence = aggregate_landmark(a,pred,threshold,cfg)
            region = None
            if "center_mm" in evidence:
                region = np.array(evidence["center_mm"])*AXIS,np.array(policy["fitting_extent_robot_mm"])
            result = verify(n,pool,index,ctx["offsets"],region,cfg["radii_mm"])
            results[arm] = {"measurement":evidence,"verification":result,"threshold":threshold}
        path = out/"actor"/f"{sid}.json"
        receipt(path,{"baseline":index,"candidate_count":len(pool),"source_sha256":actor_seal["actors"][sid],"arms":results})
        hashes[sid] = file_sha256(path)
        n.clear()
    receipt(out/"integration_freeze.json",{"cases":hashes,"inference_sha256":file_sha256(out/"inference_freeze.json"),
                                           "policy_sha256":freeze["policy_sha256"]})


def average_precision(truth,scores):
    """Integrate precision by recall increments with tied scores grouped."""
    if not np.any(truth):
        return None
    order = np.argsort(-scores,kind="stable")
    scores = scores[order]
    truth = truth[order]
    ends = np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    tp = np.cumsum(truth)[ends]
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/tp[-1])


def recognition(a,p,threshold,complete):
    category = a["category"]
    available = np.isfinite(p["score"])
    keep = available & (a["windows"][:,0]>=0) if complete else np.ones(len(category),bool)
    labeled = keep & (category!=0)
    truth = category==1
    selected = p["score"]>=threshold
    counts = {}
    for i,name in enumerate(CASE_LABELS):
        group = keep & (category==i)
        counts[name] = {"total":int(group.sum()),"inferred":int((group&available).sum()),
                        "detected":int((group&selected).sum())}
    tp = int((labeled&truth&selected).sum())
    selected_positive = int((labeled&selected).sum())
    positives = int((labeled&truth).sum())
    return {"AP":average_precision(truth[labeled],np.nan_to_num(p["score"][labeled],nan=-1)),
            "precision":tp/selected_positive if selected_positive else None,
            "recall":tp/positives if positives else None,
            "counts":counts,"true_positive":tp,"predicted_positive":selected_positive,
            "positive":positives,"frames":int(keep.sum()),"inferred":int((keep&available).sum())}


def error_stats(values):
    if not len(values):
        return None
    d = np.abs(values)
    distance = np.linalg.norm(values,axis=-1)
    return {"count":len(values),"signed_mean":values.mean(0),"absolute_median":np.median(d,axis=0),
            "absolute_p90":np.percentile(d,90,axis=0),"absolute_maximum":d.max(0),
            "euclidean_median":float(np.median(distance)),"euclidean_p90":float(np.percentile(distance,90)),
            "euclidean_maximum":float(distance.max())}


def localization(a,p,threshold,cfg,measurement,region,complete):
    selected = observation_filter(p,threshold,cfg)
    positive = a["category"]==1
    if complete:
        positive &= a["windows"][:,0]>=0
        selected &= a["windows"][:,0]>=0
    valid = selected & positive
    point = p["uv"][valid]-a["uv"][valid]
    world = projected(a,p["uv"])[valid]-a["xyz"][valid]
    output = {"supported":int(positive.sum()),"passed_margin_checks":int(valid.sum()),
              "wrong_category_accepted":int((selected&(a["category"]>1)).sum()),
              "ambiguous_accepted":int((selected&(a["category"]==0)).sum())}
    errors = {}
    for k,name in enumerate(("L5","S1","midpoint")):
        px = point[:,k] if k<2 else point.mean(1)
        mm = world[:,k] if k<2 else world.mean(1)
        errors[name] = {"image_pixels":error_stats(px),"image_mm":error_stats(px*PIXEL_MM),
                        "world_cranial_lateral_posterior_mm":error_stats(mm*AXIS)}
    output["errors"] = errors
    if region is not None:
        reference = np.array(region["center_robot_mm"])
        # A lane-balanced set of true local midpoints exposes the difference
        # between slice evidence and the full posterior proxy center.
        for name,population in (("supported_local_midpoints",positive),("accepted_local_midpoints",valid)):
            lane_centers = [np.median(a["xyz"][population&(a["lane"]==lane)].mean(1),axis=0)
                            for lane in np.unique(a["lane"][population])]
            if lane_centers:
                output[name] = {"lanes":len(lane_centers),
                                "center_difference_mm":(np.median(lane_centers,axis=0)-reference)*AXIS}
        if "center_mm" in measurement:
            delta = (np.array(measurement["center_mm"])-reference)*AXIS
            output["center_error_mm"] = delta
            output["center_euclidean_mm"] = float(np.linalg.norm(delta))
            output["longitudinal_containment"] = {r:abs(delta[0])<=r for r in cfg["radii_mm"]}
    return output


def evaluate(root,out):
    cfg = read_json(SPEC)
    policy = sealed(out/"policy.json")
    freeze = sealed(out/"inference_freeze.json")
    integrated = sealed(out/"integration_freeze.json")
    check(out/"inference_freeze.json",integrated["inference_sha256"])
    check(out/"policy.json",integrated["policy_sha256"])
    state = load_stage(root,"fold-1")
    role,_,_,old,_,ctx,_,_ = state
    original = sealed(old/"evaluation.json")["cases"]
    archive,_,_ = cohorts(root)
    rows = {}
    all_recognition = {arm:{mode:[] for mode in ("complete","full")} for arm in ARMS}
    for sid,_,_,_,args in items(root,archive,role,sealed(out/"split.json")["held"]):
        path = out/"actor"/f"{sid}.json"
        check(path,integrated["cases"][sid])
        evidence = sealed(path)
        loaded = load_actor(root,sid,state)
        n,pool,index,region,_,_ = loaded
        actor,ref,oracle,record = score_case(root,sid,state,loaded,args)
        ideal = landmark_arms(region,True)["O1"]
        matched = (ideal[0],np.array(policy["fitting_extent_robot_mm"])) if ideal is not None else None
        choices = {"B0":None}
        ceiling = original[sid]["O3"]
        choices["pool_oracle"] = ceiling["candidate_index"]
        old_choice = sealed(root/V151/"selection"/"fold-1"/f"{sid}.json")["decisions"]
        for name,source in (("B1",ideal),("B1matched",matched)):
            test = verify(n,pool,index,ctx["offsets"],source,cfg["radii_mm"])
            for k,i in test["choices"].items():
                gate,r = k.split("/")
                if name=="B1" and i != old_choice[f"{gate}/ideal/longitudinal/{r}"]:
                    raise ValueError(f"{sid}: V15.1 ideal choice differs")
                choices[f"{name}/{k}"] = i
        recognition_results = {}
        location_results = {}
        a = load_case(out,sid,True)
        for arm,name in zip(ARMS,("B2","B3"),strict=True):
            p = held_prediction(out,freeze,arm,sid)
            threshold = policy["arms"][arm]["threshold"]
            case = evidence["arms"][arm]
            choices.update({f"{name}/{k}":i for k,i in case["verification"]["choices"].items()})
            recognition_results[arm] = {}
            location_results[arm] = {}
            for mode in ("complete","full"):
                complete = mode=="complete"
                recognition_results[arm][mode] = recognition(a,p,threshold,complete)
                location_results[arm][mode] = localization(a,p,threshold,cfg,case["measurement"],
                                                             region["reference_support"],complete)
                keep = (a["category"]!=0)
                if complete:
                    keep &= (a["windows"][:,0]>=0)&np.isfinite(p["score"])
                all_recognition[arm][mode].append((a["category"][keep]==1,np.nan_to_num(p["score"][keep],nan=-1)))
        layers = {}
        oracle_layers = {}
        data = {}
        for name,i in choices.items():
            result,levels = record(i)
            data[name] = {**result,"candidate_index":i}
            if name=="B0" or name.startswith(("B2/","B3/")):
                layers[name.replace("/","_")] = levels
            elif i is not None:
                oracle_layers[name.replace("/","_")] = levels
        def correct(name):
            return data[name]["score"]["domains"]["target_semantic"]["correct"]
        if correct("B0") != original[sid]["arms"]["O0"]["score"]["domains"]["target_semantic"]["correct"]:
            raise ValueError(f"{sid}: archived A1 differs")
        if correct("pool_oracle") != ceiling["target_correct"] or any(correct(k)>correct("pool_oracle") for k in data):
            raise ValueError(f"{sid}: frozen completed ceiling differs")
        if int(oracle.mask.sum()) != original[sid]["perfect"]:
            raise ValueError(f"{sid}: frozen perfect ceiling differs")
        rows[sid] = {"recognition":recognition_results,"localization":location_results,"numbering":data,
                     "perfect":int(oracle.mask.sum()),"regions":region["reference_support"],
                     "best_candidate_id":ceiling["candidate_index"],"qualified":int(oracle.target.sum())}
        emit(out/"review"/"maps"/"measured"/f"{sid}.npz",xyz_mm=actor["xyz_mm"],vertex_index=actor["vertex_index"],
             membership=actor["membership"],**layers)
        emit(out/"review"/"maps"/"evaluator"/f"{sid}.npz",vertex_index=actor["vertex_index"],
             qualified=oracle.target,perfect=oracle.mask,reference_level=np.where(oracle.target,ref["owner"],0),
             **oracle_layers)
        n.clear()
        print("scored",sid,flush=True)
    totals = {}
    baseline = {s:r["numbering"]["B0"]["score"] for s,r in rows.items()}
    for name in next(iter(rows.values()))["numbering"]:
        selected = {s:r["numbering"][name] for s,r in rows.items()}
        score = {s:r["score"] for s,r in selected.items()}
        totals[name] = {"score":summary(score),
                        "paired_a1":paired_targets(score,baseline),
                        "replacements":sum(v["candidate_index"] is not None for v in selected.values())}
        totals[name]["transitions"] = {ref:{k:sum(v["transitions"][ref][k] for v in selected.values())
                                                for k in ("preserved","damaged","gained")} for ref in ("A1","R2")}
        rate = lambda z: z["domains"]["target_semantic"]["correct"]/z["domains"]["target_semantic"]["qualified"]
        totals[name]["catastrophic_new"] = [s for s in rows if rate(baseline[s])>=.2 and rate(score[s])<.2]
    detection = {}
    for arm,modes in all_recognition.items():
        detection[arm] = {}
        for mode,pairs in modes.items():
            cards = [r["recognition"][arm][mode] for r in rows.values()]
            denominator = sum(v["predicted_positive"] for v in cards)
            tp = sum(v["true_positive"] for v in cards)
            pos = sum(v["positive"] for v in cards)
            scores = [v["AP"] for v in cards if v["AP"] is not None]
            detection[arm][mode] = {"pooled_AP":average_precision(*[np.concatenate(z) for z in zip(*pairs,strict=True)]),
                                   "anatomy_macro_AP":float(np.mean(scores)) if scores else None,
                                   "precision":tp/denominator if denominator else None,
                                   "recall":tp/pos if pos else None,"positive":pos,"true_positive":tp,
                                   "predicted_positive":denominator,"frames":sum(v["frames"] for v in cards),
                                   "inferred":sum(v["inferred"] for v in cards)}
    receipt(out/"evaluator.json",{"cases":rows,"numbering":totals,"recognition":detection,
                                  "integration_sha256":file_sha256(out/"integration_freeze.json")})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("stage",choices=("integrate","evaluate"))
    args = p.parse_args()
    (integrate if args.stage=="integrate" else evaluate)(args.root,args.out)
