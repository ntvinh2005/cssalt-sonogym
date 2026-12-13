"""Evaluate sealed graph beliefs and run reference-landmark stress tests in isolation."""

import argparse
from collections import Counter
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v18 import PROTOCOL as V18, inputs, parameter_source
from .stage1_landmark_v18_evaluate import reference_counts
from .stage1_landmark_v19_evaluate import COMPARISONS, SCOPES, boot, case_catastrophe, summarize, write_csv
from .stage1_landmark_v21 import PROTOCOL as V21, scene
from .stage1_landmark_v21_evaluate import PAIR_STRATA, visibility
from .stage1_landmark_v21_factors import shifted
from .stage1_landmark_v22 import ARMS, PROTOCOL, infer_case, measured_edges, verify_lock
from .stage1_landmark_v22_graph import conditional, contrasts
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_transition_v152_data import CASE_LABELS, SPEC
from .stage1_transition_v152_evaluate import AXIS, average_precision, error_stats, held_prediction, localization, recognition
from .stage1_transition_v152_model import aggregate_landmark, observation_filter, projected

ACTUAL = (*ARMS, "S2", "V19_F4", "V20_S6")
ORACLES = ("O1", "V21_O2", "V21_O3", "Ideal_P5", "Ideal_P6", "Observed_P5", "Observed_P6")


def evaluate_case(root, out, sid, v17, cfg):
    started = perf_counter()
    v21 = read_json(V21)
    v21_dir = root / cfg["v21"]
    previous_path = v21_dir / "evaluator" / f"{sid}.json"
    previous = sealed(previous_path)
    actor_path = out / "actor" / f"{sid}.json"
    actor = sealed(actor_path)
    check(v21_dir / "actor" / f"{sid}.json", actor["v21_actor"])
    check(out / "reasoning_lock.json", actor["lock"])
    old = sealed(root / v21["v20"] / "evaluator" / f"{sid}.json")
    v20, pred, card, stage, pool, nodes, _, _, digest = scene(root, v21, sid)
    if digest != old["actor_sha256"] or digest != actor["v20_actor"]:
        raise ValueError(f"Candidate seal differs for {sid}")
    metrics = old["candidate_metrics"]
    if old["pool_oracle"] != max(v["native"] for v in metrics.values()) or len(metrics) != len(pool):
        raise ValueError(f"Frozen oracle mismatch for {sid}")
    archived_ref = sealed(root / read_json(V18)["output"] / "evaluator" / f"{sid}.json") if "output" in read_json(V18) else None
    path = v17 / "evaluation" / f"{sid}.npz"
    if archived_ref is not None:
        check(path, archived_ref["reference_sha256"])
    reference = npz(path)
    v19 = sealed(root/v21["v19"]/"actor"/f"{sid}.json")
    archive = Path(v19["input"]["archive"]) if "archive" in v19["input"] else root/"stage1-model-b-v18"/"actor"/"R2"/f"{sid}.json"
    check(archive, v19["input"]["archive_sha256"])
    arm = sealed(archive)["arm"]
    np.testing.assert_array_equal(pred["vertex_index"], reference[f"{arm}_vertex_index"])
    owner, part = (reference[f"{arm}_reference_{k}"] for k in ("level", "part"))
    counts = reference_counts(pred["membership"], owner, (owner > 0) & np.isin(part, (0, 1, 2)))
    truth = {i: int(c.argmax()) for i, c in counts.items() if c.sum() >= 6 and c.max() >= .8*c.sum() and i in nodes}
    fit = sealed(v21_dir / "bridge" / f"{stage}.json")
    vis, ideal, observed, wrong = visibility(root, v21, sid, fit)
    if vis != previous["visibility"]:
        from .stage1_landmark_v81_data import json_value
        if json_value(vis) != previous["visibility"]:
            raise ValueError(f"Visibility audit changed for {sid}")
    edges = measured_edges(root, sid, v20, card, v21)
    prior = parameter_source(root, v17, stage, "R2")[0]["prior"]
    base = actor["choices"]["P0"]

    def measure(candidate, ranking=None):
        m = metrics[str(candidate)]
        native = [metrics[str(i)]["native"] for i in ranking] if ranking else [m["native"]]
        return {"id": candidate, **m, "native_regret": old["pool_oracle"] - m["native"],
                "top3": max(native[:3]), "top5": max(native[:5]),
                "rank_best": next((j+1 for j, n in enumerate(native) if n == old["pool_oracle"]), None),
                "newly_catastrophic": {name: case_catastrophe(m, {"fixed_lumbar": old["baseline"][name]["lumbar"]},
                                        old["denominators"]["lumbar"], .2) for name in COMPARISONS}}

    choices = {**actor["choices"], "S2": previous["selection"]["S2"]["id"],
               "V19_F4": previous["selection"]["F4"]["id"], "V20_S6": previous["selection"]["S6"]["id"],
               **{k: previous["selection"][k.removeprefix("V21_")]["id"] for k in ("O1", "V21_O2", "V21_O3")}}
    rankings = {arm: sorted(pool, key=lambda i: (-actor["scores"][arm][str(i)]["score"], i != base, i))
                for arm in ("P3", "P4", "P5")}
    stress = {}
    oracle = {}

    def try_views(views):
        result = infer_case(pool, base, nodes, edges, card, prior, views, fit, cfg, stress=False)
        if len(views) == 1 and result["nominal_admissible"]:
            return infer_case(pool, base, nodes, edges, card, prior, views, fit, cfg)
        return result

    def record(result):
        return {k: measure(result["choices"][k]) for k in ("P5", "P6")}

    for name, view in (("Ideal", ideal), ("Observed", observed)):
        result = try_views([view] if view else [])
        choices.update({f"{name}_{k}": result["choices"][k] for k in ("P5", "P6")})
        oracle[name] = {"associations": result["state"]["hypotheses"], "reason": result["reason"],
                        "availability": view is not None}
        if name == "Ideal":
            stress["axial/+0"] = record(result)
    for distance in cfg["stress_mm"]:
        if distance:
            stress[f"axial/{distance:+}"] = record(try_views([shifted(ideal, [distance, 0, 0])] if ideal else []))
    stress["wrong_L4-L5"] = record(try_views([wrong] if wrong else []))
    stress["competing_modes"] = record(try_views([q for q in (ideal, wrong) if q]))
    for test in ("missing_L5", "missing_S1", "one_lane"):
        stress[test] = {k: measure(base) for k in ("P5", "P6")}
    selected = {k: measure(i, rankings.get(k)) for k, i in choices.items()}

    state = actor["state"]
    beliefs, discrimination = [], []
    for arm in ("P3", "P4", "P5"):
        effect, info = contrasts(state, arm)
        actual = conditional(state["belief"][arm])
        null = conditional(state["null"][arm])
        indices = {i:k for k,i in enumerate(state["nodes"])}
        for k, i in enumerate(state["nodes"]):
            route = state["paths"].get(str(i))
            probs = actual[k]
            inferred = int(probs.argmax()) + 1
            known = truth.get(i)
            beliefs.append({"node":i, "arm":arm, "truth":known, "level":inferred, "baseline":int(null[k].argmax())+1,
                            "probability_index":float(probs.max()), "entropy":float(-np.dot(probs, np.log(probs))),
                            "information":float(info[k]), "unresolved_mass":state["belief"][arm][k][0],
                            "distance":len(route)-1 if route else None, "routes":state["route_counts"][str(i)],
                            "hard_reachable":actor["hard_path"]["witnesses"].get(str(i)) is not None,
                            "hard_level":pool[actor["choices"]["P1"]].get(i)})
        for pair in previous["pairs"]:
            if abs(pair["common_delta"]) < v21["minimum_pair_native_difference"]:
                continue
            a, b = pool[pair["left"]], pool[pair["right"]]
            changes = [i for i in a.keys() & b.keys() if a[i] != b[i]]
            if not changes or not any(info[indices[i]] >= cfg["margin_null_kl_min_nats"] for i in changes):
                continue
            total = sum(nodes[i]["point_count"] for i in changes)
            margin = sum(nodes[i]["point_count"] * (effect[indices[i], a[i]-1] - effect[indices[i], b[i]-1])
                         for i in changes) / total
            discrimination.append({"left":pair["left"], "right":pair["right"], "arm":arm, "truth":pair["common_delta"],
                                   "margin":float(margin), "S2":pair["margins"]["S2"], "V20":pair["margins"]["V20"],
                                   "strata":[x for x in PAIR_STRATA if pair[x]]})
    detector = detector_metrics(root, out, v21, cfg, sid, actor, state, vis)
    for h in (state["hypotheses"], *(value["associations"] for value in oracle.values())):
        for entry in h:
            entry["qualified_owner"] = truth.get(entry["node"])
    receipt(out/"evaluator"/f"{sid}.json", {"sid":sid, "cohort":old["cohort"], "stage":stage,
        **{k:old[k] for k in ("denominators", "comparators", "baseline", "shared_same", "perfect", "pool_oracle")},
        "selection":selected, "visibility":vis, "detector":detector, "associations":state["hypotheses"],
        "oracle_associations":oracle, "beliefs":beliefs, "discrimination":discrimination, "stress":stress,
        "hard_path":actor["hard_path"], "reason":actor["reason"], "counts":actor["counts"],
        "seconds":perf_counter()-started, "actor_seconds":actor["seconds"], "actor_sha256":file_sha256(actor_path),
        "v21_evaluator_sha256":file_sha256(previous_path), "reference_sha256":file_sha256(path)})
    print(sid, {k:selected[k]["lumbar"] for k in ARMS}, flush=True)


def detector_metrics(root, out, v21, cfg, sid, actor, state, vis):
    stage = actor["stage"]
    spec = read_json(SPEC)
    if actor["detector"]["scope"] != "held":
        return {"held":False, "available":False, "reason":actor["detector"]["availability"]}
    old_detector = root / v21["detector"]
    source = old_detector if stage == cfg["original_fold"] else out/"detector_replicas"/stage
    split = sealed(source/"split.json")
    if sid not in split["held"] or sid in split["train"] + split["calibration"]:
        raise ValueError(f"Invalid detector scope for {sid}")
    pred = held_prediction(source, sealed(source/"inference_freeze.json"), "C1", sid)
    annotation = old_detector/"annotations"/f"{sid}.npz"
    check(annotation, sealed(annotation.with_suffix(".json"))["sha256"])
    public = source/"public"/f"{sid}.npz"
    check(public, sealed(public.with_suffix(".json"))["sha256"])
    data = {**npz(public), **npz(annotation)}
    np.testing.assert_array_equal(data["frame"], pred["frame"])
    region = sealed(root/v21["v150"]/"observability"/sid/"inventory.json")["reference_support"]
    threshold = sealed(source/"policy.json")["arms"]["C1"]["threshold"]
    observation = aggregate_landmark(data, pred, threshold, spec)
    window = (data["windows"][:,0] >= 0) & np.isfinite(pred["score"])
    positive = data["category"] == 1
    good = observation_filter(pred, threshold, spec)
    w = (projected(data,pred["uv"]) - data["xyz"]) * AXIS
    groups = {}
    for name, mask in (("complete",window), ("full",np.ones(len(positive), bool))):
        eligible = mask & (data["category"]!=0)
        groups[name] = {"recognition":recognition(data,pred,threshold,name=="complete"),
                        "localization":localization(data,pred,threshold,spec,observation,region,name=="complete"),
                        "truth":positive[eligible], "score":np.nan_to_num(pred["score"][eligible],nan=-1)}
    errors = w[positive & good]
    modes = []
    id_by_frame = {int(f):i for i,f in enumerate(data["frame"])}
    accepted = actor["detector"]["accepted"]
    for mode in actor["detector"]["modes"]:
        labels = [int(data["category"][id_by_frame[int(accepted[j]["frame"])]]) for j in mode["indexes"]]
        modes.append({"lanes":mode["lanes"], "counts":{CASE_LABELS[k]:v for k,v in Counter(labels).items()},
                      "positive_match": int(np.count_nonzero(np.asarray(labels) == 1))})
    return {"held":True,"available":"center_mm" in observation,"association":bool(state["hypotheses"]),
            "reason":observation["reason"],"threshold":threshold,"groups":groups,
            "lane_balanced_modes":modes,"localized_xyz_errors":errors,
            "missing_margin_checks":int(((pred["score"]>=threshold) & ~good).sum()),
            "checkpoint":sealed(source/"models"/"C1"/"training.json")}


def detector_summary(rows):
    use = [r["detector"] for r in rows if r["detector"]["held"]]
    if not use:
        return None
    box = {"held":len(use), "localized":sum(d["available"] for d in use),
           "associated":sum(d["association"] for d in use), "recognition":{}}
    for name in ("complete", "full"):
        group = [d["groups"][name] for d in use]
        g = [d["recognition"] for d in group]
        t, p, n = (sum(q[k] for q in g) for k in ("true_positive", "predicted_positive", "positive"))
        box["recognition"][name] = {
            "pooled_ap":average_precision(np.concatenate([r["truth"] for r in group]),
                                         np.concatenate([r["score"] for r in group])),
            "precision":t/p if p else None, "recall":t/n if n else None, "tp":t, "predicted_positive":p, "positive":n,
            "counts":{label:{k:sum(r["counts"][label][k] for r in g) for k in ("total","inferred","detected")}
                      for label in CASE_LABELS}}
    errors = np.asarray([e for d in use for e in d["localized_xyz_errors"]],float).reshape((-1,2,3))
    box["errors_mm"] = {part:error_stats(arr) for part,arr in
                         zip(("L5","S1","midpoint"),(errors[:,0],errors[:,1],errors.mean(1)),strict=True)}
    return box


def propagation_summary(rows, cfg):
    table = []
    for arm in ("P3","P4","P5"):
        judged = [(r["sid"], b) for r in rows for b in r["beliefs"] if b["arm"] == arm and b["truth"] is not None]
        for name, mask in (("all", lambda b:True), ("informative", lambda b:b["information"] >= cfg["margin_null_kl_min_nats"]),
                           ("hard_matched", lambda b:b["hard_reachable"]),
                           ("unreachable", lambda b:b["distance"] is None),
                           *((f"distance_{i}", lambda b, i=i:b["distance"] == i) for i in range(5)),
                           ("distance_5_plus",lambda b:b["distance"] is not None and b["distance"]>=5),
                           ("one_route",lambda b:b["routes"]==1),("several_routes",lambda b:b["routes"]>=2)):
            use = [(sid,b) for sid,b in judged if mask(b)]
            if not use:
                continue
            m = [b for _,b in use]
            table.append({"arm":arm,"stratum":name,"nodes":len(use),"anatomies":len({sid for sid,_ in use}),
                          "correct":sum(b["level"]==b["truth"] for b in m),
                          "null_correct":sum(b["baseline"]==b["truth"] for b in m),
                          "hard_matched":sum(b["hard_reachable"] for b in m),
                          "hard_correct":sum(b["hard_reachable"] and b["hard_level"]==b["truth"] for b in m),
                          "informative":sum(b["information"]>=cfg["margin_null_kl_min_nats"] for b in m),
                          "high_confidence_wrong":sum(b["probability_index"]>=.65 and b["level"]!=b["truth"] for b in m),
                          "median_entropy_nats":float(np.median([b["entropy"] for b in m]))})
    return table


def discrimination_summary(rows, cfg):
    table = []
    for arm in ("P3","P4","P5"):
        for stratum in PAIR_STRATA:
            for comparator in ("S2","V20"):
                macro, paired = [], []
                pooled = Counter()
                for case in rows:
                    pairs = [p for p in case["discrimination"] if p["arm"]==arm and stratum in p["strata"]
                             and p[comparator] is not None]
                    if not pairs:
                        continue
                    def assess(key):
                        wins = [p[key]*p["truth"] for p in pairs]
                        ties = sum(abs(w)<=1e-12 for w in wins)
                        return sum(w>1e-12 for w in wins)+.5*ties, ties
                    result, ties = assess("margin")
                    control, _ = assess(comparator)
                    macro.append((result/len(pairs),control/len(pairs)))
                    paired.append(((result-control)/len(pairs),1))
                    pooled.update(pairs=len(pairs),ties=ties)
                table.append({"arm":arm,"stratum":stratum,"comparator":comparator,"anatomies":len(macro),**pooled,
                              "macro":float(np.mean(macro,axis=0)[0]) if macro else None,
                              "comparator_macro":float(np.mean(macro,axis=0)[1]) if macro else None,
                              "paired_ci":boot(paired,cfg)})
    return table


def advancement(table, additional, cfg):
    base, p3, p6 = (table[k] for k in ("P0","P3","P6"))
    same = p6["vs_same"]
    ci = same["lumbar"]["fixed_ci"]
    checks = {"additional_gain_at_least_25":p6["lumbar"]-base["lumbar"]>=cfg["min_advancement_bins"],
              "additional_improved_anatomies":same["lumbar"]["fixed_improved_cases"]>=cfg["min_advancement_anatomies"],
              "additional_paired_improvement":bool(ci and ci[0]>0),
              "additional_propagation_beyond_direct_association":p6["lumbar"]>p3["lumbar"],
              "additional_full_identity_preserved":p6["full"]>=base["full"],
              "additional_shared_full_and_lumbar_preserved":all((same[k]["ratio"] or 0)>=cfg["min_preservation"] for k in SCOPES),
              "no_additional_catastrophe":not same["catastrophes"],
              "additional_coverage":len(additional)==21}
    return {"checks":checks,"component_pass":all(checks.values()),"historical_detector_route":"unavailable"}


def summarize_run(out, cfg):
    rows = [sealed(p) for p in sorted((out/"evaluator").glob("s*.json"))]
    counts = {k:sum(r["counts"][k] for r in rows) for k in ("maps","nodes","edges")}
    if counts != {"maps":1167,"nodes":2136,"edges":5235} or len(rows)!=44 or sum(r["visibility"]["frames"] for r in rows)!=37405:
        raise ValueError("Incomplete V21 lineage")
    original = [r for r in rows if r["stage"]==cfg["original_fold"]]
    additional = [r for r in rows if r["stage"] in cfg["replicated_folds"]]
    d28 = sorted(original+additional,key=lambda r:r["sid"])
    if len(original)!=7 or len(additional)!=21 or not all(r["detector"]["held"] for r in d28):
        raise ValueError("The locked detector-held routes did not reproduce")
    scopes = {"original_7":original,"additional_21":additional,"D28":d28,"all44_oracle":rows,
              **{k:[r for r in rows if r["cohort"]==k] for k in ("calibration","retrospective")}}
    tables = {name:summarize(gl, cfg, (*ACTUAL,*ORACLES)) for name,gl in scopes.items()}
    if [tables["D28"][k]["native"] for k in ("P0","S2","V19_F4","V20_S6","O1")] != [28652,29821,27398,28674,32040]:
        raise ValueError("Archived D28 baseline differs")
    if [tables["original_7"][k]["native"] for k in ("P0","P1","P2","O1")] != [7265,8276,7265,8285]:
        raise ValueError("Archived C1 comparison differs")
    decision = advancement(tables["additional_21"], additional, cfg)
    total = tables["D28"]["P6"]
    decision["checks"].update(
        d28_fixed_full_preserved=total["full"]>=tables["D28"]["P0"]["full"],
        d28_fixed_lumbar_improved=total["lumbar"]>tables["D28"]["P0"]["lumbar"],
        d28_preserved=all((total["vs_same"][k]["ratio"] or 0)>=cfg["min_preservation"] for k in SCOPES),
        d28_no_catastrophe=not total["vs_same"]["catastrophes"])
    decision["component_pass"] = all(decision["checks"].values())
    decision["generation"] = "eligible for bounded generation" if decision["component_pass"] else "gated off"
    detectors = {k:detector_summary(scopes[k]) for k in ("original_7","additional_21","D28")}
    detector_root = out.parent/read_json(V21)["detector"]
    lineage = {}
    for stage in (cfg["original_fold"], *cfg["replicated_folds"]):
        target = detector_root if stage==cfg["original_fold"] else out/"detector_replicas"/stage
        split = sealed(target/"split.json")
        ckpt = sealed(target/"models"/"C1"/"training.json")
        freeze = sealed(target/"inference_freeze.json")
        check(target/"policy.json",freeze["policy_sha256"])
        if sorted(split["held"]) != sorted(r["sid"] for r in d28 if r["stage"]==stage):
            raise ValueError(f"Detector test split mismatch for {stage}")
        lineage[stage] = {"split":split, "training":ckpt, "inference":freeze,
                          "policy":sealed(target/"policy.json"),
                          "held_lock":sealed(target/"held_provenance.json") if stage!=cfg["original_fold"] else None}
    archived = detectors["original_7"]["recognition"]["complete"]
    if not (np.isclose(archived["pooled_ap"],.9252,atol=.0001) and archived["tp"]==228
            and archived["positive"]==280 and detectors["original_7"]["localized"]==5):
        raise ValueError("Original detector metrics did not reproduce")
    stress = []
    for scope, group in scopes.items():
        for name in group[0]["stress"]:
            for arm in ("P5","P6"):
                results = [r["stress"][name][arm] for r in group]
                stress.append({"scope":scope,"test":name,"arm":arm,
                               "changed":sum(z["id"]!=r["selection"]["P0"]["id"] for r,z in zip(group,results,strict=True)),
                               "lumbar":sum(z["lumbar"] for z in results),"full":sum(z["full"] for z in results),
                               "lumbar_gained":sum(z["vs_same"]["lumbar"]["gained"] for z in results),
                               "lumbar_damaged":sum(z["vs_same"]["lumbar"]["damaged"] for z in results),
                               "catastrophes":[r["sid"] for r,z in zip(group,results,strict=True) if z["newly_catastrophic"]["vs_same"]]})
    summary_dir = out/"results"
    summary_dir.mkdir(exist_ok=True)
    cohorts = []
    for name, arms in tables.items():
        for k, vals in arms.items():
            if k in ARMS[1:] and name in ("all44_oracle","calibration","retrospective"):
                continue
            cohorts.append({"scope":name,"arm":k,**{x:y for x,y in vals.items() if x not in COMPARISONS},
                           **{f"{c}_{s}_{z}":v for c in COMPARISONS if c in vals for s in SCOPES for z,v in vals[c][s].items()},
                           **{f"{c}_catastrophes":vals[c]["catastrophes"] for c in COMPARISONS if c in vals}})
    per_case = [{"sid":r["sid"],"scope":r["stage"],"cohort":r["cohort"],"detector_held":r["detector"]["held"],
                 "landmark":r["detector"]["reason"],"reason":r["reason"] if k=="P6" else None,
                 "arm":k,"candidate":v["id"],"native":v["native"],"native_assigned":v["native_assigned"],
                 "native_regret":v["native_regret"],"native_den":r["denominators"]["native"],
                 "full":v["full"],"full_den":r["denominators"]["full"],"lumbar":v["lumbar"],
                 "lumbar_den":r["denominators"]["lumbar"],"catastrophe":v["newly_catastrophic"]["vs_same"],
                 "lumbar_gain":v["vs_same"]["lumbar"]["gained"],"lumbar_damage":v["vs_same"]["lumbar"]["damaged"],
                 "cluster_oracle":r["perfect"],"candidate_oracle":r["pool_oracle"]}
                for r in rows for k,v in r["selection"].items()]
    prop = [{"scope":k,**r} for k in ("original_7","additional_21","D28") for r in propagation_summary(scopes[k],cfg)]
    pairs = [{"scope":k,**r} for k in ("original_7","additional_21","D28") for r in discrimination_summary(scopes[k],cfg)]
    associations = [{"sid":r["sid"],"stage":r["stage"],"source":k,**h} for r in rows
                    for k,hs in (("actual",r["associations"]),
                                *((k,v["associations"]) for k,v in r["oracle_associations"].items())) for h in hs]
    recognition_rows = [{"scope":k,"denominator":name,**{a:b for a,b in q.items() if a!="counts"},
                         **{f"{label}_{stat}":v for label,counts in q["counts"].items() for stat,v in counts.items()}}
                        for k,v in detectors.items() for name,q in v["recognition"].items()]
    observed = [{"sid":r["sid"],"cohort":r["cohort"],"stage":r["stage"],"held":r["detector"]["held"],
                  "mode_available":r["detector"]["available"],"reason":r["detector"]["reason"],
                  **{k:v for k,v in r["visibility"].items() if k not in ("observed_frames","observed_uv")}} for r in rows]
    hard = [{"sid":r["sid"],"stage":r["stage"],"witnessed_changes":sum(v is not None for v in r["hard_path"]["witnesses"].values()),
             "unsupported_changes":len(r["hard_path"]["unreachable"]),
             "unsupported_measured_mass":r["hard_path"]["unsupported_measured_mass"]} for r in rows]
    receipt(summary_dir/"detector_lineage.json",lineage)
    for name, data in (("per_cohort",cohorts),("observability",observed),("hard_path",hard),("per_anatomy",per_case),("propagation",prop),("matched_pairs",pairs),
                       ("associations",associations),("detector",recognition_rows),("sensitivity",stress),
                       ("node_beliefs", [{"sid":r["sid"],**b} for r in rows for b in r["beliefs"]])):
        write_csv(summary_dir/f"{name}.csv",data)
    receipt(summary_dir/"summary.json", {"decision":decision,"tables":tables,"detectors":detectors,
                "counts":counts,"runtime":{"actor_seconds":sum(r["actor_seconds"] for r in rows),
                                          "evaluation_seconds":sum(r["seconds"] for r in rows)},
                "cluster_oracle_d28":sum(r["perfect"] for r in d28),"job":os.getenv("SLURM_JOB_ID")})
    print(decision,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("action",choices=("cases","summarize"))
    cli.add_argument("--shard",type=int,default=0)
    cli.add_argument("--workers",type=int,default=1)
    args = cli.parse_args()
    cfg = read_json(PROTOCOL)
    verify_lock(args.out)
    if args.action=="summarize":
        summarize_run(args.out,cfg)
    else:
        _, v17, manifest = inputs(args.root,V18)
        for sid in sorted(manifest["cases"])[args.shard::args.workers]:
            evaluate_case(args.root,args.out,sid,v17,cfg)
