"""Replay frozen V13.2 numbering and diagnose three development-exposed cases offline."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_study import json_value
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v13_data import ARMS
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_evaluate import _matched_levels, reference_domains
from .stage1_landmark_v131_run import cluster_score, original_case
from .stage1_landmark_v132_data import scenes
from .stage1_landmark_v132_evaluate import _qualified_owners, aggregate, compare, measure
from .stage1_landmark_v132_rules import (
    TRACKS, absolute_paths, candidates, gap_options, paths, solve, tracks,
)
from .stage1_landmark_v132_run import context, infer, oracles, parameters, relative_oracle, score_case, start_oracle

CASES = ("s0344", "s1372", "s1233")
BASELINES = ("B0", "B2", "B3", "B4", "B4/best")
LEVELS = tuple(range(1, 6))


def old_release(root):
    return root/"stage1-model-b-v13-2-20261207"


def lineage(root, release):
    selection = sealed(release/"selection.json")
    manifest = sealed(release/"actor_freeze.json")
    check(release/"selection.json", manifest["selection_sha256"])
    repair = sealed(release/"evaluator_repair.json")
    check(release/"selection.json", repair["parent_selection_sha256"])
    check(release/"actor_freeze.json", repair["actor_freeze_sha256"])
    code = dict(selection["code"])
    if code[repair["path"]] != repair["before"]:
        raise ValueError("Archived V13.2 evaluator repair did not preserve actor selection")
    code[repair["path"]] = repair["after"]
    for name, digest in code.items():
        check(Path(name), digest)
    for name, digest in selection["inputs"].items():
        check(release/f"{name}.json", digest)
    source = sealed(release/"source_manifest.json")
    for name, digest in source["sha256"].items():
        check(Path(name), digest)
    historical = root/"stage1-model-b-v13-1-20261207"
    for name, digest in sealed(historical/"source_manifest.json")["source_sha256"].items():
        check(Path(name), digest)
    expected = set(source["roles"]["calibration"]+source["roles"]["retrospective"])
    if set(manifest["actors"]) != expected or len(source["roles"]["retrospective"]) != 12:
        raise ValueError("Unexpected membership in the V13.2 actor release")
    if (selection["arm"],selection["method"],selection["margin"]) != ("R2","B4",.25):
        raise ValueError("Unexpected V13.2 locked configuration")
    return selection, manifest


def confusion(expected, predicted):
    """Keep unresolved labels in the denominator and use the signed predicted minus reference convention."""
    expected = np.asarray(expected, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    if expected.shape != predicted.shape or not (
        np.isin(expected, LEVELS).all() and np.isin(predicted, range(6)).all()
    ):
        raise ValueError("Invalid target level confusion inputs")
    columns = (*LEVELS, 0)
    counts = np.bincount((expected-1)*6+(predicted-1)%6, minlength=30).reshape(5,6)
    total = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(100*counts,total,out=np.zeros_like(counts,dtype=float),where=total>0)
    errors = dict(Counter(map(int,(predicted-expected)[predicted>0])))
    return {"levels":LEVELS, "columns":(*columns[:-1], "UNKNOWN"), "counts":counts,
            "row_percentages":percentages, "row_denominators":total[:,0], "signed_errors":errors}


def shift_only(result, shift):
    def shifted(level):
        return level+shift if level is not None and level+shift in LEVELS else None

    labels = []
    for row in result["clusters"]:
        level = shifted(row["level"])
        if row["level"] is not None and level is None:
            row = {**row,"reason_code":"outside_scope","outside_scope":True}
        labels.append({**row,"level":level})
    positions = [{**p,"level":shifted(p["level"])} for p in result["positions"]]
    latent = [{**p,"level":shifted(p["level"])} for p in result["latent_positions"]]
    return {**result,"clusters":labels,"positions":positions,"latent_positions":latent,
            "first_level":shifted(result["first_level"])}


def measure_compact(actor, result, ref, base, reference):
    measured = measure(actor,result,ref,base,reference)
    return {**measured["domains"]["target_semantic"],"numbered_strict":measured["numbered_50"],
            "numbered_75":measured["numbered_75"],"eligible_instances":measured["eligible_instances"],
            "first_level":result["first_level"],"order":measured["order"]}


def owner_sets(nodes, owners):
    return [sorted({owners[i] for i in group["members"] if i in owners}) for group in nodes]


def reference_compatible_path(nodes, owners, expected, prior, cfg):
    """Check reference-pure group and step feasibility without using a beam."""
    previous = {}
    available = {}
    for step, level in enumerate(expected):
        possible = [i for i, v in enumerate(owners) if v == [level]]
        available[str(level)] = len(possible)
        current = {}
        for i in possible:
            here = nodes[i]
            members = frozenset(here["members"])
            if step == 0:
                current[i,members] = (here["reward"],(i,))
                continue
            for (j,used),(score,trail) in previous.items():
                earlier = nodes[j]
                if i <= j:
                    continue
                if used & members:
                    continue
                same = set(here["tracks"]) & set(earlier["tracks"])
                scan = bool(same and set(here["lanes"]) & set(earlier["lanes"]))
                jumps = dict(gap_options(here["center"]-earlier["center"],prior["spacing"],cfg,scan))
                steps = int(owners[j][0]-level)
                if steps not in jumps:
                    continue
                proposed=(score+here["reward"]-jumps[steps]+.10*bool(same),trail+(i,))
                state = (i,used | members)
                if state not in current or proposed > current[state]:
                    current[state]=proposed
        previous=current
        if not previous:
            return {"feasible":False,"first_level_without_feasible_prefix":level,
                    "available_groups_through_failure":available}
    if not previous:
        return {"feasible":False,"first_level_without_feasible_prefix":None,
                "available_groups_through_failure":available}
    score,path=max(previous.values())
    return {"feasible":True,"relative_score":score,"group_indices":path,
            "available_groups_through_failure":available}


def audit_search(rows, anchor, prior, cfg, margin, owners, expected, start):
    independent = tracks(rows,prior,cfg)
    nodes = candidates(rows,independent,prior,cfg,(0,1,2),"weighted")
    known = owner_sets(nodes,owners)
    rep = {p["representative"] for chain in independent.values() for p in chain["positions"]}
    suppressed = {i:p["representative"] for chain in independent.values() for p in chain["positions"]
                  for i in p["members"] if i != p["representative"]}
    eligible = {r["id"] for r in rows if r["track"] and r["point_count"]>=cfg["minimum_points"]}
    group_members = {i for n in nodes for i in n["members"]}
    stages = {}
    for level in expected:
        own = {i for i,v in owners.items() if v == level}
        stages[str(level)] = {
            "qualified_clusters":sorted(own), "track_eligible":sorted(own & eligible),
            "track_representatives":sorted(own & rep),
            "suppressed":{"%s"%i:suppressed[i] for i in sorted(own & suppressed.keys())},
            "candidate_members":sorted(own & group_members),
            "unmixed_candidates":[i for i,k in enumerate(known) if k==[level]],
            "mixed_candidates":[i for i,k in enumerate(known) if level in k and len(k)>1],
        }
    # Use the frozen beam and change only the two search caps in the wider replay.
    paired = Counter()
    center = {r["id"]:r["s_common"] for r in rows}
    by_track = {p["representative"]:t for t, c in independent.items() for p in c["positions"]}
    known_reps = sorted(rep & owners.keys())
    radius = cfg["position_radius_fraction"]*prior["spacing"]
    for a_index, a in enumerate(known_reps):
        for b in known_reps[a_index+1:]:
            if by_track[a] == by_track[b]:
                continue
            owner_distance = abs(owners[a]-owners[b])
            if owner_distance > 1:
                continue
            key = "same_level" if owner_distance==0 else "adjacent_levels"
            paired[f"{key}_all"] += 1
            paired[f"{key}_within_seed_radius"] += int(abs(center[a]-center[b])<=radius)
    searches = {}
    for name, params in (("frozen",cfg),("wider",{**cfg,"beam_per_position":16,"sequence_limit":128})):
        fw,bw = [paths(nodes,prior,params,cfg["lumbar_levels"],direction) for direction in (1,-1)]
        absolute = absolute_paths(fw,bw,nodes,anchor,prior,params,True,None,True)
        relative_full = []
        for rank, (value, ids, slots) in enumerate(fw,1):
            if len(ids) != len(expected) or [known[i] for i in ids] != [[j] for j in expected]:
                continue
            if tuple(expected[0]-j for j in expected) == slots:
                relative_full.append({"rank":rank, "relative_score":value,"groups":ids,"slots":slots})
        firsts = sorted({ids[0] for _,ids,_ in fw})
        firsts = [{"group":i,"center_mm":nodes[i]["center"],"owners":known[i],
                   "gap_mm":None if anchor["s"] is None else nodes[i]["center"]-anchor["s"]}
                  for i in firsts]
        indexed = []
        for rank,h in enumerate(absolute,1):
            guess = [h["first_level"]-t for t in h["slots"]]
            held = [known[i] for i in h["positions"]]
            indexed.append({**h,"rank":rank,"levels":guess,"owners":held,
                            "relative_score":h["score"]+h["anchor_cost"]+h["reverse_cost"],
                            "correct_start":bool(start is not None and held[0]==[start[1]] and guess[0]==start[1]),
                            "all_groups_owner_compatible":all(k==[v] for k,v in zip(held,guess,strict=True)),
                            "in_consensus_margin":h["score"]>=absolute[0]["score"]-margin})
        hypotheses = [h for h in indexed if h["all_groups_owner_compatible"] and h["levels"]==list(expected)]
        searches[name] = {"relative_paths":len(fw),"reverse_paths":len(bw),
                          "first_positions":firsts,"absolute_hypotheses":indexed,
                          "fully_compatible_relative_paths":relative_full,
                          "best_full_absolute_rank":hypotheses[0]["rank"] if hypotheses else None,
                          "best_correct_start_rank":next((h["rank"] for h in indexed if h["correct_start"]),None)}
    return {"groups":[{**n,"group":i,"qualified_owners":known[i]} for i,n in enumerate(nodes)],
            "stages_by_level":stages,
            "paths":searches,"unpruned_reference_compatible_chain":reference_compatible_path(
                nodes,known,expected,prior,cfg),
            "direct_cross_track_pair_counts":dict(paired),"radius_mm":radius}


def track_inventory(data, observability, actor, ref, matched, owners):
    target = reference_domains(ref)["target_semantic"]
    archived = data["rules"]["B4"]
    predicted = {r["id"]:r for r in archived["clusters"]}
    group_for = {i:n for n,p in enumerate(archived["positions"]) for i in p["members"]}
    clusters = {}
    for row in data["descriptors"]:
        cid = row["id"]
        qualified = target & (actor["membership"] == cid)
        levels = dict(Counter(map(int,ref["owner"][qualified])))
        outcome = predicted[cid]
        clusters[str(cid)] = {
            "track":row["track"],"geometric_side":row["geometric_side"],"part":row["part"],
            "extent_mm":row["extent"],"median_mm":row["median"],"offset_adjusted_s_mm":row["s_common"],
            "semantic_confidence_quantiles":row["confidence"],"reliability":row["reliability"],
            "measured_vertices":row["point_count"],"qualified_owner_counts":levels,
            "qualified_majority_owner":owners.get(cid), "matched_owner":matched.get(cid),
            "consensus_group":group_for.get(cid),"relative_slot":outcome["relative"],
            "final_level":outcome["level"],"reason":outcome["reason_code"],
        }
    levels = {}
    for level, observed in observability["levels"].items():
        levels[level] = {}
        for name in TRACKS:
            track = observed["tracks"][name]
            cid = track["clusters"]["R2"]["cluster_id"]
            levels[level][name] = {"audit":track,"matched_cluster":clusters.get(str(cid)),
                                   "observed_clusters":[int(i) for i,r in clusters.items()
                                       if r["track"]==name and int(level) in r["qualified_owner_counts"]]}
    return {"levels":levels,"clusters":clusters}


def inspect_case(item, data, baseline, ref, reference, x, visits, obs, old_measured,
                 original, prior, fit, cfg, selection, frozen_oracles):
    actor = item[3]["R2"]
    result = data["rules"]["B4"]
    original_anchor = original_case(x,visits,actor,original,prior,fit["old_margin"])[1]
    margin = selection["margin"]
    absolute = maps(actor,result)[0]
    target = reference_domains(ref)["target_semantic"]
    matched = _matched_levels(ref,baseline,.50)
    labels = {r["id"]:r["level"] for r in result["clusters"]}
    owners = _qualified_owners(actor,ref,target)
    expected = sorted({int(r["identity"][1]) for r in ref["references"] if r["eligible"]},reverse=True)
    start = start_oracle(x,ref,prior)
    width = result["anchor"].get("uncertainty_mm")
    scale = float(np.hypot(prior["gap_sd"],(width or 5.)/1.645))
    gap_options_mm = {str(level):prior["gap"]+(5-level)*prior["spacing"] for level in LEVELS}
    anchor = {
        "original_edge_mm":original_anchor["s"],"corrected_edge_mm":result["anchor"]["s"],
        "reference_edge_mm":reference["s"],"signed_corrected_error_mm":old_measured["anchor"]["signed_error_mm"],
        "absolute_corrected_error_mm":old_measured["anchor"]["absolute_error_mm"],
        "signed_original_error_mm":float(original_anchor["s"]-reference["s"])
            if original_anchor["s"] is not None and reference["s"] is not None else None,
        "fitting_uncertainty_interval_mm":result["anchor"]["interval"],"corrected_valid":result["anchor"]["valid"],
        "combined_edge_and_gap_scale_mm":scale,"expected_first_gap_mm":gap_options_mm,
        "max_standardized_gap_residual":cfg["anchor_sigma_limit"],
        "selected_first_level":result["first_level"],"qualified_first_position_mm_and_level":start,
        "qualified_l5_points":int((target & (ref["owner"]==5)).sum()),
        "eligible_l5_instances":sum(r["eligible"] and r["identity"].startswith("L5_") for r in ref["references"]),
    }
    search = audit_search(data["descriptors"],result["anchor"],prior,cfg,margin,owners,expected,start)
    solved_oracles = oracles(x,visits,actor,data,ref,reference,original,prior,cfg,margin)
    for key in ("A","Start","Relative","C","Perfect"):
        if json_value(solved_oracles[key]["score"]) != frozen_oracles[key]["score"]:
            raise ValueError(f"Archived diagnostic score differs at {item[0]}/{key}")
    true_anchor = {**reference,"source":"reference edge","uncertainty_mm":0.}
    oracle_groups = relative_oracle(data["descriptors"],actor,ref)
    for key, kwargs in (("A+Relative",{"anchor":true_anchor}),
                        ("Start+Relative",{"anchor":result["anchor"],"start":start})):
        numbering = solve(data["descriptors"],prior=prior,cfg=cfg,method="B4",margin=margin,
                          oracle_positions=oracle_groups,**kwargs)
        solved_oracles[key] = {"numbering":numbering,"score":measure(actor,numbering,ref,baseline,reference),
                               "reference_membership":False}
    shifted = {f"{offset:+}":measure_compact(actor,shift_only(result,offset),ref,baseline,reference)
               for offset in (-2,-1,0,1,2)}
    wide_result = solve(data["descriptors"],result["anchor"],prior,
                        {**cfg,"beam_per_position":16,"sequence_limit":128},"B4",margin=margin)
    dominant = (Counter(map(int,(absolute-ref["owner"])[target & (absolute>0) & (absolute!=ref["owner"])]))
                .most_common(1))
    facts = []
    if dominant:
        shift, count = dominant[0]
        assigned = old_measured["domains"]["target_semantic"]["assigned"]
        facts.append(f"{count:,}/{assigned:,} assigned qualified target points have signed error {shift:+}.")
    facts.append("The frozen beam retained a fully owner-compatible relative chain." if
        search["paths"]["frozen"]["fully_compatible_relative_paths"] else
        "The frozen beam contained no full relative chain with unambiguous qualifying owners.")
    collected = old_measured["domains"]["target_semantic"]["correct"]
    for key in ("A","Start","Relative"):
        change = solved_oracles[key]["score"]["domains"]["target_semantic"]["correct"]-collected
        facts.append(f"Oracle {key} changes correct target points by {change:+,}.")
    return {"mechanism":" ".join(facts),
            "confusion":{"target_points":confusion(ref["owner"][target],absolute[target]),
                         "matched_instances":confusion(list(matched.values()),[labels[i] or 0 for i in matched])},
            "anchor":anchor,"inventory":track_inventory(data,obs,actor,ref,matched,owners),"search":search,
            "propagation":compare(actor,data["rules"]["B3"],result,ref,baseline),
            "oracles":solved_oracles,"shift_only":shifted,
            "wider_beam":measure_compact(actor,wide_result,ref,baseline,reference),
            "baseline":old_measured}


def diagnose(root,out):
    release = old_release(root)
    selection, manifest = lineage(root,release)
    cfg, original, fit, _ = parameters(root)
    expected = sealed(release/"retrospective.json")["cases"]["retrospective"]
    obs = sealed(release/"observability_retrospective.json")["cases"]
    archived_oracles = sealed(release/"evaluator_oracles.json")
    good = [sid for sid,v in expected.items() if v["R2"]["B4"]["exact_observed_chain"] and sid not in CASES]
    control = max(good,key=lambda sid:(expected[sid]["R2"]["B4"]["domains"]["target_semantic"]["correct"]/
        expected[sid]["R2"]["B4"]["domains"]["target_semantic"]["qualified"],sid))
    reproduced = {}
    detailed = {}
    sources = {str(release/f"{name}.json"):file_sha256(release/f"{name}.json")
               for name in ("source_manifest","selection","actor_freeze","retrospective",
                            "evaluator_oracles","observability_retrospective","evaluator_repair")}
    replay = {str(p):file_sha256(p) for p in (Path(__file__).resolve(),
              Path(__file__).with_name("stage1_landmark_v132_rules.py").resolve(),
              Path(__file__).with_name("stage1_landmark_v132_run.py").resolve())}
    for item in scenes(root,"retrospective"):
        sid = item[0]
        path = release/"actor"/f"{sid}.json"
        sources[str(path)] = check(path,manifest["actors"][sid])
        archived = sealed(path)
        x,visits,ref,reference = score_case(item,original)
        prepared = context(item,root,cfg,original,fit)
        reproduced[sid] = {}
        for arm in ARMS:
            actor = item[3][arm]
            base = cluster_score(actor,ref)
            old = archived[arm]
            for row in old["descriptors"]:
                np.testing.assert_array_equal(row["vertices"],np.flatnonzero(actor["membership"]==row["id"]))
            results = {}
            for method in BASELINES:
                fresh = infer(prepared[arm],fit["prior"],cfg,method,selection["margin"])
                for actual, previous in zip(maps(actor,fresh),maps(actor,old["rules"][method]),strict=True):
                    np.testing.assert_array_equal(actual,previous)
                metrics = measure(actor,fresh,ref,base,reference)
                if json_value(metrics)!=expected[sid][arm][method]:
                    raise ValueError(f"Archive replay score differs for {sid}/{arm}/{method}")
                results[method]=metrics
            reproduced[sid][arm]=results
            if arm=="R2" and (sid in CASES or sid == control):
                detailed[sid] = inspect_case(item,old,base,ref,reference,x,visits,obs[sid],results["B4"],
                                             original,fit["prior"],fit,cfg,selection,archived_oracles[sid][arm])
        print("V13.2 frozen baseline reproduced",sid,flush=True)
    summary={arm:{m:aggregate([v[arm][m] for v in reproduced.values()]) for m in BASELINES} for arm in ARMS}
    target=summary["R2"]["B4"]["domains"]["target_semantic"]
    structured=summary["R2"]["B4"]["structures"]
    if (target["correct"],target["assigned"],target["qualified"],structured["numbered_50"],
        structured["numbered_75"],structured["qualified"])!=(9830,12294,14083,166,152,239):
        raise ValueError("Locked R2/B4 aggregate did not reproduce")
    receipt(out/"failure_cases.json",{"cases":detailed,"failed_cases":CASES,"control":control,
            "control_policy":"Highest target overall accuracy among exact observed chain R2/B4 cases outside the three specified cases, lexicographically greatest ID breaks ties.",
            "reproduction":{"cases":reproduced,"summary":summary},"source_sha256":sources,
            "replay_code_sha256":replay,
            "scope":"Evaluator only. All 12 subjects were exposed in the V13.2 retrospective analysis."})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    diagnose(args.root,args.out)
