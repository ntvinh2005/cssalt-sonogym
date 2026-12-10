"""Measure availability and emitted numbering with separate evaluation references."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt, emit
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_run import cluster_score
from .stage1_landmark_v134a_evaluate import score
from .stage1_landmark_v134a_ordinal import _options, _track_search, align_tracks
from .stage1_landmark_v134a_rules import absolute_hypotheses, key_of, propagate
from .stage1_landmark_v134b_rules import repair_tracks
from .stage1_landmark_v138_graph import cohorts, items
from .stage1_landmark_v142 import frozen_pool, labels_of
from .stage1_landmark_v151 import STAGES, load_actor, load_stage, score_case
from .stage1_transition_v152_evaluate import held_prediction, verify
from .stage1_transition_v152_model import aggregate_landmark, load_case
from .stage1_landmark_v153 import (
    AXIS, SPEC, V152, absolute_starts, generate_arm, ideal_region, inputs, relative_alignments, sacrum,
)

GATES = ("U2/0","U2/2","U2/5","U3/0","U3/2","U3/5")


def point_counts(actor,ref,oracle):
    return {int(i): np.bincount(ref["owner"][oracle.target & (actor["membership"]==i)].astype(int), minlength=6)
            for i in np.unique(actor["membership"])}


def count(labels,counts):
    return sum(int(counts[int(i)][level]) for i,level in labels.items() if level)


def best(labels,counts):
    return max((count(value,counts) for value in labels),default=0)


def track_maps(positions,representatives=False):
    for first in range(5,positions[-1]["slot"]-positions[0]["slot"],-1):
        yield {i:first-p["slot"]+positions[0]["slot"] for p in positions
               for i in ([p["representative"]] if representatives else p["members"])}


def diagnose(root,out,stage):
    settings = read_json(SPEC)
    if sealed(out/"protocol.json")!=settings:
        raise ValueError("Diagnosis protocol differs from the frozen settings")
    state = load_stage(root,stage)
    role,base,folder,_,setup,ctx,_,_ = state
    baseline = sealed(out/"reproduction"/f"{stage}.json")
    check(out/"reproduction"/f"{stage}.json",sealed(out/"reproduction.json")["receipts"][stage])
    cache = sealed(folder/"pools.json")
    if cache["prior"]!=setup["prior"]:
        raise ValueError("Archived pool priors differ")
    archive,_,_ = cohorts(root)
    selected = set(ctx["validation"]) & set(settings["diagnostic_anatomies"])
    records = {}
    for sid,_,scene,_,args in items(root,archive,role,ctx["validation"]):
        loaded = load_actor(root,sid,state)
        n,pool,b0,anchors,a1 = inputs(root,sid,state)
        reproduced,_ = frozen_pool(a1,cache["pools"][sid],setup,n)
        if [key_of(h) for h in reproduced]!=[key_of(h) for h in pool]:
            raise ValueError(f"Archived raw A1 changed on {sid}")
        actor,ref,oracle,record = score_case(root,sid,state,loaded,args)
        np.testing.assert_array_equal(actor["xyz_mm"],scene["xyz"])
        np.testing.assert_array_equal(actor["vertex_index"],scene["vertex_index"])
        for i,h in enumerate(pool):
            if propagate(h,n.by_id,n.prior,n.cfg,n.extent,True)!=h["completed"]:
                raise ValueError(f"Archived cautious propagation changed on {sid}, candidate {i+1}")
            record(i)
        hist = point_counts(actor,ref,oracle)
        records[sid] = {"raw":best([h["labels"] for h in pool],hist),
                        "completed":best([h["completed"] for h in pool],hist),
                        "count":len(pool),**baseline[sid]}
        if sid not in selected:
            n.clear()
            continue
        ref_best = {i:int(np.argmax(hist[i][1:]))+1 for i in n.by_id if np.sum(hist[i][1:])}
        local = repair_tracks(n.rows,n.tracks,n.cfg,n.protocol)
        track_rows = {}
        for name,t in n.tracks.items():
            members = sorted((r for r in n.rows if r["track"]==name),key=lambda r:(r["s_common"],r["id"]))
            eligible = [r for r in members if r["id"] not in t["rejected"]]
            before_cap = []
            for direction in ("forward","backward"):
                _track_search(eligible,t["spacing_mm"],t["scale_mm"],n.old["lumbar_levels"],n.cfg,direction,before_cap)
            stages = {"pre_track_output_cap":before_cap,"forward":t["hypotheses"],"backward":t["reverse_hypotheses"],
                      "independent_alignment_options":_options(t,n.cfg["ordinal_track_hypotheses"]),
                      "repaired_alignment_options":_options(local[name],12)}
            pure = [r["id"] for r in eligible if r["id"] in ref_best and max(hist[r["id"]][1:])>=.8*sum(hist[r["id"]][1:])]
            track_rows[name] = {
                "cluster_oracle":sum(int(max(hist[r["id"]][1:])) for r in members),
                "eligible_cluster_oracle":sum(int(max(hist[r["id"]][1:])) for r in eligible),
                "pure_order_inversions":[(i,j) for i,j in combinations(pure,2) if ref_best[i]<ref_best[j]],
                "stage":{label:{"paths":len(paths),"best":best((m for p in paths for m in track_maps(p["positions"])),hist),
                                 "representatives_best":best((m for p in paths for m in track_maps(p["positions"],True)),hist)}
                         for label,paths in stages.items()},
            }
        earlier = []
        by_mode = relative_alignments(n)
        for name,opts,cfg in (("local",local,{**n.cfg,"ordinal_track_hypotheses":12}),
                              ("longitudinal",n.tracks,n.cfg)):
            reproduced_alignments = align_tracks(n.rows,opts,n.prior,cfg,n.priors,before_output=earlier)
            if reproduced_alignments!=by_mode[name]:
                raise ValueError("Alignment trace changed the legacy result")
        alignments = sum(by_mode.values(),[])
        all_candidates = []
        filtered = []
        capped = []
        for anchor_index,anchor in enumerate(anchors):
            replay = absolute_hypotheses(alignments,anchor,n.prior,n.priors,n.cfg)
            capped.extend(h["labels"] for h in replay)
            this = []
            for j,alignment in enumerate(alignments):
                for first,labels in absolute_starts(alignment):
                    residuals,passed,_ = sacrum(n,anchors,alignment,first)
                    if anchor_index==0:
                        all_candidates.append({"alignment":j,"start":first,"correct":count(labels,hist),
                                               "residuals":residuals,"passing_anchor_indices":passed,"labels":labels})
                    if anchor_index in passed:
                        this.append(labels)
            if [key_of(h) for h in replay]!=[key_of({"labels":h}) for h in this[:n.cfg["pool_limit_per_generator"]]]:
                raise ValueError("Legacy start admission audit changed")
            filtered.extend(this)
        untracked = {r["id"] for r in n.rows if not r["track"]}
        records[sid]["diagnosis"] = {"track":track_rows,"relative_alignments":len(alignments),
            "cluster_impurity_or_unrepresented":int(oracle.target.sum()-oracle.mask.sum()),
            "untracked_cluster_oracle":sum(int(max(hist[i][1:])) for i in untracked),
            "final_alignment_states_before_beam":len(earlier),
            "best_before_final_alignment_beam":best((labels for a in earlier for _,labels in absolute_starts(a)),hist),
            "best_before_sacrum":max((h["correct"] for h in all_candidates),default=0),
            "best_after_sacrum":best(filtered,hist),"best_after_start_cap":best(capped,hist),
            "legal_starts":all_candidates}
        n.clear()
    receipt(out/"diagnostics"/f"{stage}.json",records)
    print("reproduced raw and completed maps",stage,len(records),flush=True)


def replay_detector(root,out):
    source = root/V152
    state = load_stage(root,"fold-1")
    role,_,_,_,_,ctx,_,_ = state
    archive,_,_ = cohorts(root)
    plan = sealed(source/"policy.json")
    frozen = sealed(source/"inference_freeze.json")
    check(source/"policy.json",frozen["policy_sha256"])
    published = sealed(source/"evaluator.json")
    integration = sealed(source/"integration_freeze.json")
    check(source/"inference_freeze.json",integration["inference_sha256"])
    cfg = read_json(Path("experiments/multi_anatomy/stage1_model_c_v15_2/protocol.json"))
    results = {}
    for sid,_,_,_,args in items(root,archive,role,ctx["validation"]):
        load = load_actor(root,sid,state)
        n,pool,index,_,_,_ = load
        a = load_case(source,sid,False)
        p = held_prediction(source,frozen,"C1",sid)
        evidence = aggregate_landmark(a,p,plan["arms"]["C1"]["threshold"],cfg)
        center = evidence.get("center_mm")
        predicted = (np.array(center)*AXIS,np.array(plan["fitting_extent_robot_mm"])) if center is not None else None
        result = verify(n,pool,index,ctx["offsets"],predicted,cfg["radii_mm"])
        expected = source/"actor"/f"{sid}.json"
        check(expected,integration["cases"][sid])
        if result["choices"]!=sealed(expected)["arms"]["C1"]["verification"]["choices"]:
            raise ValueError("V15.2 C1 verification decision changed")
        _,_,_,record = score_case(root,sid,state,load,args)
        i = result["choices"]["U3/5"]
        x,levels = record(i)
        np.testing.assert_array_equal(levels,npz(source/"review"/"maps"/"measured"/f"{sid}.npz")["B2_U3_5"])
        want = published["cases"][sid]["numbering"]["B2/U3/5"]
        from .stage1_landmark_v81_data import json_value
        if json_value(x)!={k:want[k] for k in ("score","transitions")}:
            raise ValueError("V15.2 C1/U3 evaluation changed")
        results[sid] = {**x,"candidate_index":i,"choice":result["choices"]}
        n.clear()
    totals = [sum(x["score"]["domains"]["target_semantic"][k] for x in results.values()) for k in ("correct","qualified")]
    if totals != [7979,8372]:
        raise ValueError("V15.2 pilot total changed")
    receipt(out/"detector_reproduction.json",{"cases":results,"totals":totals,
                                              "source_seal_sha256":file_sha256(source/"integration_freeze.json")})


def evaluate(root,out,stage,mode):
    state = load_stage(root,stage)
    role,base,folder,_,setup,ctx,release,_ = state
    archive,_,_ = cohorts(root)
    p = out/"actors"/mode/stage
    seal = sealed(p/"seal.json")
    check(out/"protocol.json",seal["protocol_sha256"])
    rows = {}
    for sid,_,_,_,args in items(root,archive,role,ctx["validation"]):
        check(p/f"{sid}.json",seal["anatomies"][sid])
        saved = sealed(p/f"{sid}.json")
        check(release/"actor"/f"{sid}.json",saved["source_sha256"])
        loaded = load_actor(root,sid,state)
        n,pool,b0,anchors,_ = inputs(root,sid,state)
        actor,ref,oracle,record = score_case(root,sid,state,loaded,args)
        original,old_labels = record(None)
        fit = npz(folder/"S2/evaluator"/f"{sid}.npz")
        good = {k:oracle.target&(v==ref["owner"]) for k,v in (("A1",old_labels),("R2",fit["R2"]))}
        structure = cluster_score(actor,ref)
        edge = sealed(base/"graph"/sid/"evaluation.json")["fitting"]["reference_edge"]
        hist = point_counts(actor,ref,oracle)
        old_raw = best([h["labels"] for h in pool],hist)
        old_completed = best([h["completed"] for h in pool],hist)
        qualified = int(oracle.target.sum())

        def scored(numbering):
            level = maps(actor,numbering)[0]
            positive = oracle.target&(level==ref["owner"])
            return {"score":score(actor,numbering,ref,structure,edge,oracle),
                    "transitions":{k:{"preserved":int((v&positive).sum()),"damaged":int((v&~positive).sum()),
                                      "gained":int((~v&positive).sum())} for k,v in good.items()}},level

        rows[sid] = {"cohort":role,"qualified":qualified,"perfect":int(oracle.mask.sum()),"original":original,
                     "G0":{"raw":old_raw,"completed":old_completed,"candidates":len(pool)},"arms":{}}
        actual_layers = {"A1":old_labels}
        def reconstruct(h):
            result = n.apply([h],[],0.,setup["policy"][1],anchor=anchors[h["anchor_index"]],
                             anchors=[*n.anchors,*anchors[1:]])
            if labels_of(result)!=h["completed"]:
                raise ValueError(f"{sid}: completed hypothesis differs")
            return result

        ceiling_layers = {"original_ceiling":maps(actor,reconstruct(max(pool,key=lambda h:count(h["completed"],hist))))[0]} if pool else {}
        prev_best = ceiling_layers.get("original_ceiling",np.zeros_like(old_labels))
        previous_correct = oracle.target&(prev_best==ref["owner"])
        for arm,result in saved["results"].items():
            additions = [{**h,**{k:{int(i):v for i,v in h[k].items()} for k in ("labels","completed")}}
                         for h in result["additions"]]
            candidates = pool+additions
            raw = [count(h["labels"],hist) for h in candidates]
            complete = [count(h["completed"],hist) for h in candidates]
            i = max(range(len(complete)),key=complete.__getitem__) if complete else None
            completed = complete[i] if i is not None else 0
            prefix = arm.replace("/","_").replace("-","_")

            discoveries = {}
            if completed>old_completed:
                winner = candidates[i]
                after = maps(actor,reconstruct(winner))[0]
                ceiling_layers[prefix+"_ceiling"] = after
                correct = oracle.target & (after==ref["owner"])
                discoveries = {"index":i,"provenance":winner["provenance"],"omitted_clusters":winner["omitted_clusters"],
                               "omitted_reliability":winner["omitted_reliability"],
                               "correct_points_newly_exposed":int((correct&~previous_correct).sum()),
                               "correct_points_not_retained":int((previous_correct&~correct).sum()),
                               "s2_selected_ceiling":result["s2"] is not None and labels_of(result["s2"])==winner["completed"]}
            choices = {}
            for name,index in result["choices"].items():
                value,level = (original,old_labels) if index is None else scored(reconstruct(candidates[index]))
                choices[name] = {**value,"candidate_index":index}
                if (name.endswith("/5") or name=="grouping") and index is not None:
                    actual_layers[prefix+"_"+name.replace("/","_")] = level
            value,levels = (original,old_labels) if result["s2"] is None else scored(result["s2"])
            choices["S2"] = {**value,"changed":result["s2"] is not None}
            if choices["S2"]["changed"]:
                actual_layers[prefix+"_S2"] = levels
            changes = result["feature_changes"]
            rows[sid]["arms"][arm] = {"raw":max(raw,default=0),"completed":completed,
                "best_new":max(complete[len(pool):],default=0),"discovery":discoveries,
                "stages":result["statistics"],"choices":choices,"landmark_available":result["landmark_available"],
                "feature_audit":{"changed":sum(v["archived"]!=v["expanded"] for v in changes),
                                 "max_shift":max((abs(v["archived"]-v["expanded"]) for v in changes),default=0.)}}
        if len(ceiling_layers)>1 or len(actual_layers)>1:
            emit(out/"maps"/mode/stage/f"{sid}.npz",vertex_index=actor["vertex_index"],
                 xyz_mm=actor["xyz_mm"],membership=actor["membership"],**actual_layers)
            emit(out/"maps"/mode/stage/f"{sid}_evaluator.npz",vertex_index=actor["vertex_index"],
                 qualified=oracle.target,reference_level=np.where(oracle.target,ref["owner"],0),**ceiling_layers)
        n.clear()
        print("scored",mode,stage,sid,flush=True)
    receipt(out/"evaluation"/mode/f"{stage}.json",rows)


def development(out):
    settings = sealed(out/"protocol.json")
    paths = [out/"evaluation"/"ideal"/f"fold-{i}.json" for i in range(4)]
    rows = {s:r for p in paths for s,r in sealed(p).items()}
    qualified = sum(r["qualified"] for r in rows.values())
    numbers = {}
    for method in ("G1","G2"):
        paired = {s:r["arms"]["ideal/"+method]["completed"]-r["arms"]["ideal/"+method+"-control"]["completed"]
                  for s,r in rows.items()}
        difference = sum(paired.values())
        numbers[method] = {"gain":difference,"improved":sum(i>0 for i in paired.values()),
                           "passed":difference>=settings["minimum_development_ceiling_gain_fraction"]*qualified and
                                    sum(i>0 for i in paired.values())>=settings["minimum_improved_development_anatomies"]}
    eligible = [m for m,v in numbers.items() if v["passed"]]
    sensitivity_arms = [m for m,v in numbers.items() if v["gain"]>0]
    receipt(out/"development.json",{"qualified":qualified,"thresholds":settings,"sensitivity_arms":sensitivity_arms,
        "tables":{p.name:file_sha256(p) for p in paths},"eligible":eligible,"comparisons":numbers})


def sensitivity_actor(root,out,stage):
    gate = sealed(out/"development.json")
    state = load_stage(root,stage)
    _,_,_,_,setup,ctx,_,_ = state
    spec = sealed(out/"protocol.json")
    shifts = [(f"cranial {x:+} mm",[x,0,0],spec["longitudinal_radius_mm"])
              for x in spec["sensitivity_cranial_mm"]]
    shifts.extend((("lateral -22 mm",[0,spec["sensitivity_lateral_mm"],0],spec["longitudinal_radius_mm"]),
                   ("nominal ±5 mm",[0,0,0],5)))
    dst = out/"actors"/"sensitivity"/stage
    hashes = {}
    for sid in ctx["validation"]:
        region = ideal_region(root,sid)
        if region is None:
            continue
        n,pool,baseline,anchors,_ = inputs(root,sid,state)
        relative = relative_alignments(n)
        generated = {}
        for method in gate["sensitivity_arms"]:
            generated[method] = {label:generate_arm(n,pool,baseline,anchors,setup,
                {**spec,"longitudinal_radius_mm":radius},ctx["offsets"],method,(region[0]+delta,region[1]),relative)
                for label,delta,radius in shifts}
        path = dst/f"{sid}.json"
        receipt(path,generated)
        hashes[sid] = file_sha256(path)
        n.clear()
    receipt(dst/"seal.json",hashes)


def sensitivity_evaluate(root,out,stage):
    state = load_stage(root,stage)
    role,_,_,_,_,ctx,_,_ = state
    archive,_,_ = cohorts(root)
    dst = out/"actors"/"sensitivity"/stage
    hashes = sealed(dst/"seal.json")
    rows = {}
    for sid,_,_,_,args in items(root,archive,role,ctx["validation"]):
        if sid not in hashes:
            continue
        path = dst/f"{sid}.json"
        check(path,hashes[sid])
        loaded = load_actor(root,sid,state)
        n,pool,*_ = loaded
        actor,ref,oracle,_ = score_case(root,sid,state,loaded,args)
        hist = point_counts(actor,ref,oracle)
        rows[sid] = {m:{label:best([h["completed"] for h in pool+case["additions"]],hist)
                        for label,case in results.items()} for m,results in sealed(path).items()}
        n.clear()
    receipt(out/"evaluation"/"sensitivity"/f"{stage}.json",rows)


if __name__=="__main__":
    from .stage1_landmark_v153 import actor_study
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("freeze","diagnose","actor","evaluate","development","detector-replay","sensitivity-actor","sensitivity-evaluate"))
    p.add_argument("--stage",choices=STAGES)
    p.add_argument("--mode",choices=("ideal","detector"),default="ideal")
    args = p.parse_args()
    if args.action=="freeze":
        receipt(args.out/"protocol.json",read_json(SPEC))
    elif args.action=="diagnose":
        diagnose(args.root,args.out,args.stage)
    elif args.action=="actor":
        actor_study(args.root,args.out,args.stage,args.mode)
    elif args.action=="evaluate":
        evaluate(args.root,args.out,args.stage,args.mode)
    elif args.action=="development":
        development(args.out)
    elif args.action=="sensitivity-actor":
        sensitivity_actor(args.root,args.out,args.stage)
    elif args.action=="sensitivity-evaluate":
        sensitivity_evaluate(args.root,args.out,args.stage)
    else:
        replay_detector(args.root,args.out)
