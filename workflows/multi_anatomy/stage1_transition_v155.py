"""Seal and evaluate fragmentation ablations on previously generated numbering maps."""

import argparse
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v131_run import cluster_score
from .stage1_landmark_v134a_evaluate import score
from .stage1_landmark_v134a_rules import key_of, label_groups
from .stage1_landmark_v134b_rules import pool_features
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v138_graph import cohorts, items
from .stage1_landmark_v142 import labels_of
from .stage1_landmark_v151 import STAGES, load_actor, load_stage, score_case
from .stage1_landmark_v153 import inputs, V152
from .stage1_landmark_v153_evaluate import count, point_counts, replay_detector
from .stage1_transition_v154_evaluate import check_reference, points
from .stage1_transition_v154_oracle import (
    AXIS, GAPS, SCENARIOS, V153, annotations, anonymize, associate, match_ordered, scorer,
)
from .stage1_transition_v155_association import bundle, merge_touching, prepared_score, stress

SPEC = Path("experiments/multi_anatomy/stage1_model_b_v15_5/protocol.json")
V154 = "stage1-model-b-v15-4-20261210"
METHODS = ("S2", "T0", "T1", "T2", "T3")
OLD_COUNTS = {"B1/M0": 32315, "B1/M1": 32434, "B1/M2": 32341, "B2/M2": 32438}


def hypotheses(rows):
    return [{**h, **{k: {int(i): v for i,v in h[k].items()} for k in ("labels","completed")}}
            for h in rows]


def union(pool, earlier, latest, selected, setup):
    entries = {}
    source_indices = {}
    sources = {"A1": pool}
    sources.update({f"V15.3/{name}": hypotheses(data["additions"])
                    for name,data in earlier.items() if name.startswith("ideal/G2")})
    sources.update({f"V15.4/{name}": hypotheses(data["additions"]) for name,data in latest.items()})
    for source, rows in sources.items():
        source_indices[source] = []
        offset = 0 if source == "A1" else len(pool)
        for i,h in enumerate(rows,offset):
            key = (key_of(h), key_of({"labels": h["completed"]}))
            if key not in entries:
                entries[key] = {**h,"id":len(entries),"archives":[]}
            entry = entries[key]
            entry["archives"].append({"source":source,"index":i,"anchor_index":h["anchor_index"],
                                      "generator":h.get("provenance", h.get("source"))})
            source_indices[source].append(entry["id"])
    rows = list(entries.values())
    ranked = raw_order(pool_features(rows),setup["head"]) if rows else []
    logits = {h["id"]:h for h in ranked}
    for row in rows:
        row["union_s2"] = logits[row["id"]]["score"]
        row["union_alternative_starts"] = logits[row["id"]]["features"][-1]
    base = None if selected is None else source_indices["A1"][selected]
    return rows, source_indices, base


def identity_bundles(data, scenario):
    rows = []
    for j,(code,_) in enumerate(GAPS[1:],1):
        at = data["status"][:,j] == 6
        pairs = data[f"geometry_{code}"] if scenario == "B1" else data["xyz"][at,j]
        provenance = [] if scenario == "B1" else list(zip(*(data[k][at] for k in ("frame","lane","station"))))
        if len(pairs):
            rows.append((code,bundle(np.unique(pairs*AXIS,axis=0),provenance)))
    return rows


def geometry_keys(groups):
    return {tuple(p.ravel()) for g in groups for p in g["pairs"]}


def source_case(folder, sid, seal):
    path = folder/f"{sid}.json"
    check(path,seal["anatomies"][sid])
    return sealed(path)


def slots(labels):
    return tuple((5-level, ids) for level,ids in label_groups(labels) if level)


def stage_scores(root,out,stage):
    start = perf_counter()
    if sealed(out/"protocol.json") != read_json(SPEC):
        raise ValueError("Protocol changed after sealing")
    plan = sealed(out/"protocol.json")
    release = root/V154
    old_plan = sealed(release/"protocol.json")
    scale = np.asarray(old_plan["association_scale_mm"])
    if plan["radius_mm"] != old_plan["generation_radius_mm"]:
        raise ValueError("Inherited scorer radius changed")
    fit_path = release/"fit"/f"{stage}.json"
    fit = sealed(fit_path)
    check(release/"protocol.json",fit["protocol_sha256"])
    state = load_stage(root,stage)
    setup = state[4]
    old = root/V153/"actors"/"ideal"/stage
    current = release/"actors"/"study"/stage
    old_seal,current_seal = (sealed(p/"seal.json") for p in (old,current))
    check(root/V153/"protocol.json",old_seal["protocol_sha256"])
    check(release/"protocol.json",current_seal["protocol_sha256"])
    freeze = sealed(release/"observation_freeze.json")
    check(release/"protocol.json",freeze["protocol_sha256"])
    folders = {k:out/k/stage for k in ("anonymous", "identity_evaluator")}
    hashes = {k:{} for k in folders}
    for sid in setup["validation"]:
        n,pool,b0,_,_ = inputs(root,sid,state)
        a,b = source_case(old,sid,old_seal),source_case(current,sid,current_seal)
        if a["source_sha256"] != b["source_sha256"] or b["source_sha256"] != state[-1]["actors"][sid]:
            raise ValueError(f"{sid}: archive baseline lineage differs")
        rows, origins, base = union(pool,a["results"],b["results"],b0["selected"],setup)
        evidence = {"candidates":rows,"source_indices":origins,"baseline":base,
                    "sources":{"V15.3":old_seal["anatomies"][sid],"V15.4":current_seal["anatomies"][sid],
                               "A1_pool":b["source_sha256"],"fit":file_sha256(fit_path)},"scenarios":{}}
        reference = {}
        all_slots = [slots(h["labels"]) for h in rows]
        for scenario in SCENARIOS:
            path = release/"observations"/scenario/f"{sid}.json"
            check(path,freeze["files"][f"{scenario}/{sid}"])
            observed = sealed(path)
            groups = associate(observed,"lumbar",scale)
            if json_value(groups) != b["observations"][scenario]["ordinary_bundles"]:
                raise ValueError(f"{sid}/{scenario}: anonymous bundles differ from V15.4")
            old_score = scorer(n,groups,fit["ordinary"],1.,plan["radius_mm"])
            matrix = scorer(n,groups,fit["ordinary"],1.,plan["radius_mm"],matrix_only=True)
            t0 = [old_score(s) for s in all_slots]
            if t0 != [match_ordered(matrix(s))/len(groups) if groups else 0. for s in all_slots]:
                raise ValueError("T0 differs from the V15.4 scoring recurrence")
            t2,t3 = (prepared_score(n,groups,fit["ordinary"],scale,plan,bounded) for bounded in (False,True))
            case = {"observations":file_sha256(path),"groups":groups,
                    "observed_pairs":sum(r["type"] == "lumbar" for r in observed),
                    "unique_pairs":len(geometry_keys(groups)), "scores":{"T0":t0,
                    "T2":[t2(s) for s in all_slots],"T3":[t3(s) for s in all_slots]},"stress":{}}
            for name,changed in stress(groups,scale,plan).items():
                controls = (scorer(n,changed,fit["ordinary"],1.,plan["radius_mm"]),
                            prepared_score(n,changed,fit["ordinary"],scale,plan),
                            prepared_score(n,changed,fit["ordinary"],scale,plan,True))
                case["stress"][name] = {"groups":len(changed),
                    "unique_pairs":len(geometry_keys(changed)),
                    "scores":{k:[f(s) for s in all_slots] for k,f in zip(("T0","T2","T3"),controls,strict=True)}}
            if sid in plan["cases"]:
                case["details"] = [{"T0":matrix(s), "T2":t2(s,True), "T3":t3(s,True)} for s in all_slots]
            evidence["scenarios"][scenario] = case

        # Seal the anonymous experiment before unsealing the reference identities.
        path = folders["anonymous"]/f"{sid}.json"
        receipt(path,evidence)
        hashes["anonymous"][sid] = file_sha256(path)
        check(release/"annotations"/f"{sid}.json",freeze["source_annotations"][sid])
        _,data = annotations(release,sid)
        for scenario in SCENARIOS:
            case = evidence["scenarios"][scenario]
            path = release/"observations"/scenario/f"{sid}.json"
            if json_value(anonymize(data,scenario)) != sealed(path):
                raise ValueError(f"{sid}/{scenario}: raw observations differ from the sealed inventory")
            identified = identity_bundles(data,scenario)
            identity = {key:geometry_keys([g]) for key,g in identified}
            blinded = sorted((g for _,g in identified),key=lambda g:tuple(g["center"]))
            if geometry_keys(blinded) != geometry_keys(case["groups"]):
                raise ValueError("Grouping changed the unique physical observations")
            membership = [[key for key,coords in identity.items() if geometry_keys([g]) & coords]
                          for g in case["groups"]]
            oracle = scorer(n,blinded,fit["ordinary"],1.,plan["radius_mm"])
            reference[scenario] = {"T1":[oracle(s) for s in all_slots],"reference_groups":identified,
                "fragmented_identities":sum(sum(key in m for m in membership)>1 for key in identity),
                "mixed_groups":sum(len(m)>1 for m in membership),"group_reference_ids":membership}
        path = folders["identity_evaluator"]/f"{sid}.json"
        receipt(path,reference)
        hashes["identity_evaluator"][sid] = file_sha256(path)
        n.clear()
        print(stage,sid,len(rows),"candidates sealed",flush=True)
    for key,folder in folders.items():
        receipt(folder/"seal.json",{"anatomies":hashes[key],"protocol_sha256":file_sha256(out/"protocol.json")})
    receipt(out/"timing"/f"{stage}.json",{"seconds":perf_counter()-start,
                                           "peak_rss_kib":getrusage(RUSAGE_SELF).ru_maxrss})


def ordered(scores, s2, eps):
    quantized = np.round(np.asarray(scores)/eps)
    return sorted(range(len(scores)),key=lambda i:(-quantized[i],-s2[i],i))


def measures(values,s2,utility,qualified,supports,plan):
    eps = plan["comparison_epsilon"]
    order = ordered(values,s2,eps)
    if not order:
        return {"top":None,"rank":None,"correct":0,"regret":0,"pairwise":{},"agreement":None,"top5":[]}
    i,j = np.triu_indices(len(values),1)
    delta = np.asarray(utility)[i]-np.asarray(utility)[j]
    evidence = np.asarray(values)[i]-np.asarray(values)[j]
    meaningful = np.abs(delta) >= qualified*plan["minimum_utility_difference"]
    agreement = np.where(np.abs(evidence)<=eps,.5, (evidence*delta>0).astype(float))
    same = np.asarray([supports[a]==supports[b] for a,b in zip(i,j,strict=True)],bool)
    result = {}
    for name,mask in (("all",meaningful),("same_support",meaningful&same),("changed_support",meaningful&~same)):
        result[name] = {"pairs":int(mask.sum()),"accuracy":float(agreement[mask].mean()) if mask.any() else None,
                        "mean_oriented_score":float((np.sign(delta[mask])*evidence[mask]).mean()) if mask.any() else None}
    informative = delta!=0
    best = max(utility)
    rank = next(r for r,k in enumerate(order,1) if utility[k]==best)
    return {"top":order[0],"rank":rank,"correct":utility[order[0]],"regret":best-utility[order[0]],
            "pairwise":result,"agreement":float(agreement[informative].mean()) if informative.any() else None,
            "top5":[utility[k] for k in order[:5]]}


def stress_change(original,changed,s2,utility,qualified,supports,plan):
    eps = plan["comparison_epsilon"]
    before,after = np.asarray(original),np.asarray(changed)
    d1 = before[:,None]-before
    d2 = after[:,None]-after
    sign = lambda a: np.where(np.abs(a)<=eps,0,np.sign(a))
    order1,order2 = ordered(before,s2,eps),ordered(after,s2,eps)
    a,b = sign(d1),sign(d2)
    p,q = np.triu_indices(len(before),1)
    return {"max_score_change":float(np.abs(before-after).max(initial=0.)),
            "changed_score_order":int((a[p,q]!=b[p,q]).sum()),
            "reversed":int((a[p,q]*b[p,q]<0).sum()),
            "candidate_pairs":len(p),"top_changed":order1[:1]!=order2[:1],
            **measures(changed,s2,utility,qualified,supports,plan)}


def evaluate_stage(root,out,stage):
    plan = sealed(out/"protocol.json")
    state = load_stage(root,stage)
    role,base,folder,_,setup,ctx,_,_ = state
    archive,_,_ = cohorts(root)
    comparison,_ = check_reference(root,root/V154,stage)
    prior = sealed(root/V153/"evaluation"/"ideal"/f"{stage}.json")
    folders = {k:out/k/stage for k in ("anonymous","identity_evaluator")}
    seals = {k:sealed(p/"seal.json") for k,p in folders.items()}
    for seal in seals.values():
        check(out/"protocol.json",seal["protocol_sha256"])
    cases = {}
    for sid,_,_,_,args in items(root,archive,role,ctx["validation"]):
        case,truth = (source_case(p,sid,seals[k]) for k,p in folders.items())
        rows = hypotheses(case["candidates"])
        loaded = load_actor(root,sid,state)
        n,pool,_,_,_,_ = loaded
        actor,ref,oracle,record = score_case(root,sid,state,loaded,args)
        original,old_labels = record(None)
        old = comparison[sid]
        qualified = int(oracle.target.sum())
        hist = point_counts(actor,ref,oracle)
        raw = [count(h["labels"],hist) for h in rows]
        utility = [count(h["completed"],hist) for h in rows]
        support = [frozenset(h["labels"]) for h in rows]
        s2 = [h["union_s2"] for h in rows]
        origins = case["source_indices"]
        a1 = origins["A1"]
        peak = lambda values,indices: max((values[i] for i in indices),default=0)
        original_ceiling = {k:peak(v,a1) for k,v in (("raw",raw),("completed",utility))}
        perfect = int(oracle.mask.sum())
        if (json_value(original)!=old["original"] or qualified!=old["qualified"] or perfect!=old["perfect"]
                or {**original_ceiling,"candidates":len(pool)}!=old["G0"]):
            raise ValueError(f"{sid}: A1 or exact evaluation domain changed")
        for source, indices in origins.items():
            if source == "A1":
                continue
            release,arm = source.split("/",1)
            check_against = (old if release=="V15.4" else prior[sid])["arms"][arm]
            if (peak(raw,a1+indices),peak(utility,a1+indices)) != (check_against["raw"],check_against["completed"]):
                raise ValueError(f"{sid}/{arm}: archived candidate result changed")

        fy = npz(folder/"S2/evaluator"/f"{sid}.npz")
        r2 = fy["R2"]
        original_good = {k:oracle.target&(ref["owner"]==v) for k,v in (("A1",old_labels),("R2",r2))}
        structure = cluster_score(actor,ref)
        edge = sealed(base/"graph"/sid/"evaluation.json")["fitting"]["reference_edge"]
        _,_,_,anchors,_ = inputs(root,sid,state)
        actual_cache = {}
        view = {"A1":old_labels,"R2":r2}
        evaluator_view = {}

        def candidate(index):
            if index not in actual_cache:
                h = rows[index]
                outmap = n.apply([h],[],0.,setup["policy"][1],anchor=anchors[h["anchor_index"]],
                                 anchors=[*n.anchors,*anchors[1:]])
                if labels_of(outmap)!=h["completed"]:
                    raise ValueError(f"{sid}: sealed completed assignment changed")
                level = np.zeros_like(old_labels)
                for cid,assigned in h["completed"].items():
                    level[actor["membership"]==cid] = assigned
                positive = oracle.target&(level==ref["owner"])
                if int(positive.sum())!=utility[index]:
                    raise ValueError("Exact measured points differ from candidate utility")
                actual_cache[index] = ({"score":score(actor,outmap,ref,structure,edge,oracle),
                    "transitions":{k:{"preserved":int((v&positive).sum()),"damaged":int((v&~positive).sum()),
                                     "gained":int((~v&positive).sum())} for k,v in original_good.items()}},level)
            return actual_cache[index]

        scenarios = {}
        for scenario in SCENARIOS:
            observed,ref_group = case["scenarios"][scenario],truth[scenario]
            scores = {"S2":s2,**observed["scores"],"T1":ref_group["T1"]}
            summary = {k:measures(scores[k],s2,utility,qualified,support,plan) for k in METHODS}
            for arm,m in summary.items():
                if m["top"] is None:
                    m["point_evaluation"] = original
                    continue
                m["point_evaluation"], level = candidate(m["top"])
                layers = evaluator_view if arm == "T1" else view
                layers[f"{scenario}_{arm}_diagnostic_top"] = level
            robustness = {condition:{arm:stress_change(scores[arm],vals,s2,utility,qualified,support,plan)
                          for arm,vals in changed["scores"].items()}
                          for condition,changed in observed["stress"].items()}
            scenarios[scenario] = {"arms":summary,"stress":robustness,"groups":len(observed["groups"]),
                "observed_pairs":observed["observed_pairs"],"unique_pairs":observed["unique_pairs"],
                "lanes":len({p[1] for g in observed["groups"] for p in g["provenance"]}),
                "frames":len({p[0] for g in observed["groups"] for p in g["provenance"]}),
                "physical":len(ref_group["reference_groups"]),"fragmented":ref_group["fragmented_identities"],
                "mixed":ref_group["mixed_groups"]}
        archive_arm = old["arms"]["B1/M0"]["choices"]["S2"]
        latest_s2 = points(archive_arm)["correct"]
        if sid in plan["cases"] or latest_s2 != points(original)["correct"]:
            if rows:
                index = max(range(len(rows)),key=utility.__getitem__)
                evaluator_view["diagnostic_union_ceiling"] = candidate(index)[1]
            folder_out = out/"maps"/stage
            emit(folder_out/f"{sid}.npz",vertex_index=actor["vertex_index"], xyz_mm=actor["xyz_mm"],
                 membership=actor["membership"],**view)
            emit(folder_out/f"{sid}_evaluator.npz",vertex_index=actor["vertex_index"],
                 qualified=oracle.target,reference_level=np.where(oracle.target,ref["owner"],0),
                 **evaluator_view)
        cases[sid] = {"cohort":role,"qualified":qualified,"original":original,"perfect":perfect,
            "archive_s2_correct":latest_s2,"A1_ceiling":original_ceiling,"num_candidates":len(rows),
            "archive_counts":{k:len(v) for k,v in origins.items()},
            "archived_ceiling":{k:old["arms"][k]["completed"] for k in old["arms"]},
            "best_union":max(utility,default=0),"raw_union":max(raw,default=0),
            "candidate_utility":utility,"raw_utility":raw,"baseline_index":case["baseline"],
            "scenarios":scenarios}
        n.clear()
        print(stage,sid,"evaluated",flush=True)
    receipt(out/"evaluation"/f"{stage}.json",cases)


def decision(out):
    plan = sealed(out/"protocol.json")
    cases = {sid:row for stage in STAGES[:4] for sid,row in sealed(out/"evaluation"/f"{stage}.json").items()}
    if len(cases)!=28 or sum(r["qualified"] for r in cases.values())!=34023:
        raise ValueError("Frozen D28 domain changed")
    observed = {arm:sum(r["archived_ceiling"][arm] for r in cases.values()) for arm in OLD_COUNTS}
    if observed != OLD_COUNTS:
        raise ValueError(f"V15.4 reproduction discrepancy: {observed}")
    result = {}
    for scenario in SCENARIOS:
        result[scenario] = {}
        for arm in ("T1","T2","T3"):
            changes = []
            top_changes = []
            invariance = True
            for case in cases.values():
                item = case["scenarios"][scenario]
                rows = item["arms"]
                a,b = (rows[k]["pairwise"].get("all",{}).get("accuracy") for k in ("T0",arm))
                if a is not None and b is not None:
                    changes.append(b-a)
                top_changes.append(rows[arm]["correct"]-rows["T0"]["correct"])
                if arm!="T1":
                    invariance &= all(item["stress"][k][arm]["changed_score_order"]==0 and
                                      item["stress"][k][arm]["max_score_change"]<=plan["comparison_epsilon"]
                                      for k in ("duplicate","split","merge"))
            gain = float(np.mean(changes)) if changes else 0.
            improved = sum(x>plan["comparison_epsilon"] for x in changes)
            result[scenario][arm] = {"preference_gain":gain,"comparable_anatomies":len(changes),
                "improved_anatomies":improved,"top_point_gain":sum(top_changes),"representation_invariant":invariance,
                "material":gain>=plan["material_preference_gain"] and sum(top_changes)>=0
                           and improved>=plan["minimum_improved_anatomies"]}
    mechanism = any(result[s]["T1"]["material"] for s in SCENARIOS)
    eligible = [arm for arm in ("T2","T3") if result["B2"][arm]["material"] and
                all(result[s][arm]["representation_invariant"] for s in SCENARIOS)]
    receipt(out/"development.json",{"results":result,"reproduced_D28":observed,
        "identity_grouping_improved":mechanism,"eligible_anonymous_associations":eligible,
        "generation_authorized":bool(mechanism and eligible),"protocol_sha256":file_sha256(out/"protocol.json")})



def merge_audit(root,out,stage):
    """Supplement the no-op whole-extent merger using the inherited local distance."""
    plan = sealed(out/"protocol.json")
    state = load_stage(root,stage)
    src = root/V154
    scale = np.asarray(sealed(src/"protocol.json")["association_scale_mm"])
    profiles = sealed(src/"fit"/f"{stage}.json")["ordinary"]
    folder = out/"anonymous"/stage
    freeze = sealed(folder/"seal.json")
    before_evaluation = {}
    for sid in state[4]["validation"]:
        card = source_case(folder,sid,freeze)
        all_slots = [slots(h["labels"]) for h in hypotheses(card["candidates"])]
        n,_,_,_,_ = inputs(root,sid,state)
        before_evaluation[sid] = {}
        for scenario,case in card["scenarios"].items():
            groups = [{**g,"pairs":np.asarray(g["pairs"])} for g in case["groups"]]
            merged = merge_touching(groups,scale)
            if geometry_keys(groups)!=geometry_keys(merged):
                raise ValueError("Merge changed the underlying observations")
            arms = {}
            if len(groups)!=len(merged):
                models = (scorer(n,merged,profiles,1.,plan["radius_mm"]),
                          prepared_score(n,merged,profiles,scale,plan),
                          prepared_score(n,merged,profiles,scale,plan,True))
                arms = {k:[f(s) for s in all_slots] for k,f in zip(("T0","T2","T3"),models,strict=True)}
            before_evaluation[sid][scenario] = {"merged":bool(arms),"scores":arms,
                                                "candidate_scores_sha256":freeze["anatomies"][sid]}
        n.clear()
    receipt(out/"merge_audit"/"anonymous"/f"{stage}.json",before_evaluation)
    evaluated = sealed(out/"evaluation"/f"{stage}.json")
    results = []
    for sid,scenarios in before_evaluation.items():
        card = source_case(folder,sid,freeze)
        for scenario,case in scenarios.items():
            scores = card["scenarios"][scenario]["scores"]
            rows = card["candidates"]
            s2 = [h["union_s2"] for h in rows]
            types = [frozenset(h["labels"]) for h in rows]
            entry = evaluated[sid]
            for arm in ("T0","T2","T3"):
                change = stress_change(scores[arm],case["scores"].get(arm,scores[arm]),s2,
                                       entry["candidate_utility"],entry["qualified"],types,plan)
                results.append({"anatomy":sid,"scenario":scenario,"arm":arm,"merged":case["merged"],**change})
    receipt(out/"merge_audit"/"evaluator"/f"{stage}.json",results)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("protocol","scores","evaluate","decision","replay","merge"))
    parser.add_argument("--stage",choices=STAGES)
    args = parser.parse_args()
    if args.action == "protocol":
        receipt(args.out/"protocol.json",read_json(SPEC))
    elif args.action == "scores":
        stage_scores(args.root,args.out,args.stage)
    elif args.action == "evaluate":
        evaluate_stage(args.root,args.out,args.stage)
    elif args.action == "decision":
        decision(args.out)
    elif args.action == "merge":
        merge_audit(args.root,args.out,args.stage)
    elif args.action == "replay":
        replay_detector(args.root,args.out)


if __name__ == "__main__":
    main()
