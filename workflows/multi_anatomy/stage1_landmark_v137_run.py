"""Seal, evaluate and compare local repairs on the frozen numbering cohorts."""

import argparse
from collections import Counter
from math import ceil, floor
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_data import reference_data
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v131_run import case_context, cluster_score, qualified_anchor
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v134a_evaluate import paired_targets, perfect_mask, preservation, score, summary
from .stage1_landmark_v134b_data import development, historical
from .stage1_landmark_v134b_priors import geometry, level_counts, read_cache
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v134b_run import config, eligible, label_map, selection_score
from .stage1_landmark_v136_run import archive_actor, choice, parameters
from .stage1_landmark_v136_solver import evidence
from .stage1_landmark_v137_repair import changed, deterministic, labels_of, proposals, signature

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v13_7/protocol.json")
ARMS = ("R2", "JH")
CASES = ("s0344","s0912","s0963","s0965","s1233","s1287","s1372","s1383","s1387","s1404",
         "s1029","s1391","s1123","s1373")
FOLD_FILES = ("evaluation.json", "actor_freeze.json", "configuration.json")


def settings():
    return {**read_json(PROTOCOL), "anchor_limit":parameters()["anchor_residual_limit"]}


def releases(root):
    return tuple(root/f"stage1-model-b-v13-{version}-20261208" for version in ("4b","5a","6","6b"))


def apply_labels(n, baseline, repair):
    if repair is None:
        return baseline
    labels = labels_of(repair["labels"])
    proposal = n.apply([{"source":repair["source"],"sources":[repair["source"]],"labels":labels,"score":1.,
                         "id":0,"evidence":repair["proof"]}],[],0.,None)
    before = {r["id"]:r for r in baseline["clusters"]}
    edited = {int(i) for i in repair["changed"]}
    proposal["clusters"] = [r if r["id"] in edited else {
        **before[r["id"]],"relative":r["relative"]} for r in proposal["clusters"]]
    if labels_of(label_map(proposal)) != labels:
        raise ValueError("Repair materialization changed a frozen assignment")
    return proposal


def best_local(pool, threshold=0.0, boundary=.4):
    return max((r for r in pool if r["boundary"]>=boundary and deterministic(r)>threshold),
               key=lambda r:(deterministic(r),signature(r["labels"])),default=None)


def actor_case(raw, stats, upstream, cfg, allow_two):
    n = Numbering(raw, stats, *config())
    problem = evidence(n, parameters())
    baseline = upstream["rules"]["E0"]
    emitted = labels_of(label_map(baseline))
    archived = upstream["rankings"]["E0"]
    raw_labels = labels_of(archived[0]["labels"]) if archived else {}
    pool = upstream["pool"]["expanded"]
    post = [{"labels":labels,"source":h["source"]} for h,labels in zip(
            pool,upstream["propagated_candidates"]["expanded"],strict=True)]
    stages = {}
    for name, base, donors in (("raw",raw_labels,pool),("emitted",emitted,post)):
        stages[name] = {"base":base,"whole":[h["labels"] for h in donors],
                        **proposals(n,problem,base,donors,cfg,allow_two=allow_two)}
    group = stages["emitted"]
    chosen = {"L1":group["restricted_selected"],"L2":best_local(group["single"])}
    rules = {"L0":baseline,**{key:apply_labels(n,baseline,p) for key,p in chosen.items()}}
    n.clear()
    return {"stages":stages,"rules":rules,"selected":chosen,
            "anchor_admissions":upstream["anchor_admissions"],
            "historical_comparator":upstream["historical_reference_assembly"]}


def same_maps(a,b):
    return [signature(labels_of(h)) for h in a] == [signature(labels_of(h)) for h in b]


def prepare_cases(root, folder, cohort, index=None, allow_two=False, lock=None):
    v134,v135,v136,v136b = releases(root)
    cfg = settings()
    inv = sealed(v134/"inventory.json")
    if cohort == "development":
        fold = inv["folds"][index]
        upstream = v136b/f"fold-{index}"
        v136_exact = v136/"frozen"/f"fold-{index}"
        ids = fold["validation"]
        scene_gen = read_cache(v134,ids).items()
        stats = {a:choice(v135/f"fold-{index}",a)[0] for a in ARMS}
        comparator = {a:a for a in ARMS}
    else:
        config_lock = sealed(v136b/"locked/configuration.json")
        ids = inv["groups"][cohort]
        upstream = v136b/"locked"/cohort
        v136_exact = v136/"locked"/cohort
        scene_gen = ((item[0],geometry(item,config()[1])[1]) for item in historical(root,v134,cohort))
        stats = config_lock["priors"]
        comparator = {"R2":"R2", "JH":None}
    old_receipt = sealed(upstream/"evaluation.json")
    check(upstream/"actor_freeze.json",old_receipt["actor_freeze_sha256"])
    if set(old_receipt["cases"]) != set(ids):
        raise ValueError("Changed authorized cohort")
    setup = {"cohort":cohort,"anatomies":ids,"protocol_sha256":file_sha256(PROTOCOL),
             "repair_code_sha256":file_sha256(Path(__file__).with_name("stage1_landmark_v137_repair.py")),
             "upstream_freeze":file_sha256(upstream/"actor_freeze.json"),
             "source_evaluation":file_sha256(upstream/"evaluation.json"),
             "inventory":file_sha256(v134/"inventory.json"),"double":allow_two,"development_lock":lock}
    receipt(folder/"configuration.json",setup)
    signatures = {}
    for sid,raw in scene_gen:
        if sid not in ids:
            raise ValueError("Unexpected anatomy")
        archived = archive_actor(upstream,sid)
        old = archive_actor(v136_exact,sid)
        items = {}
        for arm in ARMS:
            src = archived[arm]
            if comparator[arm]:
                prev = old[arm]
                if (src["rules"]["E0"] != prev["rules"]["G0"] or
                    not same_maps((h["labels"] for h in src["pool"]["expanded"]),
                                  (h["labels"] for h in prev["pools"]["expanded"])) or
                    not same_maps(src["propagated_candidates"]["expanded"],prev["propagated_candidates"]["expanded"])):
                    raise ValueError(f"Archive lineage mismatch {sid}/{arm}")
            items[arm] = actor_case(raw[arm],stats[arm],src,cfg,allow_two)
        path = folder/"actor"/f"{sid}.json"
        receipt(path,items)
        signatures[sid] = file_sha256(path)
        print("Sealed repairs",cohort,sid,flush=True)
    receipt(folder/"actor_freeze.json",{"actors":signatures,
                                       "configuration_sha256":file_sha256(folder/"configuration.json")})
    return upstream


def counts_for(base, candidate, counts):
    edits = changed(base,candidate)
    gain = damage = new_wrong = recovered = 0
    assigned = correct = 0
    for i,l in candidate.items():
        c = counts.get(i,(0,)*6)
        assigned += sum(c)
        correct += c[l]
    for i,(old,new) in edits.items():
        c = counts.get(i,(0,)*6)
        gain += c[new] if new else 0
        damage += c[old] if old else 0
        new_wrong += sum(c)-c[new] if new else 0
        recovered += c[new] if not old and new else 0
    return {"correct":correct,"assigned":assigned,"gain":gain,"damage":damage,"new_wrong":new_wrong,
            "correctly_recovered_unassigned":recovered,"net":gain-damage,"changed_clusters":len(edits)}


def options(stage, counts, which):
    base = labels_of(stage["base"])
    choices = [{"id":"no-op",**counts_for(base,base,counts)}]
    candidates = stage[which]
    for idx, item in enumerate(candidates):
        labels = labels_of(item if which=="whole" else item["labels"])
        choices.append({"id":idx,**counts_for(base,labels,counts)})
    return choices


def exact_mask(cloud, ref, before):
    mask = perfect_mask(cloud,ref)
    archive = before["oracle"]
    p = Path(archive["path"])
    check(p,archive["sha256"])
    with np.load(p,allow_pickle=False) as m:
        for k,a in (("vertex_index",mask.indices),("target_qualified",mask.target),
                    ("oracle_level",mask.levels),("oracle_correct_mask",mask.mask)):
            if not np.array_equal(m[k],a):
                raise ValueError("Original Oracle indices or target qualification changed")
    return mask


def transitions(path, cloud, ref, target, baseline, alternatives):
    path.parent.mkdir(exist_ok=True,parents=True)
    base = maps(cloud,baseline)[0]
    data = {"vertex_index":cloud["vertex_index"], "membership":cloud["membership"],
            "xyz":cloud["xyz_mm"],"L0":base,"qualified_target":target,
            "owner":np.where(target,ref["owner"],0)}
    stats = {}
    for name,result in alternatives.items():
        pred = maps(cloud,result)[0]
        change = pred!=base
        c0 = target & (base==ref["owner"])
        c1 = target & (pred==ref["owner"])
        data[name] = pred
        data[f"{name}_changed_vertex_index"] = data["vertex_index"][change]
        stats[name] = [int(np.sum(c1 & ~c0)),int(np.sum(c0 & ~c1))]
    np.savez_compressed(path,**data)
    return stats


def score_cases(root, folder, cohort, index, upstream):
    v134,_,_,_ = releases(root)
    freeze = sealed(folder/"actor_freeze.json")
    check(folder/"configuration.json",freeze["configuration_sha256"])
    config_seal = sealed(folder/"configuration.json")
    archived = sealed(upstream/"evaluation.json")["cases"]
    ids = config_seal["anatomies"]
    items = ((item for item,_ in development(root,v134,ids)) if cohort=="development"
             else historical(root,v134,cohort))
    cases = {}
    for item in items:
        sid = item[0]
        row = archive_actor(folder,sid)
        ref = reference_data(item[-1])
        xyz,_ = case_context(item,config()[1])
        edge = qualified_anchor(xyz,ref,config()[1])
        cases[sid] = {}
        for arm in ARMS:
            data = row[arm]
            src = archived[sid][arm]
            cloud = item[3][arm]
            truth = exact_mask(cloud, ref, src)
            counts = level_counts(cloud,ref)
            clustering = cluster_score(cloud,ref)
            baseline = data["rules"]["L0"]
            b = labels_of(label_map(baseline))
            records = {x:score(cloud,p,ref,clustering,edge,truth) for x,p in data["rules"].items()}
            if json_value(records["L0"]["domains"]) != src["scores"]["E0"]["domains"]:
                raise ValueError(f"Baseline point domains changed for {sid}/{arm}")
            evaluations = {}
            for stage,proposals_at_stage in data["stages"].items():
                choices = {name:options(proposals_at_stage,counts,name)
                           for name in ("whole","restricted","single","width_three","double")}
                expected = src["pools"]["expanded"]["raw_best" if stage=="raw" else "propagated_best"]
                if max((m["correct"] for m in choices["whole"][1:]),default=0) != expected:
                    raise ValueError(f"Whole-map matched pool failed replay on {sid}/{arm}/{stage}")
                evaluations[stage] = {"options":choices,"rejected":proposals_at_stage["rejected"],
                                      "unique_donors":proposals_at_stage["unique_donors"]}
            changes = {m:preservation(cloud,baseline,p,ref,clustering,before_score=records["L0"],
                                      after_score=records[m]) for m,p in data["rules"].items() if m!="L0"}
            path = folder/"evaluator"/sid/f"{arm}_transitions.npz"
            exact = transitions(path,cloud,ref,truth.target,baseline,data["rules"])
            for m,delta in changes.items():
                candidate = labels_of(label_map(data["rules"][m]))
                stats = counts_for(b,candidate,counts)
                if exact[m] != [stats["gain"],stats["damage"]]:
                    raise ValueError("Cluster and vertex transition counts disagree")
            cases[sid][arm] = {"scores":records,"preservation":changes,"stages":evaluations,
                               "oracle":src["oracle"],"archived_whole":src["pools"]["expanded"],
                               "transition_sha256":file_sha256(path),
                               "accepted":{m:p["intervals"] if p else [] for m,p in data["selected"].items()},
                               "anchor_admissions":data["anchor_admissions"]}
        print("Scored sealed repairs",cohort,sid,flush=True)
    receipt(folder/"evaluation.json",{"cases":cases,"actor_freeze_sha256":file_sha256(folder/"actor_freeze.json")})


def pareto(choices):
    best = -1
    for row in sorted(choices,key=lambda r:(r["damage"],-r["correct"],str(r["id"]))):
        if row["correct"] > best:
            yield row
            best = row["correct"]


def select_oracle(options_by_case,budget=None):
    """Optimize an exact aggregate damage budget with one complete map per case."""
    if budget is None:
        picked = {sid:max(rows,key=lambda r:(r["correct"],-r["damage"],r["id"]=="no-op"))
                  for sid,rows in options_by_case.items()}
    else:
        states = {0:(0,{})}
        for sid,rows in options_by_case.items():
            new = {}
            for r in pareto(rows):
                for spent,(correct,selected) in states.items():
                    cost,value = spent+r["damage"],correct+r["correct"]
                    if cost <= budget and (cost not in new or value>new[cost][0]):
                        new[cost] = (value,{**selected,sid:r})
            best = -1
            states = {}
            for spent,(correct,selected) in sorted(new.items()):
                if correct > best:
                    states[spent] = correct,selected
                    best = correct
        _,picked = max(states.values(),key=lambda r:r[0])
    return {"correct":sum(r["correct"] for r in picked.values()),
            "damage":sum(r["damage"] for r in picked.values()),"picked":picked}


def compare(cases, arm, stage, cfg):
    records = {sid:c[arm]["stages"][stage]["options"] for sid,c in cases.items()}
    budgets = floor(cfg["maximum_damage"]*sum(r["whole"][0]["correct"] for r in records.values()))
    result = {}
    for name in ("whole","restricted","single","width_three","double"):
        extra = {"width_three":"single","double":"single"}.get(name)
        options_by_case = {sid:r[name]+(r[extra][1:] if extra else []) for sid,r in records.items()}
        if extra:
            for sid,rows in options_by_case.items():
                options_by_case[sid] = [dict(row,id=f"{name}:{row['id']}" if i<len(records[sid][name])
                                           else f"single:{row['id']}") if row["id"]!="no-op" else row
                                        for i,row in enumerate(rows)]
        result[name] = {"unrestricted":select_oracle(options_by_case),
                        "constrained":select_oracle(options_by_case,budgets)}
    for kind in ("unrestricted","constrained"):
        base = result["whole"][kind]
        for name,values in result.items():
            winner = values[kind]
            winner["gain_over_whole"] = winner["correct"]-base["correct"]
            winner["improved_anatomies"] = [s for s,r in winner["picked"].items()
                                          if r["correct"]>base["picked"][s]["correct"]]
    return {"damage_budget":budgets,"methods":result}


def actor_summaries(cases, arm):
    b = {sid:a[arm]["scores"]["L0"] for sid,a in cases.items()}
    results = {}
    for method in cases[next(iter(cases))][arm]["scores"]:
        rows = {sid:a[arm]["scores"][method] for sid,a in cases.items()}
        outcomes = [a[arm] for a in cases.values()]
        delta = Counter()
        for x in outcomes:
            delta.update({k:v for k,v in x["preservation"].get(method,{}).items() if isinstance(v,int)})
        repairs = [x for x in outcomes if x["accepted"].get(method)]
        result = summary(rows)
        results[method] = {"summary":result,"transitions":dict(delta),"accepted":len(repairs),
                           "beneficial":sum(x["scores"][method]["domains"]["target_semantic"]["correct"] >
                                            x["scores"]["L0"]["domains"]["target_semantic"]["correct"] for x in repairs),
                           "interval_lengths":[h-l+1 for x in repairs for l,h in x["accepted"][method]],
                           "guard":eligible(cases,list(cases),arm,method,result,summary(b)),
                           "paired":paired_targets(rows,b,**settings()["bootstrap"])}
    return results


def aggregate(out):
    cases = {}
    for i in range(4):
        folder = out/f"fold-{i}"
        part=sealed(folder/"evaluation.json")
        check(folder/"actor_freeze.json",part["actor_freeze_sha256"])
        if cases.keys() & part["cases"].keys():
            raise ValueError("Outer evaluation contains duplicate parents")
        cases.update(part["cases"])
    if len(cases)!=28:
        raise ValueError("D28 evaluation is incomplete")
    cfg = settings()
    reports = {}
    for arm in ARMS:
        q = sum(x[arm]["scores"]["L0"]["domains"]["target_semantic"]["qualified"] for x in cases.values())
        if q != 34023:
            raise ValueError("Changed measured D28 target denominator")
        reports[arm] = {"oracle":{stage:compare(cases,arm,stage,cfg) for stage in ("raw","emitted")},
                        "actors":actor_summaries(cases,arm),"qualified":q}
    return cases,reports


def gate(out, name="gate"):
    cases,reports = aggregate(out)
    cfg = settings()
    threshold = ceil(34023*cfg["minimum_interval_gain"])
    compared = "double" if name=="gate" else "single"
    gates = {}
    for arm,report in reports.items():
        methods = report["oracle"]["emitted"]["methods"]
        increased = [sid for sid, row in methods["single"]["unrestricted"]["picked"].items()
                     if row["id"]!="no-op" and row["net"]>0]
        gate_options = {h:methods[compared][h] for h in ("unrestricted","constrained")}
        gates[arm] = {"train": any(v["gain_over_whole"]>=threshold and len(v["improved_anatomies"])>=2
                                   for v in gate_options.values()),
                      "compare":compared,"double_indicated":len(increased)>=cfg["minimum_improved_anatomies"],
                      "single_beneficial_cases":increased,
                      "differences":{h:{k:v[k] for k in ("gain_over_whole","improved_anatomies")} for h,v in gate_options.items()}}
    result = {"decisions":gates,"threshold":threshold,"report":reports,
              "source_evaluations":{str(i):file_sha256(out/f"fold-{i}/evaluation.json") for i in range(4)}}
    receipt(out/f"{name}.json",result)
    print("D28", name, gates,flush=True)
    return result


def run_fold(root,out,i,double=False):
    folder = out/f"fold-{i}"
    if double and not any(x["double_indicated"] for x in sealed(out/"single_gate.json")["decisions"].values()):
        return
    if double:
        preserved=out/f"single-fold-{i}"
        if not preserved.exists():
            folder.rename(preserved)
    src = prepare_cases(root,folder,"development",i,allow_two=double)
    score_cases(root,folder,"development",i,src)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("single","double","single-gate","gate"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--fold",type=int,choices=range(4))
    a=p.parse_args()
    if a.stage.endswith("gate"):
        gate(a.out,a.stage.replace("-","_"))
    else:
        run_fold(a.root,a.out,a.fold,double=a.stage=="double")


if __name__=="__main__":
    main()
