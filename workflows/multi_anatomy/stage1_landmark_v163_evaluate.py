"""Score sealed V16.3 actor decisions and component diagnostics."""

from collections import Counter

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v131_evaluate import paired_interval
from .stage1_landmark_v134a_evaluate import summary
from .stage1_landmark_v138_run import release
from .stage1_landmark_v153_evaluate import count
from .stage1_landmark_v162_decode import ARMS
from .stage1_landmark_v162_evaluate import arm_summary, evaluate
from .stage1_landmark_v163_reproduce import FIT_STAGES, V162
from .stage1_landmark_v163_study import H0, H1R3, H1R4, H2, H3, H4

HIST = (H0,H1R3,H1R4,H2,H3,H4)


def evaluate_stage(root,out,stage):
    prev = root/V162
    saved = sealed(prev/"evaluation"/f"{stage}.json")
    lock = sealed(out/"baseline_lock.json")
    audit_file = out/"structural_audit"/f"{stage}.json"
    check(audit_file,lock["audit"][stage])
    audit = sealed(audit_file)

    def case(sid, card, report, arrays, owners, weights, n):
        base = saved[sid]
        assert base["actor_sha256"]==card["previous_actor_sha256"]==audit[sid]["source_actor_sha256"]
        path = prev/"evaluated_maps"/f"{sid}.npz"
        check(path,base["map_sha256"])
        old = npz(path)
        for key in ("vertex_index","membership","qualified","reference_owner","R2_G0"):
            np.testing.assert_array_equal(arrays[key],old[key])
        for new, before in ((H0,ARMS[0]),(H1R3,ARMS[3]),(H1R4,ARMS[4])):
            np.testing.assert_array_equal(arrays[new],old[before])
            assert json_value(report["arms"][new])==base["arms"][before], (sid,new)
        assert report["relative"][H1R3]["ideal_correct"]==base["relative"][ARMS[3]]["ideal_correct"]
        report["selected_graph"] = card["selected_graph"]
        report["original_violations"] = {"all":len(audit[sid]["violations"]),
                                         "direct":sum(r["probabilities_i_to_j"] is not None
                                                      for r in audit[sid]["violations"])}
        report["component_evaluator"] = {}
        report["solvers"] = {}
        for arm, record in card["constrained"].items():
            components = record if arm=="archive_forest" else record["components"]
            if arm!= "archive_forest":
                report["solvers"][arm] = record["solver"]
            details = []
            for r in components:
                assigned = {int(i):slot for i,slot in r["nodes"].items()}
                sub = {i:owners[i]-slot for i,slot in assigned.items() if i in owners}
                starts = Counter(sub.values())
                ideal = max(r["starts"],key=lambda q:count({int(i):v for i,v in q["labels"].items()},weights))
                measured = next((q for q in r["starts"] if q["start"]==r["selected"]),None)
                links = [tuple(e) for e in r["active_edges"] if set(e)<=owners.keys()]
                details.append({"qualified_nodes":sorted(sub),"inferred_owner_shifts":sub,"shift_counts":starts,
                                "needed_qualified_span":max((assigned[i] for i in sub),default=0)-
                                min((assigned[i] for i in sub),default=0),
                                "ideal_start":ideal["start"],
                                "ideal_correct":count({int(i):v for i,v in ideal["labels"].items()},weights),
                                "measured_correct":count({int(i):v for i,v in measured["labels"].items()},weights)
                                                   if measured else 0,
                                "active_qualified":len(links),"exact_active_qualified":sum(
                                    assigned[j]-assigned[i]==owners[j]-owners[i] for i,j in links)})
            report["component_evaluator"][arm] = details
            if arm in (H2,H3):
                report["relative"][arm].update({
                    "active_qualified":sum(v["active_qualified"] for v in details),
                    "exact_active_qualified":sum(v["exact_active_qualified"] for v in details),
                    "active_measured":len(record["solver"]["active_edges"]),
                    "R3_exact_lost":lost_relationships(card["arms"][H1R3],card["arms"][arm],card["edges"],owners),
                })
    evaluate(root,out,stage,control=H0,final_arm=H4,case_hook=case)


def lost_relationships(before, after, edges, owners):
    def exact(product):
        p = product["relative"]
        at = {i:(k,v) for k,g in enumerate(p[0] if p else ()) for i,v in g}
        return {(i,j) for i,j in edges if i in owners and j in owners and i in at and j in at
                and at[i][0]==at[j][0] and at[j][1]-at[i][1]==owners[j]-owners[i]}
    return len(exact(before)-exact(after))


def stats(cases):
    result = {}
    for arm in HIST:
        subset = {s:r for s,r in cases.items() if arm in r["arms"]}
        if not subset:
            continue
        result[arm] = row = arm_summary(subset,arm,control=H0)
        row["anatomies"] = len(subset)
        row["relative"] = relative_totals(subset,arm)
        tallies = [r["solvers"][arm] for r in subset.values() if arm in r["solvers"]]
        if tallies:
            row["solver"] = {"admissible":sum(r["incumbent_admissible"] for r in tallies),
                             "certified":sum(r["certified"] for r in tallies),
                             "forest":sum(r["decoder"]=="confidence forest" for r in tallies),
                             "abstained":sum(r["decoder"]=="abstained" for r in tallies),
                             "seconds":sum(r["seconds"] for r in tallies)}
    return result


def relative_totals(cases,arm):
    rows = [r["relative"][arm] for r in cases.values() if arm in r["relative"]]
    return {key:sum(r.get(key,0) for r in rows) for key in (
        "qualified","covered","exact","cross_level_covered","components","unresolved_nodes","nodes",
        "ideal_correct","A1_correct_lost","active_qualified","exact_active_qualified","active_measured",
        "R3_exact_lost")} if rows else None


def decide(root,out,plan):
    folds = [sealed(out/"evaluation"/f"{stage}.json") for stage in FIT_STAGES]
    cases = {s:r for fold in folds for s,r in fold.items()}
    if len(cases)!=28 or any(r["cohort"]!="D28" for r in cases.values()):
        raise ValueError("D28 must contain exactly the 28 original development cases")
    metrics = stats(cases)
    before,new = metrics[H0],metrics[H4]
    gates = {"net":new["net"]>=plan["min_net"] and new["correct"]>=30524,
             "anatomies":len(new["improved"])>=plan["min_improved"],
             "preservation":new["damage"]["A1"]["damaged"]<=plan["max_damage"] and
             new["damage"]["A1"]["preserved"]>=plan["min_retention"]*before["correct"],
             "no_new_catastrophes":not new["new_catastrophes"],"engineering":new["engineering"]["pass"]}
    r2 = summary({s:r["R2"]["scores"]["E0"] for s,r in sealed(
        release(root,"6b")/"development.json")["cases"].items()})
    official = r2["domains"]["target_semantic"]
    measured = new["measure"]["domains"]["target_semantic"]
    official_guards = {"correct":measured["correct"]>official["correct"],
                       "macro":measured["overall_accuracy_anatomy_macro"]>official["overall_accuracy_anatomy_macro"],
                       "structures":all(new["measure"]["structures"][k]>=r2["structures"][k]
                                        for k in ("numbered_50","numbered_75")),
                       "failures":all(new["measure"]["reliability"][k]<=r2["reliability"][k]
                                      for k in ("below_20","complete_abstention")),
                       "preservation":new["damage"]["R2"]["damaged"]<=.01*official["correct"]}
    fit_lock = sealed(out/"fitting_lock.json")
    fit = {}
    for stage,digest in fit_lock["stages"].items():
        path = out/"fitting"/f"{stage}.json"
        check(path,digest)
        fit[stage] = sealed(path)
    historical = {"h3_active":sum(r["h3_active"] for r in fit.values())>2,
                  "chosen":H3 if sum(r["chosen"]==H3 for r in fit.values())>2 else H2}
    paired = {}
    for arm in metrics:
        a,b = paired_domains(cases,arm,H0)
        paired[arm] = paired_interval(a,b,"correct","qualified",
                                      draws=plan["bootstrap_replicates"],seed=plan["bootstrap_seed"])
    receipt(out/"development.json",{"metrics":metrics,"gates":gates,"promotes":all(gates.values()),
            "official_guards":official_guards,"replaces_R2":all(gates.values()) and all(official_guards.values()),
            "official":official,"paired":paired,"historical":historical,
            "evaluation":{s:file_sha256(out/"evaluation"/f"{s}.json") for s in FIT_STAGES},
            "fitting_lock":file_sha256(out/"fitting_lock.json")})
    print("D28 research gates",gates,"H4",new["correct"],"historical",historical,flush=True)


def paired_domains(cases,arm,control):
    m = lambda x:{s:r["arms"][x]["score"]["domains"]["target_semantic"]
                  for s,r in cases.items() if arm in r["arms"]}
    return m(arm),m(control)
