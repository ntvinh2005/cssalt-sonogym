"""Compile the ranking diagnosis and measured ablation tables."""

import argparse
import csv
from pathlib import Path

from experiments.multi_anatomy.stage1_model_b_v13_8.report import rate, table
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets
from workflows.multi_anatomy.stage1_landmark_v142 import ARMS, summarize


def points(row):
    d = row["metrics"]["domains"]["target_semantic"]
    return rate(d["correct"],d["qualified"])


def target(row):
    return row["score"]["domains"]["target_semantic"]


def measured_table(summary):
    data = []
    for a,x in summary.items():
        m = x["metrics"]
        p = m["domains"]["target_semantic"]
        eng = m["engineering"]["rates"]
        l5,shift = [rate(eng[k]["numerator"],eng[k]["denominator"])
                    for k in ("l5_start_accuracy","global_shift_rate")]
        s = m["structures"]
        r = m["reliability"]
        d = x["transitions"]["A1"]
        interval = x["paired"]["A1"]
        lo,hi = interval["micro_95_interval"]
        data.append([a,points(x),rate(p["correct"],p["assigned"]),f'{p["assignment_coverage"]:.1%}',
                     rate(p["part_level_correct"],p["qualified"]),
                     f'{s["numbered_50"]}/{s["qualified"]} · {s["numbered_75"]}/{s["qualified"]}',l5,shift,
                     f'{p["overall_accuracy_anatomy_macro"]:.1%}',f'{r["min"]:.1%} · {r["median"]:.1%}',
                     f'{d["preserved"]:,} · {d["gained"]:,} · {d["damaged"]:,}',
                     x["transitions"]["R2"]["damaged"],len(x["new_catastrophes"]),len(x["recovered"]),
                     f'{100*interval["micro_difference"]:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]'])
    return table(("Arm","Correct / target","Correct / assigned","Coverage","Part and level","Strict · 75%","Correct L5",
                  "Shifts","Macro","Worst · median","A1 preserved · gained · damaged","R2/G0 damaged",
                  "New catastrophic","Recovered","Paired versus A1 pp"),data)


def ranking_table(stats):
    data = [[a,s["pool"],s["post_pool"],s["metrics"]["oracle_conditioned"]["oracle_correct"],
             s["raw_top"],s["post_top"],s["raw_regret"],s["propagated_regret"],
             " · ".join(map(str,s["raw_top_k"]))," · ".join(map(str,s["post_top_k"]))]
            for a,s in stats.items()]
    return table(("Arm","Raw Oracle","Propagated Oracle","Perfect Oracle","Selected raw","Selected propagated",
                  "Raw regret","Propagated regret","Raw top 1 · 3 · 5","Propagated top 1 · 3 · 5"),data)


def diagnosis_tables(rows):
    summary = []
    details = []
    for sid,data in rows.items():
        candidates = [data[k] for k in ("selected","best_raw","best_propagated")]
        summary.append([sid,data["qualified"],data["frozen_actual"],*[
          f'{r["rank"]} · {r["score"]:.3f} · {r["raw"]} · {r["propagated"]}' for r in candidates]])
        details += [f"### {sid}","",table(("Feature","Weight","Selected value","Selected contribution",
                    "Best raw value","Best raw contribution","Best propagated value","Best propagated contribution"),
                    [[name,f"{w:.5f}",*[f'{v:.5f}' for h in candidates
                                        for v in (h["features"][name],h["contributions"][name])]]
                     for name,w in data["coefficient"].items()]),""]
        for stage in ("raw","propagated"):
            changes = data[stage+"_changes"]
            levels = ", ".join(f'{i} ({old if old is not None else "—"} → {new if new is not None else "—"})'
                               for i,(old,new) in changes["levels"].items())
            details += [f'{stage.title()} comparison to its Oracle changes {len(changes["levels"])} cluster assignments '
                        f'and {len(changes["changed_same_group_pairs"])} same-group pairs among jointly assigned clusters.',
                        "",levels or "All assignments agree.",""]
    return table(("Anatomy","Qualified","Emitted correct","Selected rank · score · raw · propagated",
                  "Best raw rank · score · raw · propagated","Best propagated rank · score · raw · propagated"),summary),details


def write(out):
    lock = sealed(out/"development.json")
    receipts = {"D28":lock["cases"],**{r:sealed(out/r/"evaluation.json")["cases"]
                                     for r in ("calibration","retrospective")}}
    stats = {"D28":lock["summary"]}
    for role in ("calibration","retrospective"):
        data = receipts[role]
        stats[role] = summarize(data)
        for a,r in stats[role].items():
            r["paired"] = {"A1":paired_targets({s:v[a]["score"] for s,v in data.items()},
                          {s:v["B0"]["score"] for s,v in data.items()},seed=142)["target_overall"]}
    diag = sealed(out/"diagnosis.json")
    audit_table,details = diagnosis_tables(diag)
    coeff = []
    for scope in (*[f"fold-{i}" for i in range(4)],"historical"):
        h = sealed(out/scope/"heads.json")
        for a,x in h["heads"].items():
            coeff.append([scope,a,h["fractions"][a] if h["fractions"][a] is not None else "retain",
                          round(x["unit"],6),x["head"]["penalty"],*[round(w,5) for w in x["head"]["coefficients"]],
                          *(["—"]*3 if a=="B1" else [])])
    cases = []
    for role,rows in receipts.items():
        for s,r in sorted(rows.items()):
            cases.append([role,s,target(r["B0"])["qualified"],*[target(r[a])["correct"] for a in ARMS],
                *[target(r[a])["assigned"] for a in ARMS],r["B0"]["pool"],r["B0"]["post_pool"],
                *[r[a]["oracle_rank"] for a in ARMS],*[r[a]["transitions"]["A1"]["damaged"] for a in ARMS]])
    columns = ("Cohort","Anatomy","Qualified",*[a+" correct" for a in ARMS],*[a+" assigned" for a in ARMS],
               "Raw Oracle","Propagated Oracle",*[a+" propagated Oracle rank" for a in ARMS],
               *[a+" A1 damage" for a in ARMS])
    with (out/"per_anatomy.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(cases)
    head = sealed(out/"fold-0/heads.json")["heads"]["B2"]["head"]["features"]
    docs = Path(__file__).resolve().parents[3]/"docs/research"
    companion = ["# Phase 1 Model B V14.2 per-anatomy results","",
                 "Counts use the original qualified measured vertex indices.","",table(columns,cases),"",
                 "## Fitted coefficients and replacement margins","",
                 table(("Fit","Arm","Margin fraction","Fit gap unit","L2",*head),coeff),"",
                 "## Frozen candidate feature contributions","",
                 "Each contribution is the corresponding frozen S2 coefficient times the candidate feature. Exact pair changes, cluster maps and complete candidate lists are in `diagnosis.json`.","",*details]
    (docs/"PHASE1_MODEL_B_V14_2_PER_ANATOMY.md").write_text("\n".join(companion).rstrip()+"\n")
    benchmark = []
    for role,r in stats.items():
        benchmark.extend([f"**{role}**","",measured_table(r),"",ranking_table(r),""])
    replacements = {
        "RESULT":f'**Decision: experimental reference {lock["experimental"]}, official retained method {lock["official"]}.** '
                  +" ".join(f'{a} reaches {points(stats["D28"][a])} on D28.' for a in ARMS),
        "DIAGNOSIS":audit_table,
        "METRICS":"\n".join(benchmark),
        "CASES":table(("Anatomy","Qualified","B0 emitted","B1 emitted","B2 emitted","Propagated Oracle",
                        "B0 · B1 · B2 propagated Oracle rank"),[
            [s,target(r["B0"])["qualified"],*[target(r[a])["correct"] for a in ARMS],r["B0"]["post_pool"],
             " · ".join(str(r[a]["oracle_rank"]) for a in ARMS)]
            for role,v in receipts.items() for s,r in sorted(v.items()) if s in diag]),
    }
    targetfile = docs/"PHASE1_MODEL_B_V14_2_REPORT.md"
    content = targetfile.read_text()
    for k,v in replacements.items():
        content = content.replace("\n"+k+"\n","\n"+v+"\n")
    targetfile.write_text(content)
    receipt(out/"results.json",{"summary":stats,"experimental":lock["experimental"],"official":lock["official"],
                                "historical_fractions":lock["historical_fractions"]})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    write(p.parse_args().out)
