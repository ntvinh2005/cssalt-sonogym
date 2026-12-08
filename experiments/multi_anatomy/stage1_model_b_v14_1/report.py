"""Write the measured ablation report from sealed actor and evaluator receipts."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_model_b_v13_8.report import number_row, rate, table
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets
from workflows.multi_anatomy.stage1_landmark_v138_run import release
from workflows.multi_anatomy.stage1_landmark_v141 import ARM, DIAGNOSTIC, pair_mean, summarize


def correct(row):
    return row["score"]["domains"]["target_semantic"]["correct"]


def point_summary(row):
    d = row["metrics"]["domains"]["target_semantic"]
    return rate(d["correct"], d["qualified"])


def format_interval(row):
    low, high = row["micro_95_interval"]
    return f'{100*row["micro_difference"]:+.2f} pp [{100*low:+.2f}, {100*high:+.2f}]'


def compile_tables(root,out):
    lock = sealed(out/"development.json")
    cohorts = {"D28":lock["cases"],
               **{p:sealed(out/p/"evaluation.json")["cases"] for p in ("calibration","retrospective")}}
    diagnostic = {}
    totals = {}
    per = []
    for role,cases in cohorts.items():
        location = "development.json" if role=="D28" else f"locked/{role}/evaluation.json"
        official = sealed(release(root,"6b")/location)["cases"]
        scores = {a:summarize({s:r["arms"][a] for s,r in cases.items()}) for a in lock["arms"]}
        scores["R2/G0"] = summarize({s:{"score":r["R2"]["scores"]["E0"],
            "pool":r["R2"]["pools"]["old"]["raw_best"],
            "post_pool":r["R2"]["pools"]["old"]["propagated_best"],
            "raw_top":r["R2"]["audit"]["ranking"]["E0"]["raw_correct"],"pool_size":0,"changed":False,
            "transitions":{a:{"preserved":0,"gained":0,"damaged":0} for a in ("R2",ARM)}}
            for s,r in official.items()})
        for a in lock["arms"]:
            scores[a]["paired"] = {b:paired_targets({s:r["arms"][a]["score"] for s,r in cases.items()}, base,seed=141)
                ["target_overall"] for b,base in (("A0",{s:r["arms"]["A0"]["score"] for s,r in cases.items()}),
                              ("R2",{s:r["R2"]["scores"]["E0"] for s,r in official.items()}))}
        totals[role] = scores
        for sid,row in sorted(cases.items()):
            q = row["arms"]["A0"]["score"]["domains"]["target_semantic"]["qualified"]
            counts = {a:correct(x) for a,x in row["arms"].items()}
            per.append([role,sid,q,official[sid]["R2"]["scores"]["E0"]["domains"]["target_semantic"]["correct"],
                        *[counts[a] for a in lock["arms"]],*[row["arms"][a]["pool"] for a in lock["arms"]],
                        *[row["arms"][a]["transitions"][ARM]["damaged"] for a in lock["arms"]]])
            if sid in DIAGNOSTIC:
                diagnostic[sid] = {"role":role,"qualified":q,**row}
    headers = ["Cohort","Anatomy","Qualified","R2/G0",*lock["arms"],
               *[a+" raw Oracle" for a in lock["arms"]],*[a+" correct A0 labels lost" for a in lock["arms"]]]
    with (out/"per_anatomy.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(per)
    return lock, cohorts, totals, headers, per, diagnostic


def result_table(methods):
    labels = ("Method","Correct / target","Correct / assigned","Correct part and level","Strict · 75%","L5","Shifts",
              "Worst · median","Raw selected · raw pool · propagated pool","Perfect","Coverage","Macro","Ranking regret",
              "Correct A0 gained · lost","Correct R2/G0 lost","Paired vs A0 95% interval")
    rows = []
    for a,r in methods.items():
        m = r["metrics"]["domains"]["target_semantic"]
        g = r["transitions"][ARM]
        rows.append([*number_row(a,r),f'{m["assignment_coverage"]:.1%}',f'{m["overall_accuracy_anatomy_macro"]:.1%}',
                     r["rank_regret"],f'{g["gained"]:,} · {g["damaged"]:,}' if a!="R2/G0" else "—",
                     r["transitions"]["R2"]["damaged"] if a!="R2/G0" else "—",
                     format_interval(r["paired"]["A0"]) if "paired" in r else "—"])
    return table(labels,rows)


def write(root,out):
    lock, cases, totals, headers, per, diagnostic = compile_tables(root,out)
    d = totals["D28"]
    common = list(cases["D28"].values())
    pairs = [q["pair"] for q in common]
    pair_rows = []
    for a in ("geometry","learned"):
        confusion = np.sum([r[a] for r in pairs],axis=0)
        pair_rows.append([a,int(confusion.sum()),f"{pair_mean(pairs,a):.1%}",
                          *[rate(int(r[i]),int(r.sum())) for i,r in enumerate(confusion)]])
    comparisons = [r["pair_rank_audit"] for r in common]
    count = sum(r["pairs"] for r in comparisons)
    relation_rank = {a:sum(r[a] for r in comparisons)/max(1,count) for a in ("geometry","learned")}
    print("Candidate relation preference",relation_rank,"on",count,flush=True)
    audit = sealed(out/"s1123_anchor_audit.json")
    ref = audit["reference_edge"]["s"]
    edges = [[f'{r["s"]:.2f}',f'{r["s"]-ref:+.2f}',len(r["vertices"]),len(r["lanes"]),
              ", ".join(str(a) for a in r["thresholds"]),r["valid"]] for r in audit["regions"]]
    outcomes = [[s,r["role"],r["qualified"],
                 *[f'{correct(r["arms"][a]):,} / {r["arms"][a]["pool"]:,}' for a in lock["arms"]]]
                for s,r in diagnostic.items()]
    anchor_case = diagnostic["s1123"]
    oracle_lines = [[a["kind"],a["edge_mm"],a["candidates"],a["raw_oracle"],a["propagated_oracle"]]
                    for a in anchor_case["anchor_oracle"]]
    output = {"summary":totals,"diagnostic":diagnostic,"retained":lock["retained"],"inner":lock["inner"],
              "association_pairs":pair_rows,"candidate_relation_preferences":relation_rank}
    receipt(out/"results.json",output)
    docs = Path(__file__).resolve().parents[3]/"docs/research"
    companion = "# Phase 1 Model B V14.1 per-anatomy results\n\n"
    companion += "All correct and damaged counts use the same qualified target points at the original vertex indices.\n\n"
    companion += table(headers,per)+"\n"
    for role, rows in totals.items():
        companion += f"\n## {role}\n\n"+result_table(rows)+"\n"
    companion += "\n## Diagnostic cases\n\n"+table(("Anatomy","Cohort","Qualified",*lock["arms"]),outcomes)+"\n"
    companion += "\nEach arm cell gives final correct points followed by its raw Candidate-Pool Oracle.\n"
    (docs/"PHASE1_MODEL_B_V14_1_PER_ANATOMY.md").write_text(companion)
    sections = {
       "RESULT":f'**Decision: retain {lock["retained"]}.** A0 reproduces J-Long/S2 at {point_summary(d["A0"])} on D28. '
                  +" ".join(f'{a} reaches {point_summary(d[a])}.' for a in lock["arms"][1:]),
       "ANCHORS":table(("Raw edge mm","Error mm","Points","Scan lanes","Thresholds","Stable"),edges)+"\n\n"+
                 table(("s1123 anchor","S1 edge mm","Starts","Raw Oracle","Propagated Oracle"),oracle_lines)+"\n\n"+
                 f'On D28, {sum(c["admitted_regions"]>0 for c in common)}/28 anatomies have an admitted alternative. '
                 f'A1 selects an alternative on {sum(c["arms"]["A1"]["selected_anchor"]>0 for c in common)}/28. '
                 f'On s1123 A1 emits {correct(anchor_case["arms"]["A1"]):,} correct points with corrected edge '
                 f'{anchor_case["arms"]["A1"]["anchor_s"]:.2f} mm.',
       "PAIRS":table(("Model","Held pairs","Anatomy-macro balanced accuracy","Same recall","Adjacent recall","Distant recall"),
                     pair_rows)+"\n\n"+
               f'Inner held anatomy balanced accuracy is {lock["inner"]["geometry"]:.1%} for geometry and '
               f'{lock["inner"]["learned"]:.1%} for logistic regression. The identical outer candidate pairs yield '
               f'{relation_rank["geometry"]:.1%} utility-preference agreement from the old same-level feature and '
               f'{relation_rank["learned"]:.1%} from the blended feature across {count:,} comparisons with unequal utility.',
       "NUMBERING":result_table(d)+"\n\n"+(
                    "A3 ran after both changes made positive gains on different D28 anatomies." if "A3" in d else
                    "A3 was skipped because the independent arms did not both show positive gains and complementary anatomy improvements.")+
                    "\n\n"+table(("Anatomy","Cohort","Qualified",*lock["arms"]),outcomes)+
                    "\n\nEach diagnostic cell gives the final correct count followed by the raw Candidate-Pool Oracle.",
       "HISTORICAL":table(("Method","Four calibration anatomies","Twelve retrospective anatomies","Retrospective paired vs A0"),
          [[a,point_summary(totals["calibration"][a]),point_summary(totals["retrospective"][a]),
            format_interval(totals["retrospective"][a]["paired"]["A0"]) if a!="R2/G0" else "—"]
           for a in (*lock["arms"],"R2/G0")]),
    }
    report = docs/"PHASE1_MODEL_B_V14_1_REPORT.md"
    content = report.read_text()
    for k,v in sections.items():
        content = content.replace("\n"+k+"\n","\n"+v+"\n")
    report.write_text(content)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    write(a.root,a.out)
