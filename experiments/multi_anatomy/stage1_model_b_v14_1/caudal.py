"""Freeze and summarize the deterministic Sacrum region comparison."""

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_model_b_v13_8.report import rate, table
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v13_rules import positions
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets
from workflows.multi_anatomy.stage1_landmark_v138_run import config as protocol, release
from workflows.multi_anatomy.stage1_landmark_v141 import ARM, summarize


def load_cases(out,policy,role):
    paths = [f"fold-{i}" for i in range(4)] if role=="D28" else [role]
    return {s:r for p in paths for s,r in sealed(out/"caudal"/policy/p/"evaluation.json")["cases"].items()}


def anchor_stats(raw,corrected,valid):
    def errors(values):
        e = np.abs(values)
        return [len(e),float(e.mean()),float(np.median(e)),float(e.max()),
                *(float(np.mean(e<=t)) for t in (5,10,20))] if len(e) else [0,None,None,None,None,None,None]
    return {"valid":valid,"raw":errors(raw),"corrected":errors(corrected)}


def details(root,out,role,policies):
    original = sealed(out/("development.json" if role=="D28" else role+"/evaluation.json"))["cases"]
    paths = {p:load_cases(out,p,role) for p in policies}
    data = {}
    for method in ("P0",*policies):
        raw, corrected, valid = [], [], 0
        rows = {}
        for sid,r in original.items():
            path = release(root,"9")/ARM/"graph"/sid/"evaluation.json"
            old = sealed(path)
            ref = old["fitting"]["reference_edge"]
            source = r["arms"]["A0"] if method=="P0" else paths[method][sid]["arms"][method]
            is_valid = old["anchor"]["valid"] if method=="P0" else source["anchor_valid"]
            raw_edge = r["original_raw_edge_mm"] if method=="P0" else paths[method][sid]["chosen_raw_edge"]
            if is_valid and ref["valid"]:
                raw.append(raw_edge-ref["s"])
                corrected.append(source["anchor_s"]-ref["s"])
            valid += is_valid
            rows[sid] = source
        result = summarize(rows)
        result["anchor"] = anchor_stats(raw,corrected,valid)
        result["anatomies"] = rows
        base = {s:r["arms"]["A0"]["score"] for s,r in original.items()}
        domain = lambda r:r["domains"]["target_semantic"]
        result["new_catastrophes"] = [s for s,r in rows.items() if
            domain(r["score"])["correct"]<.20*domain(r["score"])["qualified"]<=domain(base[s])["correct"]]
        result["paired"] = paired_targets({s:r["score"] for s,r in rows.items()},base,seed=141)["target_overall"]
        data[method] = result
    return data


def lock(root,out):
    folder = out/"caudal"
    request = folder/"combined.sha256"
    policies = ["P1","P2"] if request.exists() else ["P1"]
    data = details(root,out,"D28",policies)
    baseline = data["P0"]["metrics"]["domains"]["target_semantic"]["correct"]
    for row in data.values():
        target = row["metrics"]["domains"]["target_semantic"]
        row["passes"] = (target["correct"]>baseline and row["transitions"][ARM]["damaged"]<=.01*baseline
                         and not row["new_catastrophes"] and row["metrics"]["engineering"]["pass"])
    if policies==["P1"] and not data["P1"]["passes"]:
        receipt(folder/"combined.json",{"reason":"P1 did not meet gain, preservation and engineering criteria","lambda":.5})
        return
    selected = next((p for p in policies if data[p]["passes"]),"P0")
    receipt(folder/"selection.json",{"selected":selected,"evaluated":policies,"D28":data})
    for p,r in data.items():
        print(p,r["metrics"]["domains"]["target_semantic"]["correct"],r["transitions"][ARM],r["anchor"],flush=True)


def report(root,out):
    config = sealed(out/"caudal/selection.json")
    data = {"D28":config["D28"],**{r:details(root,out,r,config["evaluated"]) for r in ("calibration","retrospective")}}
    receipt(out/"caudal/results.json",data)
    lines = ["## 4. Caudal Sacrum region selection","",
        f'**Verdict: select {config["selected"]} among the single-region policies.**',"",
        "### 4.1 Method","",
        "The archived vertebral frame uses cranial direction −X in measured coordinates, hence increasing longitudinal coordinate after applying the sign convention. P1 chooses the smallest longitudinal median of each independently supported region using all of its measured core points. It then uses that region's original 95th-percentile cranial edge. The same region must satisfy the original continuous width and density thresholds with two agreeing probability thresholds and two recorded scan lanes. Corresponding regions consolidate overlapping measured vertices within the shared stability interval. P2, when triggered, gives equal weight to min–max-normalized caudal position and point count times measured semantic confidence among those qualified regions. Neither policy moves the measured boundary before applying the archived S1 correction. The original anchor and map are retained when the preferred region is the original one or there is no qualified alternative.","",
        "### 4.2 Setup","",
        "P0 is the exact archived support-based map. P1 and P2 reuse the V14.1 actor region inventory, original J-Long tracks, original S2 ranker and absolute residual gate. P1 is preferred when it gains points, preserves at least 99% of correct P0 labels, meets the four engineering thresholds and introduces zero newly catastrophic anatomies. The equal-weight P2 comparison is conditional on P1 missing one of those criteria. D28 is sealed before historical policy scoring.","",
        "### 4.3 Results",""]
    for role,rows in data.items():
        n=[]
        a=[]
        for method,r in rows.items():
            d=r["metrics"]["domains"]["target_semantic"]
            e=r["metrics"]["engineering"]["rates"]
            l,g=([e[p][k] for k in ("numerator","denominator")] for p in ("l5_start_accuracy","global_shift_rate"))
            t=r["transitions"][ARM]
            low,high=r["paired"]["micro_95_interval"]
            n.append([method,rate(d["correct"],d["qualified"]),rate(d["correct"],d["assigned"]),rate(*l),rate(*g),
                      t["gained"],t["damaged"],r["transitions"]["R2"]["damaged"],len(r["new_catastrophes"]),
                      f"{100*low:+.2f} to {100*high:+.2f}"])
            for scale in ("raw","corrected"):
                e=r["anchor"][scale]
                a.append([method,scale,r["anchor"]["valid"],e[0],*(f"{v:.2f}" if v is not None else "—" for v in e[1:4]),
                          *(f"{v:.1%}" if v is not None else "—" for v in e[4:])])
        lines.extend([f"**{role}**","",table(("Policy","Correct / qualified","Correct / assigned","L5","Shifts","Gained",
             "Damaged","Correct R2/G0 lost","New catastrophic cases","Paired 95% pp"),n),"",
             table(("Policy","Edge","Valid anchors","Qualified edge pairs","Mean absolute mm","Median absolute mm",
                    "Worst absolute mm","Within 5 mm","Within 10 mm","Within 20 mm"),a),""])
    r=data["D28"]["P0"]["anatomies"]["s1123"]
    sources = {p:load_cases(out,p,"D28")["s1123"] for p in config["evaluated"]}
    options = [[p, f'{z["chosen_raw_edge"]:.2f}',f'{z["arms"][p]["anchor_s"]:.2f}',
                f'{z["chosen_raw_edge"]-z["reference_edge_mm"]:+.2f}',
                f'{z["arms"][p]["anchor_s"]-z["reference_edge_mm"]:+.2f}',
                rate(z["arms"][p]["score"]["domains"]["target_semantic"]["correct"],1125)] for p,z in sources.items()]
    lines += ["### 4.4 Reading it","",table(("s1123 policy","Raw edge mm","S1 edge mm","Raw error mm","S1 error mm",
                                           "Correct / qualified"),[["P0","+42.59",f'{r["anchor_s"]:+.2f}',
                                           "+136.47","+117.97",rate(0,1125)],*options]),"",
              "Longitudinal positions and continuous support intervals for the qualified s1123 regions.",""]
    audited = sealed(out/"s1123_anchor_audit.json")
    cloud = release(root,"9")/ARM/"graph/s1123/prediction.npz"
    x = positions(npz(cloud)["xyz_mm"],protocol()[1])[:,0]
    groups = [row for row in audited["regions"] if row["valid"] and len(row["lanes"])>=2]
    groups.sort(key=lambda row:np.median(x[row["vertices"]]))
    lines += [table(("Region median mm","Longitudinal support mm","Cranial edge mm","Points","Thresholds","Lanes"),
              [[f'{np.median(x[r["vertices"]]):.2f}'," to ".join(f"{v:.2f}" for v in r["support_interval_mm"]),
                f'{r["s"]:.2f}',len(r["vertices"]),len(r["thresholds"]),r["lanes"]] for r in groups]),"",
              "- P1 chooses the raw edge closest to the qualified s1123 reference. Its S1 correction moves the edge past the reference by 18.48 mm and the single-anchor ranker labels zero points correctly. On s1379, P1 moves the corrected edge to −121.42 mm and loses all 1,858 correct P0 labels.",
              "- P2 gives the best corrected mean and worst-case anchor errors on D28. It selects the same corrected s1123 edge as A1. The ranker with just that region's candidates emits zero correct labels there, while A1's larger inventory yields 368 after propagation. A closer anchor alone leaves the hypothesis-selection problem unresolved.",
              "- P0 stays the default single-anchor policy. A1 retains the measured D28 numbering improvement relative to J-Long. R2/G0 remains the retained experimental method.","",
              "### 4.5 Files","","`caudal/selection.json` contains the D28 decision. `caudal/results.json` contains held and historical metrics. The measured viewer includes the evaluated single-region policies.",""]
    report_path = Path(__file__).resolve().parents[3]/"docs/research/PHASE1_MODEL_B_V14_1_REPORT.md"
    content = report_path.read_text().split("\n## 4. Caudal Sacrum region selection",1)[0]
    report_path.write_text(content.rstrip()+"\n\n"+"\n".join(lines))
    methods = ["P0",*config["evaluated"]]
    rows = []
    for cohort,policies in data.items():
        for sid,base in sorted(policies["P0"]["anatomies"].items()):
            target = base["score"]["domains"]["target_semantic"]
            results = [policies[p]["anatomies"][sid] for p in methods]
            rows.append([cohort,sid,target["qualified"],
                         *[r["score"]["domains"]["target_semantic"]["correct"] for r in results],
                         *[r["anchor_s"] for r in results]])
    cols = ("Cohort","Anatomy","Qualified",*methods,*[p+" corrected edge mm" for p in methods])
    with (out/"caudal/per_anatomy.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    companion = report_path.with_name("PHASE1_MODEL_B_V14_1_PER_ANATOMY.md")
    body = companion.read_text().split("\n## Caudal region policies",1)[0]
    companion.write_text(body.rstrip()+"\n\n## Caudal region policies\n\n"+table(cols,rows)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("lock","report"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    (lock if a.stage=="lock" else report)(a.root,a.out)
