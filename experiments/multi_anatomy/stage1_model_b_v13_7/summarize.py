"""Write the cohort, per-anatomy and edit accounting tables from sealed results."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v136_run import archive_actor
from workflows.multi_anatomy.stage1_landmark_v137_run import (
    ARMS, CASES, actor_summaries, compare, select_oracle, settings,
)


def table(headers,rows):
    lines=[headers,["---"]*len(headers),*rows]
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in lines)


def rate(n,d):
    return f"{n:,}/{d:,} ({n/d:.1%})" if d else "—"


def gather(out,sources):
    data={}
    for folder in sources:
        data.update(sealed(out/folder/"evaluation.json")["cases"])
    return data


def exact_oracle_transitions(path, target, before, labels):
    with np.load(path,allow_pickle=False) as data:
        base=data["L0"]
        owner=data["owner"]
        q=data["qualified_target"]
        ids=data["vertex_index"]
        memberships=data["membership"]
        new=np.zeros_like(base)
        for k,l in labels.items():
            new[memberships==int(k)]=l
        if not np.array_equal(base,np.array([before.get(str(i),0) for i in memberships])):
            raise ValueError("Oracle baseline differs from emitted exact original-index map")
        changed=new!=base
        c0=q & (owner==base)
        c1=q & (owner==new)
        at_level={str(l):{"preserved":int(np.sum(c0 & c1 & (owner==l))),
                         "damage":int(np.sum(c0 & ~c1 & (owner==l))),
                         "new_correct":int(np.sum(~c0 & c1 & (owner==l)))}
                  for l in range(1,6)}
        target.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target,vertex_index=ids,L0=base,repaired=new,changed_vertex_index=ids[changed],
                           qualified_target=q,exact_correct_before=c0,exact_correct_after=c1)
    return at_level


def analyze(out,doc,companion):
    selection=sealed(out/"selection.json")
    g=sealed(out/"gate.json")
    cfg=settings()
    prefix="trained-" if selection["models"] else ""
    suffix="-trained" if selection["models"] else ""
    groups={"D28":[f"{prefix}fold-{i}" for i in range(4)],
            **{role:[f"historical/{role}{suffix}"] for role in ("calibration","retrospective")}}
    write=["## 4. Numerical tables",""]
    per=["# Phase 1 Model B V13.7 per-anatomy results","",
         "Counts are correct qualified target points. Historical JH uses the imported V13.6-B diagnostic ensemble.",""]
    aggregate_rows={}
    diagnostics={}
    csv_rows=[]
    for group,paths in groups.items():
        cases=gather(out,paths)
        aggregate_rows[group]={}
        diagnostics[group]={}
        for a in ARMS:
            records={sid:row[a] for sid,row in cases.items()}
            actors=actor_summaries(cases,a)
            ceilings={k:compare(cases,a,k,cfg) for k in ("raw","emitted")}
            aggregate_rows[group][a]={"actors":actors,"oracle":ceilings}
            q=sum(r["scores"]["L0"]["domains"]["target_semantic"]["qualified"] for r in records.values())
            p=sum(r["oracle"]["oracle_correct"] for r in records.values())
            b=[r["scores"]["L0"]["domains"]["target_semantic"] for r in records.values()]
            write.extend([f"### {group} {a}","",
                          f"Original cohort {len(records)} anatomies, {q:,} qualified target points. Perfect Oracle {rate(p,q)}.",""])
            rows=[]
            for k,r in actors.items():
                s=r["summary"]
                d=s["domains"]["target_semantic"]
                f=s["structures"]
                qual=s["engineering"]["rates"]
                rel=s["reliability"]
                nd=r["transitions"]
                interval=r["paired"]["target_overall"]["micro_95_interval"]
                rows.append([k,rate(d["correct"],d["qualified"]),rate(d["correct"],d["assigned"]),
                             rate(d["assigned"],d["qualified"]),rate(s["oracle_conditioned"]["correct_in_oracle"],
                                                                   s["oracle_conditioned"]["oracle_correct"]),
                             f'{f["numbered_50"]}/{f["qualified"]} · {f["numbered_75"]}/{f["qualified"]}',
                             rate(*(qual["l5_start_accuracy"][n] for n in ("numerator","denominator"))),
                             rate(*(qual["global_shift_rate"][n] for n in ("numerator","denominator"))),
                             f'{d["overall_accuracy_anatomy_macro"]:.1%}',
                             f'{rel["min"]:.1%} · {rel["median"]:.1%}',
                             f'{rel["below_20"]} · {rel["below_50"]} · {rel["below_80"]} · {rel["complete_abstention"]}',
                             f'{s["exact_observed_chain"]}/{s["anatomies"]}',r["guard"],s["engineering"]["pass"],
                             " to ".join(f"{x*100:+.1f}" for x in interval)])
            write.extend([table(("Arm","Correct / target","Correct / assigned","Coverage","Oracle-conditioned",
                                 "Strict · 75%","L5","Systematic shifts","Macro","Worst · median",
                                 "Below 20% · 50% · 80% · blank","Exact chain","Preservation","Engineering",
                                 "Paired difference 95% (pp)"),rows),""])
            rows=[]
            for stage in ("raw","emitted"):
                c=ceilings[stage]
                for kind,v in c["methods"].items():
                    if kind=="double" and not selection["double"]:
                        continue
                    stats=[r["stages"][stage] for r in records.values()]
                    attempts=sum(len(r["options"][kind])-1 for r in stats)
                    d=v["unrestricted"]
                    e=v["constrained"]
                    rows.append([stage,kind,attempts,d["correct"],d["damage"],e["correct"],e["damage"],
                                 c["damage_budget"],len(e["improved_anatomies"])])
            write.extend([table(("Stage","Pool","Different measured maps","Unrestricted correct","Damage",
                                 "Constrained correct","Damage","Budget","Anatomies improved over whole"),rows),""])
            rows=[]
            for m,v in actors.items():
                if m=="L0": continue
                transitions=v["transitions"]
                count=v["accepted"]
                lengths=v["interval_lengths"]
                extra=[]
                for sid,x in records.items():
                    bounds=x["accepted"][m]
                    if not bounds: continue
                    res=x["preservation"][m]
                    extra.append(res)
                gain=sum(x["counts"]["incorrect"]["correct"]+x["counts"]["unassigned"]["correct"] for x in extra)
                rescued=sum(x["counts"]["unassigned"]["correct"] for x in extra)
                rows.append([m,count,len(records)-count,rate(v["beneficial"],count),gain,
                             transitions.get("previously_correct_damaged",0),transitions.get("newly_introduced_errors",0),
                             rescued,f"{sum(lengths)/len(lengths):.2f}" if lengths else "—",
                             ceilings["emitted"]["methods"]["single"]["unrestricted"]["correct"]-
                             v["summary"]["domains"]["target_semantic"]["correct"]])
            write.extend([table(("Arm","Accepted anatomies","No repair","Beneficial among accepted","Newly correct",
                                 "Correct damaged","New errors","Unassigned recovered","Mean interval width",
                                 "Gap to single Oracle"),rows),""])
            for stage in ("raw","emitted"):
                rejected=Counter()
                for r in records.values():
                    rejected.update(r["stages"][stage]["rejected"])
                write.extend([f"{stage.title()} proposal dispositions",
                              table(("Reason","Count"),sorted(rejected.items())),""])
            dev={}
            for pth in paths:
                src=out/pth
                for sid in sealed(src/"configuration.json")["anatomies"]:
                    if sid not in CASES: continue
                    d=archive_actor(src,sid)[a]
                    opts=records[sid]["stages"]["emitted"]["options"]
                    entry={}
                    for k in ("single","width_three","double"):
                        best=max(opts[k],key=lambda r:(r["correct"],-r["damage"],r["id"]=="no-op"))
                        chosen=d["stages"]["emitted"][k][best["id"]] if best["id"]!="no-op" else None
                        entry[k]={"utility":best,"proposal":chosen}
                        if a=="R2" and group=="retrospective" and sid in ("s1233","s1372"):
                            base=d["stages"]["emitted"]["base"]
                            diagnostic=out/"diagnostics"/sid/f"{k}_oracle_transitions.npz"
                            entry[k]["by_level"]=exact_oracle_transitions(src/"evaluator"/sid/f"{a}_transitions.npz",
                                                       diagnostic,base,chosen["labels"] if chosen else base)
                    entry["actor"]=d["selected"]
                    entry["baseline"]=d["stages"]["emitted"]["base"]
                    entry["anchor_admissions"]=records[sid]["anchor_admissions"]
                    dev[sid]=entry
            diagnostics[group][a]=dev
            rows=[]
            for sid,e in sorted(records.items()):
                scores=e["scores"]
                n=scores["L0"]["domains"]["target_semantic"]["qualified"]
                s=e["stages"]["emitted"]["options"]
                d=[scores[m]["domains"]["target_semantic"]["correct"] if m in scores else "—"
                   for m in ("L0","L1","L2","L3","L4")]
                pools=[max(r["correct"] for r in s[k]) for k in ("whole","restricted","single","width_three","double")]
                row=[sid,n,*d,*pools,e["oracle"]["oracle_correct"]]
                rows.append(row)
                csv_rows.append([group,a,*row])
            heads=("Anatomy","Qualified","L0","L1","L2","L3","L4","Whole + G0","Restricted","Single","Width 3 only",
                   "Two edits only","Perfect")
            per.extend([f"## {group} {a}","",table(heads,rows),""])
            if group=="D28":
                baseline_correct=sum(r["correct"] for r in b)
                front=[]
                for frac in (0.,.001,.0025,.005,.01):
                    cap=int(frac*baseline_correct)
                    ss={sid:r["stages"]["emitted"]["options"] for sid,r in records.items()}
                    for k in ("whole","restricted","single","double"):
                        value=select_oracle({sid:op[k]+(op["single"][1:] if k=="double" else [])
                                             for sid,op in ss.items()},cap)
                        front.append((f"{frac:.2%}",cap,k,value["correct"],value["damage"]))
                write.extend([table(("Damage limit","Point budget","Oracle","Correct","Damage"),front),""])
    details=[]
    for group,ab in diagnostics.items():
        for sid,r in sorted(ab["R2"].items()):
            values=[]
            for k in ("single","width_three","double"):
                p=r[k]["proposal"]
                values.append((" + ".join(f"L{l}–L{h}" for l,h in p["intervals"]) if p else "No repair")+
                              f' · {r[k]["utility"]["correct"]} correct · {r[k]["utility"]["damage"]} damage')
            details.append([group,sid,*values])
    per.extend(["## R2 diagnostic repair intervals","",
                table(("Cohort","Anatomy","Single","Width 3 only","Two edits only"),details),""])
    doc.write_text("\n".join(write).rstrip()+"\n")
    companion.write_text("\n".join(per).rstrip()+"\n")
    from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
    receipt(out/"summary.json",{"cohorts":aggregate_rows,"diagnostics":diagnostics,
                               "selection":selection["selection"],"gate":g["decisions"]})
    with (out/"per_anatomy.csv").open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(("cohort","representation",*heads))
        w.writerows(csv_rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("out","tables","companion"):
        parser.add_argument(n,type=Path)
    args=parser.parse_args()
    analyze(args.out,args.tables,args.companion)
