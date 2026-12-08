"""Write compact paired results from the sealed graph and numbering receipts."""

import argparse
import csv
from pathlib import Path

import numpy as np

from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets, summary
from workflows.multi_anatomy.stage1_landmark_v138_graph import ARM, DIAGNOSTIC, cohorts
from workflows.multi_anatomy.stage1_landmark_v138_run import archived_actor, release


PARTS=("TP","SAP","SP")
CLUSTER_ARMS=("J0","R2","JH",ARM)
FIELDS=("matched_50","matched_75","reference","fragmented","duplicate_pure_predictions","unsupported")


def table(headers, rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [headers,["---"]*len(headers),*rows])


def rate(n,d):
    return f"{n:,}/{d:,} ({n/d:.1%})" if d else "—"


def cluster_row(record, arm, parts=PARTS):
    c=record["clustering"][arm]
    values={k:sum(c["groups"][part][k] for part in parts) for k in FIELDS}
    if parts==PARTS:
        values.update({"same_part_merges":sum(x["same_predicted_part_merge"] for x in c["merge_types"]),
                       "cross_semantic_merges":sum(x["cross_semantic"] for x in c["merge_types"])})
    return values


def compile_tables(root,out):
    _,inv,roles=cohorts(root)
    methods=sealed(out/"historical_lock.json")["methods"]
    graph={sid:sealed(out/"graph"/sid/"evaluation.json") for ids in roles.values() for sid in ids}
    proof={sid:sealed(out/"graph"/sid/"actor.json") for sid in graph}
    if len(graph)!=44 or sum(r["exact_R2_replay"] is True for r in proof.values())!=1:
        raise ValueError("Original R2 replay or measured factorial cohort incomplete")
    results={}
    graph_lines=[]
    number_lines=[]
    cases=[]
    diagnostics={}
    affinity=[]
    for sid in DIAGNOSTIC:
        row=graph[sid]["affinity"]
        affinity.append([sid,*[str(round(row[a][feature][1],4)) for feature in
                               ("embedding_distance","mean_cluster_embedding_residual","affinity")
                               for a in ("J0","JH")]])
    for role,ids in roles.items():
        graph_lines.append(f"**{role}**\n")
        clustering={}
        for a in CLUSTER_ARMS:
            total={k:sum(cluster_row(graph[s],a)[k] for s in ids) for k in (*FIELDS,"same_part_merges","cross_semantic_merges")}
            parts={p:{k:sum(cluster_row(graph[s],a,(p,))[k] for s in ids) for k in FIELDS} for p in PARTS}
            semantic=[sum(graph[s]["semantic"][a]["four_class"]["classes"][str(j)][k]
                          for j in range(3) for s in ids) for k in ("correct","true")]
            clustering[a]={**total,"parts":parts,"perfect":sum(graph[s]["perfect"][a] for s in ids),
                           "semantic":semantic}
        graph_lines.extend([table(("Representation","Strict · 75%","TP strict · 75%","SAP strict · 75%",
                "SP strict · 75%","Fragmented","Duplicates","Same-part merges","Cross-semantic merges",
                "Unsupported","TP/SAP/SP semantic recall","Perfect Oracle points"),
                [[a,*(f'{x["matched_50"]}/{x["reference"]} · {x["matched_75"]}/{x["reference"]}'
                  for x in (r,*r["parts"].values())),r["fragmented"],r["duplicate_pure_predictions"],
                  r["same_part_merges"],r["cross_semantic_merges"],r["unsupported"],rate(*r["semantic"]),r["perfect"]]
                  for a,r in clustering.items()]),""])
        structure={k:sum(len(graph[s]["transition"][k]) for s in ids)
                   for k in ("g0_matched_preserved","g0_matched_damaged","new_strict_recoveries")}
        semantic_delta={k:sum(graph[s]["semantic_transition"][k] for s in ids)
                        for k in ("preserved","damaged","gained")}
        nvalid=sum(graph[s]["anchor"]["valid"] for s in ids)
        graph_lines.extend([f"JH-R2 preserves {structure['g0_matched_preserved']} strict JH matches, loses "
                            f"{structure['g0_matched_damaged']} and adds {structure['new_strict_recoveries']}. "
                            f"It preserves {semantic_delta['preserved']:,} correctly classified measured points, "
                            f"damages {semantic_delta['damaged']} and corrects {semantic_delta['gained']}. "
                            f"Measured JH and JH-R2 Sacrum anchors are identical in all {len(ids)} cases with "
                            f"{nvalid} valid anchors.",""])
        source_paths=[(out/f"fold-{i}",f"fold-{i}") for i in range(4)] if role=="D28" else [
                    (out/"historical"/role,f"locked/{role}")]
        numbers={}
        ranking={}
        archived={}
        for base,key in source_paths:
            old=sealed(release(root,"6b")/key/"evaluation.json")["cases"]
            s2=sealed(release(root,"5a")/key/"evaluation.json")["cases"] if role=="D28" else None
            for a in ("JH","R2"):
                name=f"{a}/G0"
                numbers.setdefault(name,{}).update({s:v[a]["scores"]["E0"] for s,v in old.items()})
                ranking.setdefault(name,{}).update({s:{"pool":v[a]["pools"]["old"]["raw_best"],
                    "propagated_pool":v[a]["pools"]["old"]["propagated_best"],
                    "raw_top":v[a]["audit"]["ranking"]["E0"]["raw_correct"]}
                    for s,v in old.items()})
                if s2 is not None:
                    name=f"{a}/S2"
                    numbers.setdefault(name,{}).update({s:v[a]["scores"]["S2"] for s,v in s2.items()})
                    ranking.setdefault(name,{}).update({s:{"pool":v[a]["domain_analysis"]["0"]["pool_best"],
                        "raw_top":v[a]["domain_analysis"]["0"]["ranking"]["S2"]["raw_correct"]}
                        for s,v in s2.items()})
            for m in methods:
                evaluated=sealed(base/m/"evaluation.json")["cases"]
                name=f"{ARM}/{m}"
                numbers.setdefault(name,{}).update({s:v["score"] for s,v in evaluated.items()})
                ranking.setdefault(name,{}).update(evaluated)
            for sid in old.keys()&set(DIAGNOSTIC):
                archived[sid]=archived_actor(release(root,"6b")/key,sid)
        processed={}
        for name,by_case in numbers.items():
            if set(by_case)!=set(ids):
                raise ValueError("Unexpected numbered anatomy set")
            values=summary(by_case)
            rng=ranking[name]
            comparisons=("R2/G0","JH/G0")
            if name.endswith("/S2") and "JH/S2" in numbers:
                comparisons+=("R2/S2","JH/S2")
            paired={a:paired_targets(by_case,numbers[a],draws=10000,seed=6138)["target_overall"]
                    for a in comparisons if name.startswith(ARM)}
            xfer={a:{field:sum(r["transitions"][a][field] for r in rng.values()) for field in ("preserved","damaged","gained")}
                  for a in ("R2","JH")} if name.startswith(ARM) else {}
            processed[name]={"metrics":values,"pool":sum(r["pool"] for r in rng.values()),
                  "post_pool":sum(r["propagated_pool"] for r in rng.values()) if
                  all("propagated_pool" in r for r in rng.values()) else None,
                  "raw_top":sum(r["raw_top"] for r in rng.values()),"paired":paired,"transitions":xfer}
        number_lines.extend([f"**{role}**","",
             table(("Method","Correct / target","Correct / assigned","Correct part and level","Strict · 75%",
                    "L5","Shifts","Worst · median","Raw selected · pool · propagated pool","Perfect"),
               [number_row(name,r) for name,r in processed.items()]),""])
        for name,r in processed.items():
            for a,v in r["paired"].items():
                lo,hi=v["micro_95_interval"]
                d=v["micro_difference"]
                number_lines.append(f"- {name} minus {a} is {d*100:+.2f} percentage points, paired anatomy "
                                    f"bootstrap 95% interval {lo*100:+.2f} to {hi*100:+.2f}.")
            for a,v in r["transitions"].items():
                number_lines.append(f"- {name} against {a}/G0 preserves {v['preserved']:,}, damages "
                                    f"{v['damaged']:,} and gains {v['gained']:,} correct labels.")
        number_lines.append("")
        for sid in sorted(ids):
            c=[cluster_row(graph[sid],a) for a in CLUSTER_ARMS]
            q=numbers["R2/G0"][sid]["domains"]["target_semantic"]["qualified"]
            names=["R2/G0","JH/G0",*(f"{ARM}/{m}" for m in methods)]
            ns=[numbers[n][sid]["domains"]["target_semantic"]["correct"] for n in names]
            cases.append([role,sid,q,*[f"{v['matched_50']} · {v['matched_75']}/{v['reference']}" for v in c],*ns])
            if sid in DIAGNOSTIC:
                diagnostics[sid]={"cohort":role,"strict":{a:v["matched_50"] for a,v in zip(CLUSTER_ARMS,c,strict=True)},
                    "perfect":graph[sid]["perfect"],"numbering":dict(zip(names,ns,strict=True)),"qualified":q,
                    "anchor":{a:archived[sid][a]["rules"]["E0"]["anchor"] for a in ("JH","R2")},
                    "new":{m:ranking[f"{ARM}/{m}"][sid] for m in methods}}
        results[role]={"clustering":clustering,"semantic_transition":semantic_delta,"structure_transition":structure,
                       "numbering":processed,"valid_anchors":nvalid}
    receipt(out/"results.json",{"cohorts":results,"diagnostics":diagnostics,
                       "max_archived_JH_probability_delta":max(r["source_probability_max_delta"] for r in proof.values())})
    names=("Cohort","Anatomy","Qualified points",*[f"{a} strict · 75%" for a in CLUSTER_ARMS],
           "R2/G0","JH/G0",*[f"{ARM}/{m}" for m in methods])
    with (out/"per_anatomy.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(names)
        writer.writerows(cases)
    return {
        "clustering":"\n".join(graph_lines),
        "numbering":"\n".join(number_lines),
        "cases":table(names,cases),
        "affinity":table(("Anatomy","Embedding J0","Embedding JH","Embedding residual J0",
                          "Embedding residual JH","Affinity J0","Affinity JH"),affinity)
    }


def number_row(name,r):
    m=r["metrics"]
    d=m["domains"]["target_semantic"]
    j=m["domains"]["complete_identity"]
    s=m["structures"]
    eng=m["engineering"]["rates"]
    return [name,rate(d["correct"],d["qualified"]),rate(d["correct"],d["assigned"]),
            rate(j["part_level_correct"],j["qualified"]),
            f'{s["numbered_50"]}/{s["qualified"]} · {s["numbered_75"]}/{s["qualified"]}',
            rate(eng["l5_start_accuracy"]["numerator"],eng["l5_start_accuracy"]["denominator"]),
            rate(eng["global_shift_rate"]["numerator"],eng["global_shift_rate"]["denominator"]),
            f'{m["reliability"]["min"]:.1%} · {m["reliability"]["median"]:.1%}',
            f'{r["raw_top"]:,} · {r["pool"]:,} · '+(f'{r["post_pool"]:,}' if r["post_pool"] is not None else "—"),
            f'{m["oracle_conditioned"]["oracle_correct"]:,}']


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    for name,block in compile_tables(a.root,a.out).items():
        (a.out/f"{name}.md").write_text(block.rstrip()+"\n")
