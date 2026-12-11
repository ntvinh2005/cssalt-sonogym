"""Export the fixed-inventory oracle and actor results for offline review."""

import argparse
from collections import Counter
from pathlib import Path
import json
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib.pyplot as plt
import numpy as np

from experiments.multi_anatomy.stage1_model_b_v16_2.review import COHORTS, VIEW, emit_js, payload
from experiments.multi_anatomy.stage1_model_b_v16_3.review import table
from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v151 import STAGES
from workflows.multi_anatomy.stage1_landmark_v164_actor import P0,P1A,P1B,P2,V163
from workflows.multi_anatomy.stage1_landmark_v164_evaluate import INVENTORIES,cohort_actor,views
from workflows.multi_anatomy.stage1_landmark_v164_oracle import budget
from workflows.multi_anatomy.stage1_transition_v155 import source_case

HERE=Path("experiments/multi_anatomy/stage1_model_b_v16_4")
REPORT=Path("docs/research")


def outcome(c,base):
    if c["net"]>0:
        return "beneficial low-damage" if c["damaged"]<=budget(base,100) else "beneficial high-damage"
    return "harmful" if c["net"]<0 else "neutral"


def verdict(c,policy,dec,conservative):
    if c["identity"]==dec["id"]:
        return dec["why"]
    if policy==P2:
        return conservative.get("reason","unavailable")
    if policy==P1B and c["rank"]==1:
        return dec["why"]
    return "lower S2 rank" if c["rank"] not in (None,1) else "exact A1 fallback option"


def export(root,out):
    cfg=sealed(out/"protocol.json")
    gate=sealed(out/"oracle_gate.json")
    decision=sealed(out/"development.json")
    inventory,utilities,acceptance,per,cohort,front,full,provenance=([] for _ in range(8))
    snapshots={r:sealed(out/"oracle"/f"{r}.json") for r in COHORTS}
    cases={}
    all_actor={}
    viewer=root/V163/"review"/"viewer"
    dest=out/"review"/"viewer"
    data_dir=dest/"cases"
    data_dir.mkdir(parents=True,exist_ok=True)
    for p in ("catalog.js","viewer.js","graph-review.js","constrained-review.js"):
        shutil.copyfile(viewer/p,dest/p)
    html=(viewer/"index.html").read_text().replace("V16.3 graph review","V16.4 candidate review")
    html=html.replace('<script defer src="constrained-review.js"></script>',
                '<script defer src="constrained-review.js"></script>\n<script defer src="candidate-review.js"></script>')
    (dest/"index.html").write_text(html)
    shutil.copyfile(HERE/"candidate-review.js",dest/"candidate-review.js")
    for stage in STAGES:
        folder=out/"inventory"/stage
        inv_lock=sealed(folder/"seal.json")
        staged=sealed(out/"candidate_evaluator"/f"{stage}.json")
        act_dir=out/"actor"/stage
        act_lock=sealed(act_dir/"seal.json") if gate["go"] else None
        scored=sealed(out/"evaluation"/f"{stage}.json") if gate["go"] else {}
        all_actor.update(scored)
        for sid,val in staged.items():
            cases[sid]=val
            inv=source_case(folder,sid,inv_lock)
            pred=source_case(act_dir,sid,act_lock) if act_lock else {"arms":{},"candidates":inv["candidates"],"p2":{}}
            score_rows={c["identity"]:c for c in val["candidates"]}
            measured=pred["candidates"]
            actor=payload(viewer/"cases"/f"{sid}-actor.js","SONO_ACTOR")
            eval_data=payload(viewer/"cases"/f"{sid}-evaluator.js","SONO_EVALUATOR")
            membership=np.asarray(actor["membership"])
            old=root/V163/"evaluated_maps"/f"{sid}.npz"
            v163=sealed(root/V163/"evaluation"/f"{stage}.json")[sid]
            check(old,v163["map_sha256"])
            old=npz(old)
            for arr,key in ((actor["vertex"],"vertex_index"),(membership,"membership"),(actor["level"],"V163-H0")):
                np.testing.assert_array_equal(arr,old[key])
            meta={"anatomy":sid,"cohort":val["cohort"],"fold":stage,"h3_available":val["h3_available"]}
            oracle=snapshots[val["cohort"]]["choices"]["A1+H2+H3"]
            options={name:v[sid] for name,v in oracle.items()}
            for group in INVENTORIES:
                present=views(val,group)
                raw=[v for c in present for k,v in c["raw_correct"].items() if k in INVENTORIES[group] and v is not None]
                per.append({**meta,"arm":group,"qualified":val["qualified"],"correct":max(c["correct"] for c in present),
                    "actual":False,"distinct":len(present),"raw_ceiling":max(raw,default=0),
                    "zero_damage":max(c["correct"] for c in present if c["damaged"]==0 and not c["catastrophic"]),
                    "top3":max(c["correct"] for c in views(val,group,3)),
                    "top5":max(c["correct"] for c in views(val,group,5)),
                    "beneficial":sum(c["net"]>0 for c in present),
                    "oracle_99_identity":snapshots[val["cohort"]]["choices"][group]["100"][sid]})
            for s in measured:
                i=s["identity"]
                v=score_rows[i]
                lead={**meta,"identity":i,"point_sha256":s["point_sha256"]}
                inventory.append({**lead,"sources":"+".join(v["families"]),"rank":s.get("rank"),"s2":s.get("score"),
                    **{k:s[k] for k in ("changed","reassigned","removed","filled","relabeled","affected_clusters")},
                    "solver_provenance":json.dumps([p["solver"] for p in s["provenance"] if p.get("solver") is not None])})
                provenance.append({**lead,"sources":s["provenance"],"eligibility":"sealed measured map"})
                utilities.append({**lead,**{k:w for k,w in v.items() if k not in ("identity",)},
                    "outcome":outcome(v,val["base"]),"oracle_99":options["100"]==i})
                for arm,d in pred["arms"].items():
                    if arm==P0:
                        continue
                    c=pred["p2"].get(str(i),{}) if arm==P2 else {}
                    acceptance.append({**lead,"arm":arm,"selected":d["id"]==i,"outcome":outcome(v,val["base"]),
                       "reason":verdict(s|{"rank":s.get("rank")},arm,d,c),
                       "risk_adjusted_score":c.get("score"),"damage_upper_bound_measured":c.get("damage_upper_bound_measured"),
                       "gained":v["gained"],"damaged":v["damaged"]})
            maps={}
            if scored:
                ev=scored[sid]
                mp=out/"evaluated_maps"/f"{sid}.npz"
                check(mp,ev["array_sha256"])
                ar=npz(mp)
                np.testing.assert_array_equal(ar["vertex_index"],old["vertex_index"])
                maps={a:ar[a] for a in ev["arms"]}
                for arm,x in ev["arms"].items():
                    s=x["score"]
                    t=s["domains"]["target_semantic"]
                    per.append({**meta,"arm":arm,"actual":True,**{k:t[k] for k in ("qualified","correct","assigned","part_level_correct")},
                        "strict":s["numbered_50"],"high":s["numbered_75"],"L5_eligible":s["five_observed"],
                        "L5_correct":s["L5_first_correct"],"systematic_shift":s["target_shift"]["shift"],
                        "reason":x["disposition"],"identity":x["identity"],"regret":x["regret"],
                        **{f"{b}_{k}":x[b][k] for b in ("A1","R2") for k in ("gained","damaged","preserved")}})
            top=sorted(measured,key=lambda c:(c.get("rank",0),c["identity"]))
            actor["v164"]={"maps":maps,"candidates":top,"decisions":{a:{k:v for k,v in d.items() if k!="numbering"}
                for a,d in pred["arms"].items()},"p2":pred["p2"],"h3_available":val["h3_available"],"retained":decision["selected"]}
            eval_data["v164"]={"utilities":score_rows,"oracle":options,"reference_levels":np.where(
                old["qualified"],old["reference_owner"],0)}
            emit_js(data_dir/f"{sid}-actor.js","SONO_ACTOR",actor)
            emit_js(data_dir/f"{sid}-evaluator.js","SONO_EVALUATOR",eval_data)
    assert len(cases)==44
    numbers={}
    for role,bundle in snapshots.items():
        summary=bundle["summary"]
        for inv,vals in summary["lines"].items():
            front.extend({"cohort":role,"inventory":inv,"budget_basis_points":bp,**row}
                         for bp,row in vals.items())
            full.extend({"cohort":role,"inventory":inv,**row} for row in bundle["frontier"][inv])
        select={s:r for s,r in all_actor.items() if r["cohort"]==role}
        numbers[role]=cohort_actor(select,cfg) if select else {}
        for arm,row in numbers[role].items():
            t=row["metrics"]["domains"]["target_semantic"]
            cohort.append({"cohort":role,"arm":arm,**{k:t[k] for k in ("correct","qualified","assigned","part_level_correct",
                "overall_accuracy_anatomy_macro")},"micro_accuracy":t["correct"]/t["qualified"],
                "assigned_only":t["correct"]/t["assigned"] if t["assigned"] else None,
                "coverage":t["assigned"]/t["qualified"],"worst":row["metrics"]["reliability"]["min"],
                "median":row["metrics"]["reliability"]["median"],
                "strict":row["metrics"]["structures"]["numbered_50"],"high":row["metrics"]["structures"]["numbered_75"],
                **{f"{n}_{k}":v for n,p in (("A1",row["A1"]),("R2",row["R2"])) for k,v in p.items()},
                "net":row["net"],"regret":row["regret"],"new_catastrophic":row["new_catastrophic"],
                "accepted":row["accepted"],"engineering":row["engineering"]["pass"],
                **{f"{k}_{p}":v for k,r in row["engineering"]["rates"].items()
                   for p,v in r.items() if p in ("numerator","denominator")},
                "paired_micro_95":row["paired"]["micro_95_interval"]})
    for name,rows in (("candidate_inventory",inventory),("candidate_gain_damage",utilities),("acceptance",acceptance),
                      ("per_anatomy",per),("per_cohort",cohort),("oracle_frontier",front),("oracle_full_frontier",full)):
        table(out/f"{name}.csv",rows)
    receipt(out/"candidate_provenance.json",provenance)
    receipt(out/"cohort_metrics.json",numbers)
    receipt(out/"selector_calibration.json",{"P2":"no fitted estimates or calibration",
                                            "P3":"ineligible under split isolation"})
    plots(out,snapshots,cases,all_actor,acceptance)
    print("Exported 44 aligned cases, candidate provenance, evaluator frontiers and actor comparisons",flush=True)


def plots(out,snapshots,cases,actors,acceptance):
    folder=out/"review"/"figures"
    folder.mkdir(parents=True,exist_ok=True)

    def save(fig,name):
        fig.tight_layout()
        fig.savefig(folder/f"{name}.png",dpi=145)
        plt.close(fig)

    d28=snapshots["D28"]["summary"]
    fig,ax=plt.subplots(figsize=(8,4.5))
    for inv,table in snapshots["D28"]["frontier"].items():
        ext={}
        for r in table:
            ext[r["damaged"]]=max(ext.get(r["damaged"],0),r["net"])
        points=sorted(ext.items())
        ax.step([100*d/d28["baseline"] for d,_ in points],
            [100*(d28["baseline"]+g)/d28["qualified"] for _,g in points],where="post",label=inv)
    for arm,mark in ((P0,"o"),(P1A,"^"),(P1B,"s"),(P2,"X")):
        actual=[r["arms"][arm]["A1"] for r in actors.values() if r["cohort"]=="D28"]
        if actual:
            x=100*sum(r["damaged"] for r in actual)/d28["baseline"]
            y=100*sum(r["correct"] for r in actual)/d28["qualified"]
            ax.scatter(x,y,marker=mark,s=40,label=arm+" measured")
    ax.axvline(1,color="black",linestyle="--",label="1% damage limit")
    ax.axhline(95,color="gray",linestyle=":",label="95% accuracy target")
    ax.set(xlabel="A1-correct labels damaged (%)",ylabel="Qualified-point accuracy (%)",
           title="D28 preservation frontier · oracle lines and measured policy points")
    ax.legend()
    save(fig,"preservation_frontier")
    fig,ax=plt.subplots(figsize=(8,4))
    x=np.arange(3)
    for k,key in enumerate(("0","100","unconstrained")):
        ys=[d28["lines"][i][key]["net"] for i in INVENTORIES]
        ax.bar(x+(k-1)*.23,ys,.23,label={"0":"Zero damage","100":"1% damage","unconstrained":"Unconstrained"}[key])
    ax.set(xticks=x,xticklabels=list(INVENTORIES),ylabel="Additional correct points over A1",title="D28 candidate contribution")
    ax.legend()
    save(fig,"candidate_contribution")
    if actors:
        fig,ax=plt.subplots(figsize=(12,5))
        ids=sorted(cases,key=lambda s:(COHORTS.index(cases[s]["cohort"]),s))
        x=np.arange(len(ids))
        for arm,marker in ((P0,"o"),(P2,"x")):
            ax.scatter(x,[100*actors[s]["arms"][arm]["A1"]["correct"]/cases[s]["qualified"] for s in ids],
                       s=18,marker=marker,label=arm)
        ax.scatter(x,[100*max(c["correct"] for c in cases[s]["candidates"])/cases[s]["qualified"] for s in ids],
                   s=19,facecolors="none",edgecolors="green",label="evaluator-only actor-pool ceiling")
        ax.set(xticks=x,xticklabels=ids,ylabel="Qualified-point accuracy (%)",title="Per-anatomy output and attainable ceiling")
        ax.tick_params(axis="x",labelrotation=90)
        ax.axhline(95,color="gray",linestyle=":")
        ax.legend()
        save(fig,"anatomy_actor_and_ceiling")
        fig,ax=plt.subplots(figsize=(8,4.5))
        labels=("beneficial low-damage","beneficial high-damage","harmful","neutral")
        c=Counter((r["arm"],r["outcome"]) for r in acceptance if r["cohort"]=="D28" and r["selected"]
                  and r["identity"]!=0)
        rejected=Counter((r["arm"],r["outcome"]) for r in acceptance if r["cohort"]=="D28" and not r["selected"]
                         and r["identity"]!=0)
        for j,arm in enumerate((P1A,P1B,P2)):
            x=np.arange(len(labels))+(j-1)*.25
            ax.bar(x,[c[arm,k] for k in labels],.24,label=arm+" accepted")
            ax.scatter(x,[rejected[arm,k] for k in labels],marker="x",color="black",s=25)
        ax.set(xticks=np.arange(len(labels)),xticklabels=labels,ylabel="Distinct alternatives",
               title="D28 replacement decisions · bars accepted, crosses rejected")
        ax.tick_params(axis="x",labelrotation=15)
        ax.legend()
        save(fig,"acceptance_outcomes")


def package(out):
    include=[(p,p.relative_to(out)) for pattern in ("*.csv","*.json","*.sha256","*.log") for p in out.glob(pattern)
             if not p.name.endswith(".zip.sha256")]
    for name in ("inventory","candidate_evaluator","oracle","actor","evaluation","evaluated_maps","review"):
        include.extend((p,p.relative_to(out)) for p in (out/name).rglob("*") if p.is_file())
    source=[*HERE.glob("*"),*REPORT.glob("PHASE1_MODEL_B_V16_4*"),
            *Path("workflows/multi_anatomy").glob("stage1_landmark_v164*.py"),
            VIEW/"verify_viewer.js",Path("hpg/jobs/stage1_model_b_v16_4.sbatch"),Path("tests/test_stage1_landmark_v164.py")]
    include += [(p,Path("reproduction")/p) for p in source if p.is_file() and p.name!="START_HERE.md"]
    include.append((HERE/"START_HERE.md",Path("START_HERE.md")))
    include.sort(key=lambda x:x[1])
    p=out/"MODEL_B_V16_4_REVIEW.zip"
    with ZipFile(p,"w",ZIP_DEFLATED) as z:
        z.writestr("SHA256SUMS","".join(f"{file_sha256(p)}  {name.as_posix()}\n" for p,name in include))
        for a,b in include:
            z.write(a,b)
    p.with_suffix(".zip.sha256").write_text(f"{file_sha256(p)}  {p.name}\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("export","package"))
    a=parser.parse_args()
    if a.action=="export":
        export(a.root,a.out)
    else:
        package(a.out)
