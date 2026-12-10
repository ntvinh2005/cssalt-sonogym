"""Package observations, comparison tables and measured maps for review."""

import argparse
import csv
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.multi_anatomy.stage1_model_b_v15_0.review import bmode
from experiments.multi_anatomy.stage1_model_b_v15_3.review import map_panel
from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets, summary
from workflows.multi_anatomy.stage1_landmark_v150 import GAPS
from workflows.multi_anatomy.stage1_landmark_v151 import STAGES
from workflows.multi_anatomy.stage1_transition_v154_evaluate import points
from workflows.multi_anatomy.stage1_transition_v154_oracle import ARMS, AXIS, SCENARIOS, annotations

NAMES=("L5–S1","L4–L5","L3–L4","L2–L3","L1–L2")
COLORS=("#f6a84b","#48e3c0","#a6b9ff","#ff9bd2","#d8ed86")
SPECIAL=("s1123","s1372","s1405","s1233","s1391","s1267","s1373")


def table(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def views(out):
    spec=sealed(out/"protocol.json")
    observation=sealed(out/"observability.json")
    cases=observation["source_annotations"]
    fit=set.intersection(*(set(v["fit"]) for v in observation["fitting"].values()))
    order=list(dict.fromkeys([*spec["review_cases"],*sorted(fit)]))
    review_ids=[s for s in order if s in fit][:4]
    rows=[]
    metrics=[]
    for sid in sorted(cases):
        path=out/"annotations"/f"{sid}.json"
        check(path,cases[sid])
        card=sealed(path)
        metrics.append({k:card[k] for k in ("anatomy","role","frames","multi_transition_frames","mixed_types_frames",
                                            "ordinary_positive_frames","negative_frames","isolated_echo_negatives")})
        for j,(upper,_) in enumerate(GAPS):
            d=card["transition"][str(upper)]
            rows.append({"anatomy":sid,"cohort":card["role"],"frames":card["frames"],"transition":NAMES[j],
                         **{k:v for k,v in d.items() if not isinstance(v,dict)},**d["rejection_counts"]})
    table(out/"observability_by_transition.csv",rows)
    table(out/"observability_by_anatomy.csv",metrics)
    target=out/"review"
    target.mkdir(exist_ok=True)
    shown={}
    for scope,ids in (("fitting",review_ids),("diagnostic",SPECIAL)):
        fig,axes=plt.subplots(len(ids),4,squeeze=False,figsize=(12,3.25*len(ids)),layout="constrained")
        for row,sid in enumerate(ids):
            card,data=annotations(out,sid)
            p=Path(card["public"])/"ultrasound.npz"
            check(p,card["inputs"]["public_images_sha256"])
            status=data["status"]
            support=status==6
            combined=support.sum(1)
            marked=np.flatnonzero(combined==combined.max())
            i=int(marked[len(marked)//2])
            adjacent=np.flatnonzero((data["lane"]==data["lane"][i])&(abs(data["frame"]-data["frame"][i])==1))
            neighbor=int(adjacent[0]) if len(adjacent) else None
            unclear=np.flatnonzero(((status==4)|(status==5)).any(1))
            j=int(unclear[len(unclear)//2]) if len(unclear) else i
            with np.load(p,allow_pickle=False) as z:
                original=z["ultrasound"]
                for col,(f,label) in enumerate(((i,"Original B-mode"),(i,"Evaluator margin pairs"),
                                                (neighbor,"Adjacent frame"),(j,"Weak or ambiguous evidence"))):
                    ax=axes[row,col]
                    if f is None:
                        ax.axis("off")
                        continue
                    fid=int(data["frame"][f])
                    bmode(ax,original[fid],f"{sid} · {fid} · {label}")
                    if col==1:
                        for k in np.flatnonzero(support[f]):
                            uv=data["uv"][f,k]
                            ax.plot(*uv.T,marker="o",lw=1.2,ms=3,color=COLORS[k])
                            ax.text(*uv.mean(0),NAMES[k],color=COLORS[k],fontsize=7)
            shown[f"{scope}/{sid}"]={"frame":int(data["frame"][i]),"lane":int(data["lane"][i]),
                                      "transitions":[NAMES[k] for k in np.flatnonzero(support[i])]}
        fig.suptitle(f"{scope.capitalize()} ultrasound review · evaluator overlays in the second column")
        fig.savefig(target/f"{scope}_bmode.png",dpi=140)
        plt.close(fig)
    receipt(target/"image_examples.json",shown)


def evaluations(out):
    current={s:{**r,"stage":stage} for stage in STAGES
             for s,r in sealed(out/"evaluation"/"study"/f"{stage}.json").items()}
    if len(current)!=44:
        raise ValueError("Missing exposed anatomies")
    inventories=[]
    emissions=[]
    groups={}
    for sid,r in current.items():
        for name,d in {"G0":r["G0"],**r["arms"]}.items():
            inventories.append({"anatomy":sid,"cohort":r["cohort"],"arm":name,"qualified":r["qualified"],
                "perfect":r["perfect"],"raw":d["raw"],"completed":d["completed"],
                "new_correct_vs_G0_winner":d.get("discovery",{}).get("correct_points_newly_exposed",0),
                "lost_correct_vs_G0_winner":d.get("discovery",{}).get("correct_points_not_retained",0),
                "L5_input_available":d.get("landmark_available"),"S2_feature_changes":d.get("feature_audit",{}).get("changed"),
                **d.get("stages",{})})
            policies=d.get("choices",{"A1":r["original"]})
            for label,v in policies.items():
                x=points(v)
                emissions.append({"anatomy":sid,"cohort":r["cohort"],"inventory":name,"policy":label,
                    "qualified":x["qualified"],"assigned":x["assigned"],"correct":x["correct"],
                    "strict":v["score"]["numbered_50"],"eligible":v["score"]["eligible_instances"],
                    "L5_correct":v["score"]["L5_first_correct"],
                    "shift":v["score"]["domain_systematic_shifts"]["target_semantic"],
                    **{f"{ref}_{key}":value for ref,row in v["transitions"].items() for key,value in row.items()}})
    table(out/"ceilings.csv",inventories)
    table(out/"emissions.csv",emissions)
    for cohort in ("D28","calibration","retrospective","detector-held"):
        members={s:r for s,r in current.items() if (r["stage"]=="fold-1" if cohort=="detector-held" else r["cohort"]==cohort)}
        original={s:r["original"]["score"] for s,r in members.items()}
        summary_rows={}
        for name in ("G0",*[f"{s}/{a}" for s in SCENARIOS for a in ARMS]):
            sets={s:r["G0"] if name=="G0" else r["arms"][name] for s,r in members.items()}
            methods={"A1":{s:r["original"] for s,r in members.items()}} if name=="G0" else {
                tag:{s:r["choices"][tag] for s,r in sets.items()} for tag in next(iter(sets.values()))["choices"]}
            arms={}
            for tag,records in methods.items():
                reports={s:r["score"] for s,r in records.items()}
                changes={ref:{k:sum(r["transitions"][ref][k] for r in records.values())
                      for k in ("gained","damaged","preserved")} for ref in ("A1","R2")}
                for d in changes.values():
                    d["damage_fraction"]=d["damaged"]/max(1,d["damaged"]+d["preserved"])
                    d["passes_1_percent"]=d["damage_fraction"]<=.01
                failures=[s for s,r in records.items() if points(r)["correct"]<.2*points(r)["qualified"] and
                          points(members[s]["original"])["correct"]>=.2*points(r)["qualified"]]
                arms[tag]={"score":summary(reports),"changes":changes,"catastrophic":failures,
                           "paired_vs_A1":paired_targets(reports,original)}
            summary_rows[name]={"raw":sum(x["raw"] for x in sets.values()),
                                "completed":sum(x["completed"] for x in sets.values()),"emissions":arms}
        groups[cohort]={"qualified":sum(r["qualified"] for r in members.values()),
                        "perfect":sum(r["perfect"] for r in members.values()),"inventories":summary_rows}
    receipt(out/"results.json",groups)
    return current


def heatmap(out,cases):
    c=sorted(cases,key=lambda s:(cases[s]["cohort"],s))
    actual=["A1","B1/M2 S2","B1/M2 grouping","B2/M2 S2","B2/M2 grouping","B2/M2 U3"]
    ceilings=["G0",*[f"{s}/{a}" for s in SCENARIOS for a in ARMS],"Perfect Cluster"]
    left,right=[],[]
    for sid in c:
        row=cases[sid]
        a=row["arms"]
        left.append([points(row["original"])["correct"],*(points(a[name]["choices"][k])["correct"] for name,k in
            (("B1/M2","S2"),("B1/M2","grouping"),("B2/M2","S2"),("B2/M2","grouping"),("B2/M2","U3/5")))])
        right.append([row["G0"]["completed"],*(a[x]["completed"] for x in ceilings[1:-1]),row["perfect"]])
    fig,axes=plt.subplots(1,2,figsize=(16,15),layout="constrained",gridspec_kw={"width_ratios":[6,8]})
    for ax,entries,labels,title in zip(axes,(left,right),(actual,ceilings),
             ("Emitted maps · B1/B2 oracle-conditioned","Evaluator ceilings"),strict=True):
        score=np.array(entries)/np.array([cases[s]["qualified"] for s in c])[:,None]
        im=ax.imshow(score,cmap="viridis",vmin=0,vmax=1,aspect="auto")
        ax.set_xticks(range(len(labels)),labels,rotation=35,ha="right")
        ax.set_yticks(range(len(c)),c if ax==axes[0] else [])
        ax.set_title(title)
        for i,vals in enumerate(entries):
            for j,value in enumerate(vals):
                ax.text(j,i,str(value),ha="center",va="center",fontsize=6,color="black" if score[i,j]>.65 else "white")
    fig.colorbar(im,ax=axes,label="Fraction of qualified points correct",shrink=.65)
    fig.suptitle("V15.4 · 44 exposed anatomies · unchanged measured point domain")
    fig.savefig(out/"anatomy_heatmap.png",dpi=165)
    plt.close(fig)


def association_audit(out,cases):
    rows=[]
    for sid,r in cases.items():
        _,data=annotations(out,sid)
        card=sealed(out/"actors"/"study"/r["stage"]/f"{sid}.json")
        for scenario in SCENARIOS:
            groups=card["observations"][scenario]["ordinary_bundles"]
            identities={}
            for j,(upper,_) in enumerate(GAPS[1:],1):
                xyz=data[f"geometry_{upper}"] if scenario=="B1" else data["xyz"][data["status"][:,j]==6,j]
                for pair in xyz*AXIS:
                    identities.setdefault(tuple(pair.ravel()),set()).add(NAMES[j])
            spans=[set().union(*(identities[tuple(np.ravel(pair))] for pair in b["pairs"])) for b in groups]
            repeats={k:sum(k in t for t in spans) for k in NAMES[1:]}
            rows.append({"anatomy":sid,"cohort":r["cohort"],"scenario":scenario,"groups":len(groups),
                         "reference_types_observed":sum(n>0 for n in repeats.values()),
                         "unique_local_pairs":len(identities),"groups_with_multiple_reference_types":sum(len(x)>1 for x in spans),
                         "lumbosacral_available":card["observations"][scenario]["lumbosacral"] is not None,**repeats})
    table(out/"association_audit_evaluator.csv",rows)


def local_panels(out,cases):
    target=out/"review"
    target.mkdir(exist_ok=True)
    for sid in SPECIAL:
        r=cases[sid]
        p=out/"actors"/"study"/r["stage"]/f"{sid}.json"
        result=sealed(p)
        p=out/"maps"/"study"/r["stage"]/f"{sid}.npz"
        clouds=None
        if p.is_file():
            with np.load(p,allow_pickle=False) as z:
                clusters=z["membership"]>=0
                clouds=(z["xyz_mm"][clusters]*AXIS,z["membership"][clusters])
        fig=plt.figure(figsize=(10,5),layout="constrained")
        for i,scenario in enumerate(SCENARIOS,1):
            ax=fig.add_subplot(1,2,i,projection="3d")
            if clouds:
                xyz,ids=clouds
                ax.scatter(*xyz.T,c=ids,s=1,alpha=.18,cmap="tab20")
            bundles=result["observations"][scenario]["ordinary_bundles"]
            for j,bundle in enumerate(bundles):
                for pair in bundle["pairs"]:
                    ax.plot(*np.asarray(pair).T,c=COLORS[j%len(COLORS)],marker="o",ms=2)
            ax.set(xlabel="Cranial (mm)",ylabel="Lateral (mm)",zlabel="Posterior (mm)",
                   title=f"{scenario} · {len(bundles)} anonymous groups")
        fig.suptitle(f"{sid} · Local ordinary margin pairs")
        fig.savefig(target/f"{sid}_ordinary_3d.png",dpi=130)
        plt.close(fig)


def pack(out):
    study=Path("experiments/multi_anatomy/stage1_model_b_v15_4")
    sources=("docs/research/PHASE1_MODEL_B_V15_4_*.md","workflows/multi_anatomy/*v154*.py",
             "workflows/multi_anatomy/stage1_landmark_v134a_ordinal.py","workflows/multi_anatomy/stage1_landmark_v153*.py",
             "tests/test_stage1_transition_v154.py",str(study/"*.py"),str(study/"*.json"),str(study/"*.sbatch"))
    files={study/"START_HERE.md":"START_HERE.md"}
    for pattern in sources:
        files.update({p:str(p) for p in Path().glob(pattern)})
    for pattern in ("*.json","*.sha256","*.csv","*.png","*.txt","*.psv","*.log","logs/*","fit/*","annotations/*",
                    "observations/**/*","actors/**/*","evaluation/**/*","maps/**/*","map_panels/*","review/*"):
        files.update({p:str(p.relative_to(out)) for p in out.glob(pattern) if p.is_file() and not p.name.startswith("MODEL_B_V15_4_REVIEW")})
    ordered=sorted(files,key=files.get)
    inventory=out/"SHA256SUMS"
    inventory.write_text("".join(f"{file_sha256(p)}  {files[p]}\n" for p in ordered))
    target=out/"MODEL_B_V15_4_REVIEW.zip"
    temp=target.with_suffix(".tmp")
    with ZipFile(temp,"w",ZIP_DEFLATED,compresslevel=3) as z:
        z.write(inventory,inventory.name)
        for p in ordered:
            z.write(p,files[p])
    with ZipFile(temp) as z:
        if z.testzip() is not None or len(z.namelist())!=len(ordered)+1:
            raise ValueError("Incomplete review archive")
    temp.replace(target)
    digest=file_sha256(target)
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n")
    print(digest,len(ordered))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("views","results","package"))
    a=p.parse_args()
    if a.action=="views":
        views(a.out)
    elif a.action=="results":
        cases=evaluations(a.out)
        association_audit(a.out,cases)
        heatmap(a.out,cases)
        local_panels(a.out,cases)
        map_panel(a.out)
    else:
        pack(a.out)
