"""Plot retrospective results and export per-checkpoint Pipeline Replay scenes."""

import argparse
from pathlib import Path
from shutil import copy2, copytree
from collections import defaultdict

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v20_review import package
from .stage1_landmark_v24_review import feature_plot
from .stage1_landmark_v25_review import link_or_copy
from .stage1_landmark_v25_1_review import geometry
from .stage1_landmark_v26 import PROTOCOL, V17, phase_cases, targets, upstream
from .stage1_landmark_v81_data import json_value, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v3_review import UI, js, packed, read_js

RELEASE = "MODEL_B_V26_TARGETED_FINE_TUNING_REVIEW.zip"


def payload(src,pred,card,reference,stats,route,base,variant,sid):
    xyz,records,graph=geometry(src,pred,card)
    probability=pred["probability"]
    methods,panels={},{}
    candidates={v["identity"]:v for v in card["inventory"]}
    levels,_,side,_=maps(pred,card["baseline_numbering"])
    for name,assigned,sign,actor,cid in (
            ("P2",pred["level"],pred["side"],card["numbering"],card["selected_id"]),
            ("A1",levels,side,card["baseline_numbering"],0)):
        anchor=actor["anchor"]
        methods[name]={"values":packed(assigned,"u1"),"representation":"J-Long","side":packed(sign,"i1"),
                       "anchor":anchor.get("anchor_xyz") if anchor["valid"] else None,
                       "measuredAssigned":int((assigned>0).sum()),"measuredTotal":len(xyz)}
        item=candidates[cid]
        panels[name]={"embedding":"J-Long","candidateId":cid,"candidateCount":len(candidates),
                      "rank":item.get("rank"),"score":item.get("score"),"reason":card["p2"][str(cid)]["reason"],
                      "rawEdge":stats["raw_anchor_mm"],"selectedEdge":anchor["s"] if anchor["valid"] else None,
                      "selectedSource":anchor.get("source"),"regionCount":stats["measurement_anchor_regions"],
                      "clusters":records}
    member=pred["membership"]
    mask=(member>=0)&(base<0)
    public={**src,"variant":variant,"methods":methods,
            "representations":{"J-Long":{"membership":packed(member,"<i4"),"semantic":packed(pred["semantic"],"u1")}},
            "graph":packed(graph,"<f4"),"graphDetails":{"edges":card["edges"],
                   "probability":card["probabilities"]["learned"],
                   "sacrumCandidates":[{k:a[k] for k in ("s","anchor_xyz","valid","source","interval") if k in a}
                                        for a in card["anchors"]]},
            "representationAudit":{"case":sid,"arms":panels,"numbering":True,"recovered":packed(mask,"u1"),
                       "features":{"J-Long":packed(feature_plot(pred["embedding"]),"<f4")},
                       "confidence":{"J-Long":packed(probability.max(1),"<f4")}},
            "checkpointRoute":{"arm":route,"sha256":card["model_b"]}}
    q,owner=reference["qualified"],reference["owner"]
    np.testing.assert_equal(int((q&(owner==pred["level"])).sum()),stats["native"])
    histogram={}
    for i in records:
        count=np.bincount(owner[q&(member==i)],minlength=6)
        histogram[i]={"counts":count[1:],"oracle_loss":int(count.sum()-count.max())}
    info={"clusters":histogram,"oracle":stats["oracle"],"qualified":stats["native_den"],
          "unclustered":stats["unclustered"],"candidateOracle":stats["candidate_oracle"]}
    evaluation={"id":sid,"variant":variant,"owner":packed(np.where(q,owner,0),"u1"),
                "part":packed(reference["part"],"i1"),"side":packed(reference["side"],"i1"),
                "numberingAudit":{"case":sid,"qualified":packed(q,"u1"),
                                  "lostMask":packed(np.zeros(len(q),bool),"u1"),
                                  "arms":{"P2":{**info,"actual":stats["native"]},
                                          "A1":{**info,"actual":int((q&(owner==levels)).sum())}}}}
    return public,evaluation


def case_data(root,out,folder,templates,config,v17,plan,fold,sid):
    r=sealed(out/"held"/"routes"/fold/f"{sid}.json")
    e=sealed(out/"held"/"evaluator"/fold/f"{sid}.json")
    a=root/V17/"evaluation"/f"{sid}.npz"
    check(a,e["archive"])
    data=npz(a)
    archive_arm=sealed(v17/"fitting"/f"{fold}.json")["selected"]
    ref={k:data[f"{archive_arm}_reference_{name}"] for k,name in (("owner","level"),("part","part"),("side","side"))}
    ref["qualified"]=(ref["owner"]>0)&np.isin(ref["part"],(0,1,2))
    original=read_js(templates/f"{config['routes'][sid]['V25_1_D0']}.js","SONO_CASE")
    prior=out.parent/"sonogym-v25-1"/"actor"/"D0"/sid
    baseline=sealed(prior/"actor.json")
    check(prior/"prediction.npz",baseline["sha256"])
    old=npz(prior/"prediction.npz")["membership"]
    files={}
    for name,alias in r["models"].items():
        for route in ("S0","S1"):
            view=f"V26-{name}-{route}"
            key=f"V26-{alias}-{route}"
            config["labels"][view]=f"V26 · {name} · {route}"
            config["cases"][sid].append(view)
            config["routes"][sid][view]=key
            if key in files:
                continue
            origin=out/"held"/"actor"/fold/alias/route/sid
            actor=sealed(origin/"actor.json")
            check(origin/"prediction.npz",actor["sha256"])
            score=e["scores"][name][route]
            check(origin/"actor.json",score["actor"])
            p=npz(origin/"prediction.npz")
            actor_payload,evaluator=payload(original,p,actor,ref,score,view,old,key,sid)
            target=folder/f"{key}.js"
            ep=folder/f"{key}-evaluation.js"
            js(target,"SONO_CASE",json_value(actor_payload))
            js(ep,"SONO_EVALUATION",json_value(evaluator))
            files[key]={"actor":file_sha256(target),"evaluation":file_sha256(ep),"points":len(old),
                        "checkpoint":actor["model_b"]}
    return files


def heatmap(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases=[r for f in (out/"held"/"evaluator"/"final").glob("s*.json")
           if (r:=sealed(f))["cohort"]=="retrospective"]
    cases.sort(key=lambda r:r["sid"])
    if len(cases)!=12:
        raise ValueError("Expected exactly 12 retrospective cases")
    models=list(cases[0]["scores"])
    arms=[(m,r) for m in models for r in ("S0","S1")]
    fig,axs=plt.subplots(3,1,figsize=(max(12,len(arms)*.92),18),layout="constrained")
    short={"SemanticControl":"Sem ctrl","SemanticTarget":"Sem target","JointControl":"Joint ctrl","JointTarget":"Joint target",
           "JLong":"J-Long","Selected":"V17 selected"}
    for ax,(k,label) in zip(axs,(("native","Actual native"),("candidate_oracle","Candidate Oracle"),("oracle","Perfect Cluster Oracle")),strict=True):
        values=np.asarray([[100*r["scores"][m][s][k]/r["scores"][m][s]["native_den"] for m,s in arms] for r in cases])
        im=ax.imshow(values,vmin=0,vmax=100,cmap="cividis",aspect="auto")
        ax.set_title(label+" (%)",fontsize=13)
        ax.set_xticks(range(len(arms)),[f"{short.get(m,m)}\n{s}" for m,s in arms],fontsize=8)
        ax.set_yticks(range(len(cases)),[r["sid"] for r in cases])
        for j,row in enumerate(values):
            for i,v in enumerate(row):
                ax.text(i,j,f"{v:.1f}",ha="center",va="center",color="black" if v>55 else "white",fontsize=8)
        fig.colorbar(im,ax=ax,fraction=.025,pad=.018,ticks=[0,25,50,75,100])
    fig.suptitle("V26 retrospective evaluation · matched A2 point geometry · 12 development-exposed anatomies",fontsize=15)
    fig.savefig(out/"results"/"retrospective_heatmap.png",dpi=150)
    plt.close(fig)


def difficult_cases(root,out,v17,plan):
    from .stage1_landmark_v24_metrics import auc
    cases=("s1372","s1233","s0727","s1395","s1383","s1123","s1379","s1391","s1405","s0344")
    stage_by_case={sid:f for f,sid in phase_cases(plan,"held")}
    data={}
    for sid in cases:
        fold=stage_by_case[sid]
        e=sealed(out/"held"/"evaluator"/fold/f"{sid}.json")
        routes=sealed(out/"held"/"routes"/fold/f"{sid}.json")["models"]
        x=v17/"evaluation"/f"{sid}.npz"
        check(x,e["archive"])
        a=npz(x)
        picked=sealed(v17/"fitting"/f"{fold}.json")["selected"]
        owner,part=(a[f"{picked}_reference_{key}"] for key in ("level","part"))
        q=(owner>0)&np.isin(part,(0,1,2))
        record={}
        for m,alias in routes.items():
            for route in ("S0","S1"):
                folder=out/"held"/"actor"/fold/alias/route/sid
                card=sealed(folder/"actor.json")
                check(folder/"prediction.npz",card["sha256"])
                p=npz(folder/"prediction.npz")
                stats=e["scores"][m][route]
                datum={k:stats[k] for k in ("native_den","oracle","candidate_oracle","native","lumbar","lumbar_to_sacrum",
                                             "confident_lumbar_to_sacrum","selected_anchor_mm","edges","selection_gap","generation_gap")}
                if sid=="s1372":
                    localized=[]
                    for j in np.unique(p["membership"][q & (p["membership"]>=0)]):
                        i=np.flatnonzero(q&(p["membership"]==j))
                        sums=np.bincount(owner[i],minlength=6)
                        if sums[2]==0 or sums[3]==0:
                            continue
                        left,right=(i[owner[i]==l] for l in (2,3))
                        e0,e1=p["embedding"][left],p["embedding"][right]
                        x0,x1=p["xyz_mm"][left],p["xyz_mm"][right]
                        def dist(v,w):
                            return np.linalg.norm(v[:,None,:]-w[None,:,:],axis=-1)
                        def sep(a,b):
                            positive=np.concatenate((dist(a,a)[np.triu_indices(len(a),1)],dist(b,b)[np.triu_indices(len(b),1)]))
                            return auc(positive,dist(a,b).ravel())
                        localized.append({"cluster":int(j),"l2":int(sums[2]),"l3":int(sums[3]),
                                          "embedding_auc":sep(e0,e1),"geometry_auc":sep(x0,x1)})
                    datum["l2_l3_mixed_clusters"]=sorted(localized,key=lambda x:min(x["l2"],x["l3"]),reverse=True)
                    datum["whole_scene_nearby_pairs"]=stats["embedding"]["pairs"]["nearby_hard"]
                record[f"{m}-{route}"]=datum
        data[sid]=record
    receipt(out/"results"/"difficult_cases.json",data)


def viewer(root,out):
    v17,plan=upstream(root)
    source=out.parent/"sonogym-v25-1"/"review"/"viewer"
    folder=out/"review"/"viewer"
    folder.mkdir(parents=True,exist_ok=True)
    for k in ("cases","isaac-sim"):
        if not (folder/k).exists():
            copytree(source/k,folder/k,copy_function=link_or_copy)
    for p in source.iterdir():
        if p.is_file():
            copy2(p,folder/p.name)
    copy2(UI/"viewer.js",folder/"viewer.js")
    config=read_js(source/"configurations.js","SONO_CONFIGS")
    files={}
    for fold,sid in phase_cases(plan,"held"):
        case=folder/"cases"/sid
        files[sid]=case_data(root,out,case,case,config,v17,plan,fold,sid)
    chosen=sealed(out/"held_lock.json")["choice"]
    config["checkpointRouting"]={"default":"V26-Selected-S0","chosen":f"V26-{chosen['model']}-{chosen['route']}"}
    js(folder/"configurations.js","SONO_CONFIGS",config)
    info="""# V26 checkpoint review

Open **viewer/index.html** and use Reconstruction to compare V26 checkpoint and
confidence-admission combinations. Graph and numbering belong to each
checkpoint route. The Representation audit panel shows candidate and Sacrum
information and can color newly recovered vertices relative to V25.1 S0.
Reference loads the evaluator layer separately. The measured A2 coordinates,
probe trajectories, B-mode frames and calibrated display are unchanged.
"""
    for p in (out/"review"/"START_HERE.md",folder/"START_HERE.md"):
        p.write_text(info)
    receipt(out/"review"/"manifest.json",{"cases":files,"config":file_sha256(folder/"configurations.js"),
             "viewer":file_sha256(folder/"viewer.js"),"choice":chosen})
    heatmap(out)
    difficult_cases(root,out,v17,plan)
    print("Verified 44 measured V26 scenes, arm-local E2 graphs and retrospective heatmap",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("stage",choices=("viewer","heatmap","package"))
    args=parser.parse_args()
    if args.stage=="viewer":
        viewer(args.root,args.out)
    elif args.stage=="heatmap":
        heatmap(args.out)
    else:
        package(args.out,RELEASE,PROTOCOL,"PHASE1_MODEL_B_V26*",("held","training","quality",
                "reassess","semantic","joint"),destination=args.out)
