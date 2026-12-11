"""Lock a full-D28 recipe from cross-fitted evidence before historical inference."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_learned_surface import performance
from .stage1_model_a_v2 import Sample, columns
from .stage1_model_a_v2_evaluate import Geometry
from .stage1_model_a_v3 import ARMS, FOLDS, SPEC, configuration, fit, inference, initialize
from .stage1_model_a_v3_additive import additive
from .stage1_multilane_clouds import read_cloud


def freeze(root,out):
    stamp=out/"final_plan.json"
    if stamp.with_suffix(".sha256").exists():
        return sealed(stamp)
    cfg=configuration()
    plan=sealed(out/"plan.json")
    dataset=sealed(out/"dataset.json")
    folds={stage:sealed(out/"folds"/f"{stage}.json") for stage in FOLDS}
    table=defaultdict(dict)
    choices={}
    gain_cases=0
    for stage,record in folds.items():
        for sid in plan["stages"][stage]["held"]:
            chosen=record["selected"]
            choices[sid]=chosen
            rays=npz(out/"supervision"/sid/"rays.npz")
            geom=Geometry(root,sid,dataset["cases"][sid],rays)
            base=read_cloud(Path(dataset["cases"][sid]["cloud_archive"])/"A_fused.npz")["xyz_mm"]
            before=cKDTree(base).query(geom.echo_xyz)[0]<=2
            for arm in record["arms"]:
                path=out/"reconstruction"/arm/sid
                rec=sealed(path/"actor.json")
                for name in ("A_fused.npz","columns.npz"):
                    check(path/name,rec["files"][name])
                decoded=npz(path/"columns.npz")
                xyz=read_cloud(path/"A_fused.npz")["xyz_mm"]
                covered=cKDTree(xyz).query(geom.echo_xyz)[0]<=2
                outliers=int((geom.tree.query(xyz)[0]>5).sum())
                curve=[performance(rays["target"],*(decoded[k] for k in ("row","confidence","none")),t,cfg)
                       for t in cfg["threshold_grid"]]
                table[arm][sid]={"curve":curve,"coverage":int(covered.sum()),"gains":int((covered&~before).sum()),
                           "lost":int((before&~covered).sum()),"baseline":int(before.sum()),
                           "count":len(covered),"points":len(xyz),"outliers":outliers}
                if arm==chosen:
                    gain_cases+=int((covered&~before).mean()>=cfg["additive_min_gain"])
    curves={arm:[{"threshold":t,"f1":float(np.mean([r["curve"][j]["f1"] for r in rows.values()])),
                  "none_specificity":float(np.mean([r["curve"][j]["none_specificity"] for r in rows.values()]))}
                 for j,t in enumerate(cfg["threshold_grid"])] for arm,rows in table.items()}
    best={a:max(val,key=lambda r:(r["f1"],r["none_specificity"],r["threshold"])) for a,val in curves.items()}
    scratch=max(("A1","A2"),key=lambda a:(best[a]["f1"],sum(v["coverage"] for v in table[a].values()),a=="A1"))
    schedules={a:max(cfg["epochs"],int(np.median([c["arms"][a]["selected_epoch"]
                              for c in folds.values() if a in c["arms"]]))) for a in (scratch,"A3") if a in best}
    if "A3" not in schedules:
        schedules["A3"]=cfg["epochs"]
        best["A3"]={"threshold":best[scratch]["threshold"],"f1":None,"none_specificity":None}
    add={}
    if gain_cases>=cfg["additive_min_cases"]:
        for sid in plan["d28"]:
            geom=Geometry(root,sid,dataset["cases"][sid],npz(out/"supervision"/sid/"rays.npz"))
            card=additive(out,sid,choices[sid],dataset,cfg)
            xyz=read_cloud(out/"reconstruction"/"A4"/sid/"A_fused.npz")["xyz_mm"]
            covered=int((cKDTree(xyz).query(geom.echo_xyz)[0]<=2).sum())
            add[sid]={"baseline":table[choices[sid]][sid]["baseline"],"covered":covered,
                      "domain":len(geom.echo_xyz),"new_points":card["fused"]-card["baseline_fused"],
                      "outliers":int((geom.tree.query(xyz)[0]>5).sum())}
    add_cases=sum((r["covered"]-r["baseline"])/r["domain"]>=cfg["additive_min_gain"] for r in add.values())
    result={"dataset":plan["dataset"],"protocol":file_sha256(SPEC),"scratch":scratch,"schedules":schedules,"thresholds":best,
            "choices":choices,"oof_cases":table,"calibration":curves,"complementary_cases":gain_cases,
            "additive_screen":add,"additive":add_cases>=cfg["additive_min_cases"],"additive_positive_cases":add_cases}
    receipt(stamp,result)
    print("Final D28 lock",scratch,schedules,"thresholds",{a:x["threshold"] for a,x in best.items()},
          "eligible additive",result["additive"],flush=True)
    return result


def score_budgets(root,out,dataset,manifest):
    """Read saved checkpoints after locking selection to isolate added passes on held data."""
    stamp=out/"d28_budget_diagnostic.json"
    if stamp.with_suffix(".sha256").exists():
        return sealed(stamp)
    cfg=configuration()
    rows=[]
    for fold in FOLDS:
        cards=sealed(out/"folds"/f"{fold}.json")["arms"]
        samples={s:Sample(out,s,dataset) for s in manifest["stages"][fold]["held"]}
        for arm in ("A1","A2"):
            model=initialize(arm,None).eval()
            for epoch in sorted({6,18,cards[arm]["selected_epoch"]}):
                path=out/"fits"/fold/arm/f"epoch-{epoch}.pt"
                model.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
                sha=file_sha256(path)
                for sid,sample in samples.items():
                    values=columns(model,sample,np.arange(len(sample.images)),cfg)
                    result=performance(sample.rays["target"],*values,cfg["selection_threshold"],cfg)
                    history=sealed(path.with_name("history.json"))
                    rows.append({"fold":fold,"anatomy":sid,"arm":arm,"epoch":epoch,
                                 "updates":history[epoch-1]["updates"],"checkpoint":sha,**result})
        for arm in ("MA1","MA3"):
            for sid,sample in samples.items():
                old=npz(root/"stage1-model-a-v2-20261211"/"reconstruction"/arm/sid/"columns.npz")
                result=performance(sample.rays["target"],*(old[k] for k in ("row","confidence","none")),
                                   cfg["selection_threshold"],cfg)
                rows.append({"fold":fold,"anatomy":sid,"arm":arm,"epoch":6,"updates":510,**result})
    receipt(stamp,rows)
    print("Saved held 2D matched-threshold training budget diagnostics",len(rows),flush=True)
    return rows


def historical(root,out):
    torch.set_num_threads(1)
    cfg=configuration()
    final=freeze(root,out)
    dataset=sealed(out/"dataset.json")
    manifest=sealed(out/"plan.json")
    score_budgets(root,out,dataset,manifest)
    held=dataset["splits"]["historical"]["held"]
    split={"fit":manifest["d28"],"selection":[],"calibration":[],"held":held,"transfer":"F7"}
    if set(split["fit"])&set(held):
        raise ValueError("Historical anatomy contamination")
    train={s:Sample(out,s,dataset) for s in split["fit"]}
    cards={arm:fit(root,out,dataset,manifest,"final",arm,train,split,schedule=epochs,
                   threshold=final["thresholds"][arm]["threshold"]) for arm,epochs in final["schedules"].items()}
    receipt(out/"full_d28_fits.json",cards)
    del train
    evaluation={sid:Sample(out,sid,dataset) for sid in held}
    for arm,card in cards.items():
        inference(out,"final",arm,card,evaluation)
    if final["additive"]:
        for sid in held:
            additive(out,sid,final["scratch"],dataset,cfg)
    routes={}
    for sid in dataset["cases"]:
        selected=final["choices"].get(sid,final["scratch"])
        routes[sid]={"E0":"MA0","E1":selected}
        if (out/"reconstruction"/"A3"/sid/"actor.sha256").exists():
            routes[sid]["E3"]="A3"
        if final["additive"]:
            routes[sid]["E4"]="A4"
    receipt(out/"detector_lock.json",{"final_plan":file_sha256(out/"final_plan.json"),
            "fits":file_sha256(out/"full_d28_fits.json"),"routes":routes})
    used={arm:{sid:file_sha256(out/"reconstruction"/arm/sid/"actor.json")
          for sid in dataset["cases"] if (out/"reconstruction"/arm/sid/"actor.sha256").exists()} for arm in (*ARMS,"A4")}
    receipt(out/"reconstruction_lock.json",{"actors":used,"detector_lock":file_sha256(out/"detector_lock.json")})


if __name__=="__main__":
    import sys
    historical(*(Path(a) for a in sys.argv[1:]))
