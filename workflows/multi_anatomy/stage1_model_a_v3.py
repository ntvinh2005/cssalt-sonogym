"""Full-frame Model A fits and strict transfer-lineage checks."""

from collections import Counter
from pathlib import Path
import os
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_learned_labels import IGNORE
from .stage1_learned_surface import performance
from .stage1_model_a_v2 import Sample, columns, model_for, raw_cloud, reconstruct
from .stage1_model_a_v2_data import LANDMARK, SPEC as V2
from .stage1_model_a_v2_evaluate import Geometry
from .stage1_multilane_clouds import fuse, read_cloud


SPEC = Path("experiments/multi_anatomy/stage1_model_a_v3/protocol.json")
ARMS = ("A1", "A2", "A3")
FOLDS = ("fold-0", "fold-1", "fold-2", "fold-3")


def configuration():
    return {**read_json(V2), **read_json(SPEC)}


def totals(dataset, ids):
    return {key:sum(dataset["cases"][sid][key] for sid in ids)
            for key in ("frames","positive","none","ignore")}


def lineage(root):
    entries = {}
    for path in sorted((root/LANDMARK/"model_a").glob("F*/frozen.json")):
        record = sealed(path)
        checkpoint = path.with_name("checkpoint.pt")
        check(checkpoint,record["checkpoint_sha256"])
        roles = record["training_side_sessions_by_role"]
        if set(roles)!={"fit","selection","calibration"}:
            raise ValueError(f"Unexpected checkpoint roles in {path}")
        # The sealed training_side covers the fit, selection and calibration sessions.
        entries[record["fold"]] = {"checkpoint":str(checkpoint),"sha256":record["checkpoint_sha256"],
                                   "seal":file_sha256(path),"dependency":sorted(record["training_side"]),
                                   "sessions_by_role":roles}
    if set(entries)!={f"F{i}" for i in range(1,8)}:
        raise ValueError("The archive must contain F1–F7")
    return entries


def partition(dataset, prior):
    stages={}
    for stage in FOLDS:
        split={k:list(v) for k,v in dataset["splits"][stage].items()}
        outer=set(split["fit"]+split["selection"]+split["calibration"])
        eligible = [k for k,l in prior.items() if set(l["dependency"])<=outer]
        init=max(eligible,key=lambda k:(len(prior[k]["dependency"]),k),default=None)
        if init and set(prior[init]["dependency"]) - set(split["fit"]):
            # Keep the matched holdouts outside both archived and current training dependencies.
            available=sorted(outer-set(prior[init]["dependency"]))
            chosen=np.random.default_rng(164021+FOLDS.index(stage)).permutation(available).tolist()[:4]
            split.update(fit=sorted(outer-set(chosen)),selection=chosen[:2],calibration=chosen[2:])
        if init and not set(prior[init]["dependency"]) <= set(split["fit"]):
            raise ValueError("Transfer ancestry reaches an inner or outer holdout")
        stages[stage]={**split,"transfer":init}
    return stages


def plan(root,out):
    dataset=sealed(out/"dataset.json")
    check(V2,dataset["protocol_sha256"])
    cfg=configuration()
    d28=sorted(k for k,v in dataset["cases"].items() if v["cohort"]=="D28")
    count={"anatomies":len(d28),**totals(dataset,d28)}
    if count!=cfg["d28"]:
        raise ValueError("D28 inventory differs from the frozen count")
    prior=lineage(root)
    splits=partition(dataset,prior)
    if sorted(s for fold in splits.values() for s in fold["held"])!=d28:
        raise ValueError("D28 needs one outer holdout per anatomy")
    if not set(prior["F7"]["dependency"])<=set(d28):
        raise ValueError("F7 cannot initialize the full-D28 run")
    card={"protocol":file_sha256(SPEC),"dataset":file_sha256(out/"dataset.json"),"d28":d28,"counts":count,
          "stages":splits,"ancestry":prior,"fitting_counts":{s:totals(dataset,v["fit"]) for s,v in splits.items()}}
    receipt(out/"plan.json",card)
    print("D28",count,"compatible transfer",{k:v["transfer"] for k,v in splits.items()},flush=True)
    return card


def full_batches(samples, batch, seed):
    """Shuffle one occurrence of each fitting frame; equal aggregate anatomy weights."""
    ids=sorted(samples)
    sizes=np.array([len(samples[s].images) for s in ids])
    n=int(sizes.sum())
    owners=np.repeat(np.arange(len(ids)),sizes)
    frames=np.concatenate([np.arange(m) for m in sizes])
    weights=n/(len(ids)*sizes)
    order=np.random.default_rng(seed).permutation(n)
    for k in range(0,n,batch):
        at=order[k:k+batch]
        pairs=[(samples[ids[owner]],int(frame)) for owner,frame in zip(owners[at],frames[at],strict=True)]
        images=np.stack([sample.images[i] for sample,i in pairs]).astype(np.float32)
        target=np.stack([sample.rays["target"][i] for sample,i in pairs]).astype(np.int64)
        yield images,target,weights[owners[at]].astype(np.float32)


def initialize(arm, ancestry):
    model=model_for("MA3" if arm=="A2" else "MA1").cuda()
    if ancestry:
        check(Path(ancestry["checkpoint"]),ancestry["sha256"])
        state=torch.load(ancestry["checkpoint"],map_location="cpu",weights_only=True)
        model.load_state_dict(state)
    return model


def validate(model, samples, cfg, thresholds, surfaces=None):
    per_case={}
    for sid,sample in samples.items():
        decoded=columns(model,sample,np.arange(len(sample.images)),cfg)
        rows=[performance(sample.rays["target"],*decoded,t,cfg) for t in thresholds]
        if surfaces is not None:
            geom=surfaces[sid]
            for threshold,row in zip(thresholds,rows,strict=True):
                cloud=fuse(raw_cloud(sample.rays,decoded,threshold,cfg),cfg["voxel_mm"])
                tree=cKDTree(cloud["xyz_mm"])
                row["echo_coverage"]=float((tree.query(geom.echo_xyz)[0]<=2).mean())
                row["outliers"]=float((geom.tree.query(cloud["xyz_mm"])[0]>5).mean())
        per_case[sid]=rows
    return [{"threshold":t,**{key:float(np.mean([row[j][key] for row in per_case.values()]))
                             for key in ("f1","none_specificity","recall",*(("echo_coverage","outliers") if surfaces else ()))},
             "per_case":{sid:rows[j] for sid,rows in per_case.items()}} for j,t in enumerate(thresholds)]


def fit(root,out,dataset,manifest,stage,arm,samples,split,*,schedule=None,threshold=None):
    cfg=configuration()
    dest=out/"fits"/stage/arm
    stamp=dest/"seal.json"
    if stamp.with_suffix(".sha256").exists():
        result=sealed(stamp)
        check(dest/"checkpoint.pt",result["checkpoint"])
        if result["plan"]!=file_sha256(out/"plan.json") or result["split"]!=split:
            raise ValueError(f"Existing training receipt differs: {stage} {arm}")
        return result
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(cfg["seed"]+(FOLDS.index(stage) if stage in FOLDS else len(FOLDS)))
    init=split["transfer"] if arm=="A3" else None
    ancestry=manifest["ancestry"][init] if init else None
    if arm=="A3" and not ancestry:
        raise ValueError("No eligible transfer initialization")
    model=initialize(arm,ancestry)
    initial_lr=cfg["transfer_lr"] if ancestry else cfg["scratch_lr"]
    optimizer=torch.optim.AdamW(model.parameters(),lr=initial_lr,weight_decay=.01)
    scaler=torch.cuda.amp.GradScaler()
    torch.cuda.reset_peak_memory_stats()
    train={s:samples[s] for s in split["fit"]}
    select={s:samples[s] for s in split["selection"]}
    calibrate={s:samples[s] for s in split["calibration"]}
    surfaces={s:Geometry(root,s,dataset["cases"][s],sample.rays) for s,sample in select.items()}
    history=[]
    score=(-1.,-1.,-1.)
    best=0
    updates=0
    skipped=0
    limit=schedule or cfg["epochs"]
    step=cfg["checkpoint_every_epochs"]
    started=perf_counter()
    for epoch in range(1,(schedule or cfg["max_epochs"])+1):
        model.train()
        lr=initial_lr*.5**sum(epoch>milestone for milestone in cfg["lr_decay_epochs"])
        optimizer.param_groups[0]["lr"]=lr
        errors=[]
        for images,target,weights in full_batches(train,cfg["batch_size"],cfg["seed"]+epoch):
            image=torch.from_numpy(images).cuda()
            label=torch.from_numpy(target).cuda()
            weight=torch.from_numpy(weights).cuda()
            with torch.cuda.amp.autocast(dtype=torch.float16):
                ce=F.cross_entropy(model(image),label,ignore_index=IGNORE,reduction="none")
                loss=((ce.sum(1)/(label!=IGNORE).sum(1).clamp_min(1))*weight).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            previous=scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped+=int(scaler.get_scale()<previous)
            updates+=1
            errors.append(float(loss.detach()))
        model.eval()
        validation=None
        if epoch%step==0:
            if select:
                validation=validate(model,select,cfg,[cfg["selection_threshold"]],surfaces)[0]
                value=(validation["f1"],validation["echo_coverage"],-validation["outliers"])
                if value>score:
                    score=value
                    best=epoch
                    torch.save(model.state_dict(),dest/"checkpoint.pt")
            torch.save(model.state_dict(),dest/f"epoch-{epoch}.pt")
        history.append({"epoch":epoch,"loss":float(np.mean(errors)),"updates":updates-skipped,"lr":lr,"validation":validation})
        receipt(dest/"history.json",history)
        print(stage,arm,"epoch",epoch,"updates",updates-skipped,"loss",round(history[-1]["loss"],5),
              "F1",round(validation["f1"],5) if validation else None,"seconds",round(perf_counter()-started,1),flush=True)
        if select and epoch==cfg["epochs"]:
            previous=history[epoch-step-1]["validation"]
            if (validation["f1"]-previous["f1"]>=cfg["continue_min_f1"] or
                validation["echo_coverage"]-previous["echo_coverage"]>=cfg["continue_min_coverage"]):
                limit=cfg["max_epochs"]
        if epoch>=limit:
            break
    if schedule:
        best=epoch
        torch.save(model.state_dict(),dest/"checkpoint.pt")
    else:
        if not best:
            raise ValueError("No fitting-only checkpoint selection")
        model.load_state_dict(torch.load(dest/"checkpoint.pt",map_location="cuda",weights_only=True))
        curve=validate(model,calibrate,cfg,cfg["threshold_grid"])
        receipt(dest/"calibration.json",curve)
        threshold=max(curve,key=lambda row:(row["f1"],row["none_specificity"],row["threshold"]))["threshold"]
    n=totals(dataset,train)
    card={"stage":stage,"arm":arm,"split":split,"initialization":init,"ancestry":ancestry,
          "plan":file_sha256(out/"plan.json"),"selected_epoch":best,"epochs":epoch,"updates":updates-skipped,
          "overflow_skips":skipped,"threshold":threshold,"fitting":n,
          "examples_processed":epoch*n["frames"],"column_exposures":{k:epoch*n[k] for k in ("positive","none","ignore")},
          "history":file_sha256(dest/"history.json"),"validation_best":history[best-1]["validation"],
          "parameters":sum(p.numel() for p in model.parameters()),"checkpoint":file_sha256(dest/"checkpoint.pt"),
          "job":os.getenv("SLURM_JOB_ID"),"gpu":torch.cuda.get_device_name(),
          "seconds":perf_counter()-started,"peak_gpu_bytes":torch.cuda.max_memory_allocated()}
    receipt(stamp,card)
    return card


def inference(out,stage,arm,card,samples):
    cfg=configuration()
    model=initialize(arm,None).eval()
    checkpoint=out/"fits"/stage/arm/"checkpoint.pt"
    check(checkpoint,card["checkpoint"])
    model.load_state_dict(torch.load(checkpoint,map_location="cuda",weights_only=True))
    for sid,sample in sorted(samples.items()):
        stamp=out/"reconstruction"/arm/sid/"actor.json"
        if stamp.with_suffix(".sha256").exists():
            check(stamp.parent/"columns.npz",sealed(stamp)["files"]["columns.npz"])
            continue
        t=perf_counter()
        decoded=columns(model,sample,np.arange(len(sample.images)),cfg)
        reconstruct(out,sid,arm,sample,decoded,card["threshold"],cfg)
        receipt(stamp.parent/"inference.json",{"arm":arm,"stage":stage,"frames":len(sample.images),
                "checkpoint":card["checkpoint"],"job":os.getenv("SLURM_JOB_ID"),"seconds":perf_counter()-t})
        print("Predicted",stage,arm,sid,len(sample.images),flush=True)


def run_fold(root,out,stage):
    torch.set_num_threads(1)
    dataset=sealed(out/"dataset.json")
    manifest=sealed(out/"plan.json")
    check(SPEC,manifest["protocol"])
    split=manifest["stages"][stage]
    train={s:Sample(out,s,dataset) for k in ("fit","selection","calibration") for s in split[k]}
    cards={arm:fit(root,out,dataset,manifest,stage,arm,train,split)
           for arm in ARMS if arm!="A3" or split["transfer"]}
    selected=max(("A1","A2"),key=lambda a:(cards[a]["validation_best"]["f1"],
                  cards[a]["validation_best"]["echo_coverage"],-cards[a]["validation_best"]["outliers"],a=="A1"))
    receipt(out/"folds"/f"{stage}.json",{"selected":selected,"arms":cards})
    del train
    held={s:Sample(out,s,dataset) for s in split["held"]}
    for arm,card in cards.items():
        inference(out,stage,arm,card,held)


if __name__=="__main__":
    import sys
    from pathlib import Path
    action,root,out,*rest=sys.argv[1:]
    {"plan":plan,"fold":run_fold}[action](Path(root),Path(out),*rest)
