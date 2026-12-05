"""Instrument historical recovery and fit controlled semantic arms."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_v5_model import CONFIG as V5_CONFIG, augment, confusion, dataset, mask_targets, metrics
from .stage1_landmark_v51_model import batch_inputs, hierarchy, network, semantic_loss

CONFIG=Path("experiments/multi_anatomy/stage1_model_b_v5_1/training.json")


def quantitative(labels,logits,probability):
    p=probability.detach().cpu().numpy()
    y=labels
    result=metrics(confusion(y,p.argmax(1),p.shape[1]))
    result["predicted_all"]=np.bincount(p.argmax(1),minlength=p.shape[1]).tolist()
    result["confidence_percentiles"]=np.quantile(p.max(1),[.1,.5,.9]).tolist()
    result["per_class_nll"]=[float(-np.log(np.maximum(p[y==c,c],1e-10)).mean()) if np.any(y==c) else None
                             for c in range(p.shape[1])]
    return result


def weight_receipt(fitting):
    totals=np.bincount(np.concatenate([x["label"]+1 for x in fitting]),minlength=5)[1:5]
    return np.minimum(4,np.sqrt(totals.max()/totals))


def inspect_update(model,loss,optimizer,step,inspect):
    if inspect:
        before={k:p.detach().clone() for k,p in model.named_parameters()}
        grad={}
    loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError(f"Non-finite loss or gradient at step {step}")
    if inspect:
        for k,p in model.named_parameters():
            name=k.split(".")[0]
            if p.grad is not None:
                grad[name]=grad.get(name,0.)+float(p.grad.detach().square().sum())
    optimizer.step()
    if not inspect:
        return None
    update={}
    for k,p in model.named_parameters():
        name=k.split(".")[0]
        update[name]=update.get(name,0.)+float((p.detach()-before[k]).square().sum())
    return {"gradient_l2":{k:v**.5 for k,v in grad.items()},"update_l2":{k:v**.5 for k,v in update.items()}}


def evaluate_batch(model,arm,case,inputs):
    model.eval()
    with torch.no_grad():
        logits=model(*inputs)
        p=hierarchy(logits) if arm=="E2" else logits.softmax(1)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite evaluation logits")
    result=quantitative(case["label"],logits,p)
    if arm=="E2":
        result["coarse"]=quantitative(case["coarse"],logits[:,:2],logits[:,:2].softmax(1))
        result["fine"]=quantitative(case["fine"],logits[:,2:],logits[:,2:].softmax(1))
    return result,p.cpu().numpy()


def revised_samples(sessions,out,arm):
    expanded=arm.startswith("E")
    if expanded or arm=="R2-region":
        validate_seal(out/"dataset.json")
        dataset_receipt=read_json(out/"dataset.json")
        if expanded and dataset_receipt["readiness"]["Other"]["status"]!="READY FOR PILOT":
            raise ValueError("Other did not pass the readiness gate")
        for s,x in sessions.items():
            path=out/"labels"/f"{s}.npz"
            if file_sha256(path)!=dataset_receipt["sessions"][s]["labels_sha256"]:
                raise ValueError("Revised supervision seal changed")
            with np.load(path,allow_pickle=False) as z:
                x.update(region=z["fused_region"])
                if expanded:
                    x.update(label=z["fused_revised"],coarse=z["fused_coarse"],fine=z["fused_fine"])
    if not expanded:
        for x in sessions.values():
            x["label"]=mask_targets(x["label"],[0,1,2,3])
    return sessions


def train(source,v5,out,arm,seed,device,one_cloud=False):
    cfg,v5cfg=read_json(CONFIG),read_json(V5_CONFIG)
    _,_,cases=dataset(source,v5,{"training","calibration"})
    revised_samples(cases,out,arm)
    train=[x for x in cases.values() if x["entry"]["role"]=="training"]
    cal=next(x for x in cases.values() if x["entry"]["role"]=="calibration")
    weights=torch.as_tensor(weight_receipt(train),dtype=torch.float32,device=device) if arm in {"historical","R0"} else None
    if one_cloud:
        train=[cases[cfg["overfit_session"]]]
        cal=None
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    model=network(arm,cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    max_steps=cfg["overfit_steps"] if one_cloud else cfg["maximum_steps"]
    interval=cfg["evaluation_interval"]
    keys=["fitting"]
    sources=[train[0]]
    if cal is not None:
        sources=train+[cal]
        keys=[x["entry"]["anatomy"] for x in train]+["calibration"]
    inputs=[batch_inputs(arm,x["xyz"],cfg,v5cfg,device) for x in sources]
    directory=out/("overfit" if one_cloud else "models")/f"{arm}-{seed}"
    directory.mkdir(parents=True,exist_ok=True)
    history=[]
    augmented_views=[[] for _ in train]
    best=-1
    best_step=0
    if str(device)=="cuda":
        torch.cuda.reset_peak_memory_stats()
    clock=perf_counter()
    for step in range(1,max_steps+1):
        if (step-1)%len(train)==0:
            order=rng.permutation(len(train))
        j=order[(step-1)%len(train)]
        case=train[j]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if one_cloud:
            batch=inputs[0]
            keep=np.ones(len(case["xyz"]),bool)
        elif step<=cfg["augmentation_bank_steps"]:
            xyz,keep=augment(case["xyz"],case["lane"],rng,v5cfg)
            batch=batch_inputs(arm,xyz,cfg,v5cfg,device)
            augmented_views[j].append((batch,keep))
        else:
            views=augmented_views[j]
            batch,keep=views[int(rng.integers(len(views)))]
        labels=torch.as_tensor(case["label"][keep],dtype=torch.long,device=device)
        options=None
        if arm=="R2-region":
            options=torch.as_tensor(case["region"][keep],device=device)
        logits=model(*batch)
        if arm=="E2":
            co,fi=[torch.as_tensor(case[k][keep],dtype=torch.long,device=device) for k in ("coarse","fine")]
            wc,wf=cfg["hierarchical_head_weights"]
            loss=wc*semantic_loss(logits[:,:2],co)+wf*semantic_loss(logits[:,2:],fi)
        else:
            loss=semantic_loss(logits,labels,weights,options)
        due=step in {1,6,84,max_steps} or step%interval==0
        receipt=inspect_update(model,loss,optimizer,step,due)
        if not due:
            continue
        reports={}
        for key,x,inp in zip(keys,sources,inputs):
            reports[key],_=evaluate_batch(model,arm,x,inp)
        val=reports[keys[-1]]["macro_F1"]
        history.append({"step":step,"training_macro_F1":float(np.mean([reports[k]["macro_F1"] for k in keys if k!="calibration"])),
                        "last_gradient_case":case["entry"]["anatomy"],"step_loss":float(loss.detach()),
                        "learning_rate":optimizer.param_groups[0]["lr"],"metrics":reports,**receipt})
        print(arm,seed,step,"fitting",round(history[-1]["training_macro_F1"],4),
              "selection",round(val,4),flush=True)
        if val>best+1e-5:
            best,best_step=val,step
            torch.save(model.state_dict(),directory/"checkpoint.pt")
        if not one_cloud and step>=cfg["minimum_steps"] and step-best_step>=cfg["patience_steps"]:
            break
    model.load_state_dict(torch.load(directory/"checkpoint.pt",map_location=device,weights_only=True))
    threshold=0.
    trials=[]
    if not one_cloud:
        _,p=evaluate_batch(model,arm,cal,inputs[-1])
        for t in v5cfg["calibration_thresholds"]:
            m=metrics(confusion(cal["label"],np.where(p.max(1)>=t,p.argmax(1),-1),p.shape[1]))
            trials.append({"threshold":t,"metrics":m})
        threshold=max(trials,key=lambda x:(x["metrics"]["macro_F1"],-x["threshold"]))["threshold"]
    write_json(directory/"history.json",history)
    doc={"arm":arm,"seed":seed,"steps":step,"selected_step":best_step,"selected_macro_F1":best,"threshold":threshold,
         "calibration_trials":trials,"training_seconds":perf_counter()-clock,
         "peak_cuda_bytes":torch.cuda.max_memory_allocated() if str(device)=="cuda" else None,
         "parameters":sum(p.numel() for p in model.parameters()),"checkpoint_sha256":file_sha256(directory/"checkpoint.pt"),
         "config_sha256":file_sha256(CONFIG),"original_inventory_sha256":file_sha256(v5/"inventory.json"),
         "revised_dataset_sha256":file_sha256(out/"dataset.json") if arm.startswith("E") or arm=="R2-region" else None,
         "roles":{"fitting":[x["entry"]["anatomy"] for x in train],"calibration":[] if one_cloud else [cal["entry"]["anatomy"]]}}
    write_json(directory/"frozen.json",doc)
    write_seal(directory/"frozen.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v5","out"):
        p.add_argument(k,type=Path)
    p.add_argument("arm")
    p.add_argument("--seed",type=int,default=61)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--overfit",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    train(a.source,a.v5,a.out,a.arm,a.seed,a.device,a.overfit)
