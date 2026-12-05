"""Calibrate geometry clustering and train locked instance configurations."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json, write_json, write_seal
from .stage1_landmark_v5_model import CONFIG as V5_CONFIG, augment
from .stage1_landmark_v51_experiment import frozen
from .stage1_landmark_v51_model import batch_inputs
from .stage1_landmark_v51_train import CONFIG as V51_CONFIG, inspect_update
from .stage1_landmark_v6_data import PROTOCOL, check, read_samples, sealed
from .stage1_landmark_v6_grouping import calibration_key, geometric, group, match_instances
from .stage1_landmark_v6_model import InstanceModel, objective, supervision_groups


def freeze(path, record):
    write_json(path,record)
    write_seal(path)


def create(arm, cfg, v51, device):
    vc = read_json(V51_CONFIG)
    e1 = None
    if arm!="I1" and v51 is not None:
        e1 = frozen(v51/"models/E1-61",v51,device)[0].state_dict()
    model = InstanceModel(arm,cfg,vc["radius_mm"],e1).to(device)
    return model


def geometry_inputs(xyz, device):
    return batch_inputs("R2",xyz,read_json(V51_CONFIG),read_json(V5_CONFIG),device)


def prepare(record,xyz,index,cfg,rng,device):
    labels = record["instance"][index]
    sem = record["semantic"][index]
    groups, pos, neg = supervision_groups(xyz,labels,sem,cfg["component_radius_mm"],rng)
    return {"inputs":geometry_inputs(xyz,device), "groups":(groups,pos,neg), "label":labels,
            "semantic":torch.as_tensor(sem,device=device,dtype=torch.long),
            "lumbar":torch.as_tensor(np.where(labels>=0,1,np.where(labels==-2,0,-1)),device=device,dtype=torch.long)}


def forward(model, inputs, cached=None):
    model.eval()
    with torch.no_grad():
        e,l,s = model(*inputs) if cached is None else model.heads(cached)
        return e.cpu().numpy(), l.softmax(1)[:,1].cpu().numpy(), s.softmax(1).cpu().numpy()


def choose_decoder(result, labels, cfg, candidates=False, short=False):
    e,l,_ = result
    params = list(product(cfg["embedding_radii"],cfg["lumbar_proposal_cutoffs"],cfg["minimum_cluster_points"]))
    if short:
        params = [(r,.55,48) for r in cfg["embedding_radii"]]
    choices = []
    for eps,cut,minimum in params:
        pred,conf = group(e,l,eps,cut,minimum)
        metrics = match_instances(labels,pred,conf)
        choices.append({"parameters":[eps,cut,minimum],"metrics":metrics})
    best = max(choices, key=lambda a:calibration_key(a["metrics"]))
    return (best, choices) if candidates else best


def calibrate_i0(calibration, cfg, out):
    rec = calibration
    trials = []
    for p in product(cfg["geometry_gap_smoothing_mm"],cfg["geometry_prominence_fraction"],cfg["minimum_cluster_points"]):
        pred,conf = geometric(rec["xyz"],*p)
        trials.append({"parameters":list(p),"metrics":match_instances(rec["instance"],pred,conf)})
    best = max(trials,key=lambda a:calibration_key(a["metrics"]))
    freeze(out/"I0.json",dict(selected=best,trials=trials,anatomy="s1365",protocol_sha256=file_sha256(PROTOCOL)))
    print("I0 calibration",best["parameters"],best["metrics"]["scores"],flush=True)


def separation(e,y):
    ids=np.unique(y[y>=0])
    if not len(ids):
        return {"within_rms":None,"between_min":None}
    centers=np.array([e[y==i].mean(0) for i in ids])
    within=np.mean([((e[y==i]-m)**2).sum(1).mean() for i,m in zip(ids,centers)])**.5
    between=[np.linalg.norm(centers[i]-centers[j]) for i in range(len(ids)) for j in range(i)]
    return {"within_rms":float(within),"between_min":float(min(between)) if between else None}


def train(source, v51, out, arm, seed, device, overfit=False):
    cfg = read_json(PROTOCOL)
    d,samples = read_samples(source,out,{"training","calibration"},with_labels=True)
    if not all(x["pass"] for x in d["gate"].values()):
        raise ValueError("Pilot distribution gate did not pass")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = create(arm,cfg,v51,device)
    vc = read_json(V5_CONFIG)
    enc = list(model.encoder.parameters())
    params=[{"params":list(model.embedding.parameters())+list(model.lumbar.parameters())}]
    if arm in ("I1","I3"):
        params.append({"params":enc,"lr":cfg["joint_encoder_learning_rate"] if arm=="I3" else cfg["learning_rate"]})
    opt = torch.optim.AdamW(params,lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    cases = [cfg["overfit_session"]] if overfit else cfg["partition"]["training"]
    cache={}
    for sid in cases:
        r=samples[sid]
        xyz=r["xyz"]
        views=[(xyz,np.arange(len(xyz)))]
        if not overfit:
            for _ in range(3):
                loc,mask=augment(xyz,r["lane"],rng,vc)
                views.append((loc,np.flatnonzero(mask)))
        cache[sid]=[]
        for coords,ix in views:
            prep=prepare(r,coords,ix,cfg,rng,device)
            if arm in ("I2","I2S"):
                with torch.no_grad():
                    prep["cached"]=model.features(*prep["inputs"])
            cache[sid].append(prep)
    sid = cases[0] if overfit else cfg["partition"]["calibration"][0]
    cal = prepare(samples[sid],samples[sid]["xyz"],np.arange(len(samples[sid]["xyz"])),cfg,rng,device)
    history = []
    maximum = cfg["overfit_steps"] if overfit else cfg["max_steps"]
    folder = out/("overfit" if overfit else "models")/f"{arm}-{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    best_key=(-1.,-1.,-1000)
    best_step=0
    start=perf_counter()
    torch.cuda.reset_peak_memory_stats() if device=="cuda" else None
    fit_metrics=None
    for step in range(1,maximum+1):
        if (step-1)%len(cases)==0:
            order = rng.permutation(cases)
        use=cache[order[(step-1)%len(cases)]]
        batch=use[int(rng.integers(len(use)))]
        model.train()
        opt.zero_grad(set_to_none=True)
        cached=batch.get("cached")
        outputs=model(*batch["inputs"]) if cached is None else model.heads(cached)
        loss,parts=objective(model,outputs,batch,cfg)
        inspect=step in (1,6,84) or step%cfg["eval_interval"]==0
        update=inspect_update(model,loss,opt,step,inspect)
        if not inspect and step!=maximum:
            continue
        val=forward(model,cal["inputs"])
        decision=choose_decoder(val,cal["label"],cfg,short=True)
        key=calibration_key(decision["metrics"])
        if key > best_key:
            best_key,best_step=key,step
            torch.save(model.state_dict(),folder/"checkpoint.pt")
        fit_metrics=separation(outputs[0].detach().cpu().numpy(),batch["label"])
        record=dict(step=step,loss=float(loss.detach()),components=[float(v.detach()) for v in parts],update=update,
                    validation=decision,fit_embedding=fit_metrics,validation_embedding=separation(val[0],cal["label"]),
                    learning_rates=[x["lr"] for x in opt.param_groups])
        history.append(record)
        print(arm,seed,step, float(loss.detach()),list(key),fit_metrics,flush=True)
        if not overfit and step>=cfg["min_steps"] and step-best_step>=cfg["patience"]:
            break
    model.load_state_dict(torch.load(folder/"checkpoint.pt",map_location=device,weights_only=True))
    decision,trials=choose_decoder(forward(model,cal["inputs"]),cal["label"],cfg,candidates=True)
    write_json(folder/"history.json",history)
    review=decision["metrics"]
    ok=review["pair_F1"]>=cfg["overfit_minimum_same_pair_F1"] and review["scores"]["0.5"]["F1"]>=cfg["overfit_minimum_F1_at_050"]
    freeze(folder/"frozen.json",dict(arm=arm,seed=seed,steps=step,selected_step=best_step,selected=decision,trials=trials,
                                     target=sid,available_train=cases,seconds=perf_counter()-start,overfit_pass=bool(ok) if overfit else None,
                                     parameters=sum(x.numel() for x in model.parameters()),
                                     dataset_sha256=file_sha256(out/"dataset.json"),protocol_sha256=file_sha256(PROTOCOL),
                                     checkpoint_sha256=file_sha256(folder/"checkpoint.pt"),history_sha256=file_sha256(folder/"history.json"),
                                     peak_cuda_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
                                     pytorch=torch.__version__, numpy=np.__version__,
                                     training_source_sha256={name:file_sha256(Path(__file__).with_name(name)) for name in
                                         ("stage1_landmark_v6_train.py","stage1_landmark_v6_model.py",
                                          "stage1_landmark_v6_grouping.py","stage1_landmark_v51_model.py")}))
    if overfit and not ok:
        raise RuntimeError("Single-cloud association or instance matching gate failed")
    return review


def load_model(folder,cfg,device,out):
    m=sealed(folder/"frozen.json")
    check(out/"dataset.json",m["dataset_sha256"])
    check(PROTOCOL,m["protocol_sha256"])
    check(folder/"checkpoint.pt",m["checkpoint_sha256"])
    model=create(m["arm"],cfg,None,device)
    model.load_state_dict(torch.load(folder/"checkpoint.pt",map_location=device,weights_only=True))
    return model,m


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v51","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("stage",choices=("overfit","train"))
    parser.add_argument("--predict",action="store_true")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(2)
    cfg=read_json(PROTOCOL)
    if args.stage=="overfit":
        _,calibration=read_samples(args.source,args.out,{"calibration"},with_labels=True)
        calibrate_i0(calibration["s1365"],cfg,args.out)
        train(args.source,args.v51,args.out,"I1",61,args.device,overfit=True)
    else:
        receipt=sealed(args.out/"overfit/I1-61/frozen.json")
        check(args.out/"dataset.json",receipt["dataset_sha256"])
        if not receipt["overfit_pass"]:
            raise ValueError("Controlled overfit did not pass")
        for arm in cfg["seeds"]:
            for seed in cfg["seeds"][arm]:
                path=args.out/"models"/f"{arm}-{seed}"/"frozen.json"
                if path.exists():
                    sealed(path)
                else:
                    train(args.source,args.v51,args.out,arm,seed,args.device)

        if args.predict:
            from .stage1_landmark_v6_infer import infer
            infer(args.source,args.v51,args.out,args.device)
