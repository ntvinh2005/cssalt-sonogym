"""Train the locked arms and seal actor-only predictions before scoring."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_v5_model import CONFIG as V5_CONFIG, dataset, load_frozen, locations_for_robustness, predict_probability
from .stage1_landmark_v51_model import batch_inputs, hierarchy, network
from .stage1_landmark_v51_train import CONFIG, train


def enabled(out):
    validate_seal(out/"dataset.json")
    d=read_json(out/"dataset.json")
    for name in ("TP","SAP","SP","Sacrum"):
        if d["readiness"][name]["status"]!="READY FOR PILOT":
            raise ValueError(f"Original class failed the supervision gate: {name}")
    for arm in ("historical","balanced"):
        path=out/"overfit"/f"{arm}-61"/"frozen.json"
        validate_seal(path)
        receipt=read_json(path)
        if receipt["selected_macro_F1"]<.95:
            raise ValueError(f"{arm} single-cloud overfit did not reach 95%")
    result=["R0","R1","R2"]
    cf=read_json(CONFIG)
    ratios=[r["ratio_p90_p10"] for k,r in d["region_imbalance"].items() if k!="Other"]
    if max(ratios)>cf["region_balance_if_p90_p10_exceeds"]:
        result.append("R2-region")
    if d["readiness"]["Other"]["status"]=="READY FOR PILOT":
        result.extend(("E0","E1","E2"))
    return result


def frozen(path,out,device):
    validate_seal(path/"frozen.json")
    meta=read_json(path/"frozen.json")
    if meta["checkpoint_sha256"]!=file_sha256(path/"checkpoint.pt") or meta["config_sha256"]!=file_sha256(CONFIG):
        raise ValueError("Recovery checkpoint receipt changed")
    if meta["revised_dataset_sha256"] and meta["revised_dataset_sha256"]!=file_sha256(out/"dataset.json"):
        raise ValueError("Revised label dataset changed")
    model=network(meta["arm"],read_json(CONFIG)).to(device)
    model.load_state_dict(torch.load(path/"checkpoint.pt",map_location=device,weights_only=True))
    return model,meta


def forward(model,arm,xyz,cfg,v5cfg,device):
    t=perf_counter()
    model.eval()
    with torch.no_grad():
        if arm=="V5-S1":
            return {"probability":predict_probability(model,batch_inputs("E0",xyz,cfg,v5cfg,device))},perf_counter()-t
        logits=model(*batch_inputs(arm,xyz,cfg,v5cfg,device))
        if arm=="E2":
            return {"probability":hierarchy(logits).cpu().numpy(),"coarse_probability":logits[:,:2].softmax(1).cpu().numpy(),
                    "fine_probability":logits[:,2:].softmax(1).cpu().numpy()},perf_counter()-t
        return {"probability":logits.softmax(1).cpu().numpy()},perf_counter()-t


def predict(source,v5,out,device):
    cfg,v5cfg=read_json(CONFIG),read_json(V5_CONFIG)
    _,_,samples=dataset(source,v5,{"evaluation","training","calibration"},labels=False)
    arms={}
    for d in sorted((out/"models").glob("*/frozen.json")):
        validate_seal(d.parent/"frozen.json")
        arms[d.parent.name]=read_json(d)
    assert all(x in {v["arm"] for v in arms.values()} for x in enabled(out))
    best=max((a for a in arms if arms[a]["arm"].startswith("R")),key=lambda a:arms[a]["selected_macro_F1"])
    sample_ids=[s for s,r in samples.items() if r["entry"]["role"]=="evaluation"]
    outp=out/"predictions"
    outp.mkdir(exist_ok=True)
    result={}
    for key in [*arms,"V5-S1"]:
        if key=="V5-S1":
            model,_,meta=load_frozen(v5,v5/"models/S1-61",device)
            arm=key
        else:
            model,meta=frozen(out/"models"/key,out,device)
            arm=meta["arm"]
        sessions={}
        keep_ids=sample_ids+["s0010","s1365"] if key in {best,"V5-S1","E1-61","E2-61"} else sample_ids
        for sid in keep_ids:
            rec=samples[sid]
            xyz=rec["xyz"]
            data,seconds=forward(model,arm,xyz,cfg,v5cfg,device)
            if key in {best,"V5-S1"} and sid in sample_ids:
                for name,(new,i) in locations_for_robustness(xyz,rec["lane"],cfg["overfit_seed"]).items():
                    perturbed,_=forward(model,arm,new,cfg,v5cfg,device)
                    data[name]=perturbed["probability"];data[name+"_indices"]=i
            path=outp/f"{key}-{sid}.npz"
            np.savez_compressed(path,**data)
            sessions[sid]={"sha256":file_sha256(path),"seconds":seconds}
        result[key]={"sessions":sessions,"checkpoint_sha256":meta["checkpoint_sha256"],"threshold":meta["threshold"],
                     "frozen_receipt_sha256":file_sha256((v5/"models/S1-61" if key=="V5-S1" else out/"models"/key)/"frozen.json")}
    path=out/"prediction_seal.json"
    write_json(path,{"selected_recovery_for_robustness":best,"arms":result,"selection":"s1365 calibration macro F1 among R arms",
                     "source_clouds_sha256":file_sha256(v5/"inventory.json")})
    write_seal(path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v5","out"):
        p.add_argument(k,type=Path)
    p.add_argument("stage",choices=("train","predict","all"))
    p.add_argument("--arms",nargs="*")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    torch.set_num_threads(2)
    if a.stage in {"train","all"}:
        gate=enabled(a.out)
        cfg=read_json(CONFIG)
        for arm in gate:
            if a.arms and arm not in a.arms:continue
            for seed in cfg["seeds"][arm]:
                receipt=a.out/"models"/f"{arm}-{seed}"/"frozen.json"
                if receipt.is_file():
                    validate_seal(receipt)
                    continue
                train(a.source,a.v5,a.out,arm,seed,a.device)
    if a.stage in {"predict","all"}:
        predict(a.source,a.v5,a.out,a.device)
