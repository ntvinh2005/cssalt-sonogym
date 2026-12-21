"""Rebuild measured clouds without any fitted ancestor shared with the 44-case domain."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, sealed, verified
from workflows.multi_anatomy.stage1_learned_surface import decode
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet, raw_cloud
from workflows.multi_anatomy.stage1_model_a_v3 import configuration
from workflows.multi_anatomy.stage1_multilane_clouds import fuse
from workflows.multi_anatomy.stage1_landmark_v6_data import fusion_membership


SEED = 42017
STEPS = 384
BATCH = 16
THRESHOLD = .45
PUBLIC_RAY = ("frame", "lane", "origin", "basis")


def write(path, receipt):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def inventory(args):
    v4, historical = args.v4,args.historical
    roster = sealed(v4/"cohort.json")
    train = roster["new_training"]
    valid = sorted(sealed(historical/"stage1-model-a-v3-20261211/dataset.json")["cases"])
    reserve = json.loads(args.reserve.read_text())
    # A metadata-only manifest. This audit may never follow paths to reserved anatomy data.
    candidates = reserve["ids"] if isinstance(reserve,dict) else reserve
    protected = {r if isinstance(r,str) else r["case_id"] for r in candidates}
    assert len(train)==len(set(train))==28 and len(valid)==44 and len(protected)==12
    if set(train)&(set(valid)|protected) or set(valid)&protected:
        raise ValueError("Fitting or scoring reaches a sealed study")
    provenance = v4/"provenance/anatomy_inventory.json"
    index = {x["case_id"]:x for x in sealed(provenance)["accepted"]}
    known = sealed(historical/"stage1-model-b-v10-1-20261207/dependency_audit.json")
    for field in ("ct_sha256","normalized_ct_fingerprint","l5_fingerprint"):
        keys=[index[s][field] for s in train]
        if len(set(keys))!=28 or None in keys:
            raise ValueError("Missing or duplicate expansion anatomy fingerprint")
    if any(index[s]["ct_sha256"] in known["raw_ct_sha256"] or
           index[s]["l5_fingerprint"] in known["canonical_l5_fingerprints"] or index[s]["reasons"] for s in train):
        raise ValueError("An expansion anatomy matches a known historical study/fingerprint")
    assets={}
    ready=sealed(v4/"fit_pass.json")
    verified(v4/"cohort.json",ready["cohort_sha256"])
    for case in sorted(train):
        folder=v4/"banks/fit"/case
        bank=folder/"seal.json"
        verified(bank,ready["cases"][case])
        card=sealed(bank)
        assets[case]={x:verified(folder/x,card["files"][x]) for x in ("original.npy","targets_original.npy")}
    stats=dict(fit=sorted(train),eligible=valid,reserve_count=len(protected),direct_fit_intersection=0,
               sampled_ct_or_l5_collision_with_known_prior=0,provider_patient_crosswalk_available=False,
               provenance_sha256=digest(provenance),reserve_manifest_sha256=digest(args.reserve),
               outcome_datasets_sha256=digest(historical/"stage1-model-a-v3-20261211/dataset.json"),
               artifacts=assets)
    write(args.out/"inventory.json",stats)
    print("FROZEN INVENTORY",len(train),len(valid),len(protected),flush=True)
    return stats


def load_inventory(args):
    p=args.out/"inventory.json"
    if not p.is_file():
        raise FileNotFoundError("Run verified inventory first")
    return json.loads(p.read_text())


def fit(args):
    start=perf_counter()
    meta=load_inventory(args)
    roster=meta["fit"]
    banks=[]
    for case in roster:
        base=args.v4/"banks/fit"/case
        names=("original.npy","targets_original.npy")
        for name in names:
            verified(base/name,meta["artifacts"][case][name])
        x,y=(np.load(base/name,mmap_mode="r") for name in names)
        if x.shape!=(len(x),1,200,150) or y.shape!=(len(x),150) or not len(x):
            raise ValueError(f"Invalid simulator bank for {case}: {x.shape}, {y.shape}")
        banks.append((x,y))
    path=args.out/"scratch.pt"
    record=args.out/"scratch_receipt.json"
    if record.exists():
        stamp=json.loads(record.read_text())
        verified(path,stamp["checkpoint_sha256"])
        return
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    model=WideSurfaceUNet().cuda().train()
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS)
    seen=Counter()
    label_counts=Counter()
    losses=[]
    for i in range(STEPS):
        bank_idx=rng.integers(len(roster),size=BATCH)
        items=[]
        for idx in bank_idx:
            x,y=banks[idx]
            k=rng.integers(len(y))
            seen[roster[idx]]+=1
            items.append((x[k],y[k]))
        x,y=(np.stack(z) for z in zip(*items,strict=True))
        if not (np.isin(y[y<0],(-100,)).all() and y.max()<=200):
            raise ValueError("Incorrect depth/NONE sentinel")
        label_counts.update(positive=int(((y>=0)&(y<200)).sum()),none=int((y==200).sum()),ignore=int((y==-100).sum()))
        logits=model(torch.as_tensor(x,device="cuda",dtype=torch.float32))
        cost=F.cross_entropy(logits,torch.as_tensor(y,device="cuda",dtype=torch.long),ignore_index=-100)
        if not cost.isfinite():
            raise ValueError("Nonfinite detector fitting loss")
        opt.zero_grad(set_to_none=True)
        cost.backward()
        opt.step()
        scheduler.step()
        losses.append(float(cost.detach()))
        if i%64==63:
            print("SCRATCH",i+1,float(np.mean(losses[-64:])),flush=True)
    torch.save(model.state_dict(),path)
    write(record,dict(checkpoint_sha256=digest(path),fitting=roster,fitted_ancestors=[],
                      inventory_sha256=digest(args.out/"inventory.json"),seed=SEED,optimizer_updates=STEPS,exposures=seen,
                      label_counts=label_counts,losses=losses,seconds=perf_counter()-start,threshold=THRESHOLD))


@torch.inference_mode()
def replay(args):
    meta=load_inventory(args)
    historical=args.historical/"stage1-model-a-v3-20261211"
    verified(historical/"dataset.json",meta["outcome_datasets_sha256"])
    dataset=sealed(historical/"dataset.json")["cases"]
    if args.detector=="scratch":
        checkpoint=args.out/"scratch.pt"
        seal=args.out/"scratch_receipt.json"
        receipt_=json.loads(seal.read_text())
        expected=receipt_["checkpoint_sha256"]
        if set(receipt_["fitting"])&set(meta["eligible"]):
            raise ValueError("Detector fitted on anatomy outcome cases")
        model=WideSurfaceUNet().cuda().eval()
        actor=lambda x:model(x)
    else:
        import importlib
        module=importlib.import_module(args.dual_loader)
        model,actor,expected,checkpoint,seal=module.load_simulator_actor(args.out.parent)
    verified(checkpoint,expected)
    model.load_state_dict(torch.load(checkpoint,map_location="cuda",weights_only=True))
    config=configuration()
    if config["voxel_mm"]!=1.5:
        raise ValueError("Prior fusion scale changed")
    for case in meta["eligible"]:
        dest=args.out/args.detector/"measured"/case
        save=dest/"actor.json"
        source=historical/"supervision"/case
        for name in ("rays.npz","images.npy"):
            verified(source/name,dataset[case]["files"][name])
        if save.exists():
            prev=json.loads(save.read_text())
            if prev["checkpoint_sha256"]!=expected:
                raise ValueError("Different model for sealed observations")
            verified(dest/"observations.npz",prev["observations_sha256"])
            continue
        dest.mkdir(parents=True,exist_ok=True)
        images=np.load(source/"images.npy",mmap_mode="r")
        with np.load(source/"rays.npz",allow_pickle=False) as f:
            public={k:f[k] for k in PUBLIC_RAY}
        if len(images)!=len(public["frame"]) or len(set(public["frame"]))!=len(images):
            raise ValueError("Measured inputs contain missing or repeated immutable frame indices")
        preds=[]
        for start in range(0,len(images),32):
            batch=torch.as_tensor(np.array(images[start:start+32],dtype=np.float32),device="cuda")
            estimate=decode(actor(batch).float().softmax(dim=1),2)
            preds.append([v.cpu().numpy() for v in estimate])
        raw=raw_cloud(public,[np.concatenate(a) for a in zip(*preds,strict=True)],THRESHOLD,config,adaptive=False)
        fused=fuse(raw,1.5) if len(raw["xyz_mm"]) else dict(xyz_mm=np.empty((0,3),np.float32))
        m=fusion_membership(raw,fused,1.5) if len(raw["xyz_mm"]) else np.empty(0,dtype=np.int64)
        n=len(fused["xyz_mm"])
        conf=np.zeros(n,dtype=np.float32)
        np.maximum.at(conf,m,raw["score"])
        counts=np.bincount(m,minlength=n)
        pairs=np.unique(np.column_stack((m,raw["lane"])),axis=0)
        lanes=np.bincount(pairs[:,0],minlength=n)
        xyz=fused["xyz_mm"]
        path=dest/"observations.npz"
        np.savez_compressed(path,xyz=xyz,vertex=np.arange(n),vertex_confidence=conf,vertex_lanes=lanes,
                            vertex_observations=counts,raw_to_fused=m,**{f"raw_{key}":value for key,value in raw.items()})
        write(save,dict(case=case,detector=args.detector,checkpoint_sha256=expected,fit_receipt_sha256=digest(seal),
                        observations_sha256=digest(path),frame_input_sha256=dataset[case]["files"],
                        frames=len(images),points=n,raw=len(m),threshold=THRESHOLD,fusion_mm=1.5))
        print("MEASURED",args.detector,case,len(images),len(m),n,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("inventory","fit","replay"))
    for name in ("v4","historical","out","reserve"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--detector",choices=("scratch","dual"),default="scratch")
    parser.add_argument("--dual-loader",default="experiments.multi_anatomy.stage1_v42.lineage.dual")
    args=parser.parse_args()
    torch.set_num_threads(1)
    {"inventory":inventory,"fit":fit,"replay":replay}[args.stage](args)


if __name__=="__main__":
    main()
