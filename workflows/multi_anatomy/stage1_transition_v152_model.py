"""Fit the matched image-only transition pilot and seal its predictions."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_transition_v152_data import PIXEL_MM, SHAPE, SPEC, V150, transform

ARMS = ("C1","C2")
HEATMAP_SIGMA_PX = read_json(SPEC)["heatmap_sigma_mm"]/PIXEL_MM


def block(in_ch,out_ch):
    return nn.Sequential(nn.Conv2d(in_ch,out_ch,3,padding=1),nn.GroupNorm(4,out_ch),nn.SiLU(),
                         nn.Conv2d(out_ch,out_ch,3,padding=1),nn.GroupNorm(4,out_ch),nn.SiLU())


class Transition(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.first=block(channels,16)
        self.second=block(16,24)
        self.deep=block(24,32)
        self.decoder=block(32+16,16)
        self.heat=nn.Conv2d(16,2,1)
        self.detection=nn.Linear(64,1)

    def forward(self, images):
        x=self.first(F.avg_pool2d(images.float()/255.,2))
        y=self.deep(F.avg_pool2d(self.second(F.avg_pool2d(x,2)),2))
        cls=self.detection(torch.cat((y.mean((-1,-2)),y.amax((-1,-2))),1))[:,0]
        heat=self.heat(self.decoder(torch.cat((x,F.interpolate(y,size=x.shape[-2:],mode="bilinear",align_corners=False)),1)))
        return cls.float(),heat.float()


def grid(device):
    y,x=torch.meshgrid(torch.arange(SHAPE[0]//2,device=device)*2.+.5,
                       torch.arange(SHAPE[1]//2,device=device)*2.+.5,indexing="ij")
    return torch.stack((x,y),-1).reshape(-1,2)


def targets(uv, xy):
    scale=HEATMAP_SIGMA_PX
    return torch.softmax(-torch.sum((uv[:,:,None]-xy)**2,-1)/ (2*scale**2),-1)


def losses(logits,heat,labels,uv,xy,weight):
    det=F.binary_cross_entropy_with_logits(logits,labels.float())
    positive=labels>0
    if torch.any(positive):
        truth=targets(uv[positive],xy)
        loc=-(truth*torch.log_softmax(heat[positive].flatten(2),dim=-1)).sum(-1).mean()
    else:
        loc=0.*heat.mean()
    return det+weight*loc,det,loc


def load_case(out,sid,supervision=True):
    in_path=out/"public"/f"{sid}.npz"
    check(in_path,sealed(in_path.with_suffix(".json"))["sha256"])
    a=npz(in_path)
    if supervision:
        ref=out/"annotations"/f"{sid}.npz"
        check(ref,sealed(ref.with_suffix(".json"))["sha256"])
        a.update(npz(ref))
    return a


def batch_images(a,ix,arm):
    return a["images"][ix,None] if arm=="C1" else a["images"][a["windows"][ix]]


def pool_cases(data):
    result=[]
    for a in data:
        q=a["category"]
        okay=a["windows"][:,0]>=0
        options=[np.flatnonzero(okay&mask) for mask in (q==1,(q>=2)&(q<=3),q>=4)]
        fallback=np.flatnonzero(okay&(q!=0))
        result.append([ix if len(ix) else fallback for ix in options])
    return result


def sample_batch(rng,pool,n):
    samples=[(int(i),int(rng.choice(pool[i][j]))) for i,j in zip(rng.integers(len(pool),size=n),
                                                              rng.integers(3,size=n),strict=True)]
    return samples


def device_card():
    if not torch.cuda.is_available():
        raise RuntimeError("The approved GPU runtime did not expose CUDA")
    p=torch.cuda.get_device_properties(0)
    return {"name":p.name,"total_memory_bytes":p.total_memory,"torch":torch.__version__,"cuda":torch.version.cuda}


def validation(model,data,arm,xy,device,weight):
    model.eval()
    totals=[]
    with torch.inference_mode():
        for a in data:
            ids=np.flatnonzero((a["category"]!=0)&(a["windows"][:,0]>=0))
            values=[]
            for ix in np.array_split(ids,max(1,len(ids)//64+1)):
                if not len(ix):
                    continue
                x=torch.as_tensor(batch_images(a,ix,arm),device=device)
                labels=torch.as_tensor(a["category"][ix]==1,device=device)
                uv=torch.as_tensor(a["uv"][ix],device=device,dtype=torch.float32)
                y,h=model(x)
                values.append([len(ix),int(labels.sum()),*(float(z) for z in losses(y,h,labels,uv,xy,weight))])
            if values:
                b=np.asarray(values)
                totals.append([np.average(b[:,2],weights=b[:,0]),np.average(b[:,3],weights=b[:,0]),
                               np.average(b[b[:,1]>0,4],weights=b[b[:,1]>0,1]) if np.any(b[:,1]) else None])
    return {"objective":float(np.mean([x[0] for x in totals])),
            "classification":float(np.mean([x[1] for x in totals])),
            "heatmap":float(np.mean([x[2] for x in totals if x[2] is not None])),
            "anatomies":len(totals)}


def train(out,arm):
    seal=sealed(out/"supervision_gate.json")
    if not seal["passed"]:
        raise ValueError("The fitting-side supervision gate failed")
    split=sealed(out/"split.json")
    cfg=read_json(SPEC)
    check(SPEC,split["protocol_sha256"])
    data=[load_case(out,s) for s in split["train"]]
    calibration=[load_case(out,s) for s in split["calibration"]]
    options=pool_cases(data)
    if any(not len(x) for case in options for x in case):
        raise ValueError("A training case has no supervised complete windows")
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark=False
    device=torch.device("cuda")
    gpu=device_card()
    net=Transition(1 if arm=="C1" else 5).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg["learning_rate"],weight_decay=1e-4)
    xy=grid(device)
    rng=np.random.default_rng(cfg["seed"])
    digest=hashlib.sha256()
    class_counts={s:0 for s in split["train"]}
    history=[]
    val=[]
    started=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(1,cfg["steps"]+1):
        net.train()
        which=sample_batch(rng,options,cfg["batch"])
        digest.update(np.asarray(which,dtype="<i4").tobytes())
        for i,j in which:
            class_counts[split["train"][i]]+=1
        x=torch.as_tensor(np.stack([batch_images(data[i],np.array([j]),arm)[0] for i,j in which]),device=device)
        label=torch.as_tensor([data[i]["category"][j]==1 for i,j in which],device=device)
        uv=torch.as_tensor(np.asarray([data[i]["uv"][j] for i,j in which]),device=device,dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            logits,h=net(x)
        objective,det,loc=losses(logits,h,label,uv,xy,cfg["heatmap_weight"])
        if not torch.isfinite(objective):
            raise ValueError("Nonfinite optimization objective")
        objective.backward()
        opt.step()
        history.append([step,float(objective),float(det),float(loc),int(label.sum())])
        if step%250==0 or step==cfg["steps"]:
            y=validation(net,calibration,arm,xy,device,cfg["heatmap_weight"])
            val.append({"step":step,**y})
            print(arm,step,history[-1],y,flush=True)
    dest=out/"models"/arm
    dest.mkdir(parents=True,exist_ok=True)
    checkpoint=dest/"checkpoint.pt"
    torch.save(net.state_dict(),checkpoint)
    receipt(dest/"training.json",{"checkpoint_sha256":file_sha256(checkpoint),"training_anatomies":split["train"],
            "calibration_anatomies":split["calibration"],"draw_sha256":digest.hexdigest(),"examples":sum(class_counts.values()),
            "exposures_by_anatomy":class_counts,"image_exposures":sum(class_counts.values())*(1 if arm=="C1" else 5),
            "steps":cfg["steps"],"parameters":sum(v.numel() for v in net.parameters()),
            "peak_gpu_bytes":torch.cuda.max_memory_allocated(),"seconds":perf_counter()-started,"gpu":gpu,
            "protocol_sha256":file_sha256(SPEC),"seed":cfg["seed"],"train_loss":history,"calibration_loss":val})


def predict_arm(out,arm,role):
    split=sealed(out/"split.json")
    if role=="held":
        policy=sealed(out/"policy.json")
        check(out/"models"/arm/"checkpoint.pt",policy["arms"][arm]["checkpoint_sha256"])
    else:
        policy=None
    path=out/"models"/arm
    check(path/"checkpoint.pt",sealed(path/"training.json")["checkpoint_sha256"])
    device=torch.device("cuda")
    model=Transition(1 if arm=="C1" else 5).to(device)
    model.load_state_dict(torch.load(path/"checkpoint.pt",map_location=device,weights_only=True))
    model.eval()
    xy=grid(device)
    torch.set_num_threads(2)
    for sid in split[role]:
        a=load_case(out,sid,False)
        ids=np.arange(len(a["frame"])) if arm=="C1" else np.flatnonzero(a["windows"][:,0]>=0)
        uv=np.full((len(a["frame"]),2,2),np.nan)
        local=np.full((len(a["frame"]),2),np.nan)
        logit=np.full(len(a["frame"]),np.nan)
        heatmaps=[]
        with torch.inference_mode():
            for ix in np.array_split(ids,max(1,len(ids)//48+1)):
                if not len(ix):
                    continue
                x=torch.as_tensor(batch_images(a,ix,arm),device=device)
                scores,heat=model(x)
                prob=torch.softmax(heat.flatten(2),-1)
                peak=prob.argmax(-1)
                center=xy[peak]
                within=torch.linalg.vector_norm((xy-center[:,:,None])*PIXEL_MM,dim=-1)<=4.
                local[ix]=(prob*within).sum(-1).cpu().numpy()
                uv[ix]=center.cpu().numpy()
                logit[ix]=scores.sigmoid().cpu().numpy()
                if role=="held":
                    scaled=(prob/prob.amax(-1,keepdim=True)).pow(.5)
                    heatmaps.append(torch.round(scaled*255).to(torch.uint8).reshape(heat.shape).cpu().numpy())
        f=out/"predictions"/role/arm/f"{sid}.npz"
        panels=np.concatenate(heatmaps) if heatmaps else np.empty((0,2,*[v//2 for v in SHAPE]),np.uint8)
        stamp=emit(f,frame=a["frame"],score=logit,uv=uv,concentration=local,inferred=ids,heatmaps=panels)
        receipt(f.with_suffix(".json"),{"sha256":stamp,"checkpoint_sha256":file_sha256(path/"checkpoint.pt"),
                    "public_sha256":sealed(out/"public"/f"{sid}.json")["sha256"],"total_rows":len(a["frame"]),
                    "inferred":len(ids),"policy_sha256":file_sha256(out/"policy.json") if policy else None})
        print("inferred",role,arm,sid,len(ids),flush=True)


def projected(a,uv):
    return np.stack([transform(v,o,r) for v,o,r in zip(uv,a["origin"],a["basis"],strict=True)])


def observation_filter(prediction,threshold,cfg):
    gap=np.linalg.norm(prediction["uv"][:,0]-prediction["uv"][:,1],axis=-1)*PIXEL_MM
    lower,upper=cfg["margin_distance_mm"]
    return ((prediction["score"]>=threshold)&(np.min(prediction["concentration"],axis=1)>=cfg["minimum_peak_mass"])
            &(gap>=lower)&(gap<=upper))


def aggregate_landmark(a,prediction,threshold,cfg):
    accepted=observation_filter(prediction,threshold,cfg)
    ids=np.flatnonzero(accepted)
    plan=cfg["aggregation"]
    detail={"accepted":ids,"reason":"insufficient accepted detections"}
    if len(ids)<plan["minimum_detections"]:
        return detail
    pairs=projected({k:a[k][ids] for k in ("origin","basis")},prediction["uv"][ids])
    xyz=pairs.mean(1)
    lane=a["lane"][ids]
    close=(cdist(xyz[:,[0,2]],xyz[:,[0,2]])<=plan["axial_depth_radius_mm"]) & (
           np.abs(xyz[:,None,1]-xyz[None,:,1])<=plan["lateral_radius_mm"])
    count=np.sum(close,axis=1)
    independent=np.array([len(np.unique(lane[row])) for row in close])
    winner=max(range(len(ids)),key=lambda i:(independent[i],count[i],prediction["score"][ids[i]]))
    keep=close[winner]
    if independent[winner]<plan["minimum_lanes"] or count[winner]<plan["minimum_detections"]:
        return {**detail,"reason":"no multi-lane consistent cluster","pairs_mm":pairs}
    # Distant modes remain distinct even when each is individually confident.
    distant=np.flatnonzero(~keep)
    for i in distant:
        outside=close[i]&~keep
        if len(np.unique(lane[outside]))>=max(plan["minimum_lanes"],
                plan["competing_support_fraction"]*independent[winner]) and outside.sum()>=plan["minimum_detections"]:
            return {**detail,"reason":"competing separated modes","pairs_mm":pairs}
    lane_centers=np.array([np.median(xyz[keep&(lane==k)],axis=0) for k in np.unique(lane[keep])])
    center=np.median(lane_centers,axis=0)
    return {**detail,"reason":"accepted landmark","center_mm":center,
            "dispersion_mm":np.median(np.abs(lane_centers-center),axis=0),"pairs_mm":pairs,
            "lane_centers_mm":lane_centers,"cluster_frames":ids[keep]}


def calibrate(root,out,arms_to_fit=ARMS):
    d=sealed(out/"split.json")
    cfg=read_json(SPEC)
    models={arm:sealed(out/"models"/arm/"training.json") for arm in arms_to_fit}
    if len({m["draw_sha256"] for m in models.values()})!=1:
        raise ValueError("The C1 and C2 optimization sample streams differ")
    landmark_source=root/V150/"observability"
    extent=np.median([sealed(landmark_source/s/"inventory.json")["reference_support"]["half_extent_robot_mm"]
                      for s in d["train"]],axis=0)
    arms={}
    for arm in arms_to_fit:
        loaded={}
        threshold_trials={}
        for sid in d["calibration"]:
            a=load_case(out,sid)
            f=out/"predictions"/"calibration"/arm/f"{sid}.npz"
            check(f,sealed(f.with_suffix(".json"))["sha256"])
            loaded[sid]=(a,npz(f))
        for level in cfg["classification_thresholds"]:
            f1=[]
            for a,p in loaded.values():
                q=(a["windows"][:,0]>=0)&(a["category"]!=0)
                r=p["score"]>=level
                t=a["category"]==1
                f1.append(2*int(np.sum(q&r&t))/max(1,int(np.sum(q&r)+np.sum(q&t))))
            threshold_trials[str(level)]=float(np.mean(f1))
        threshold=max(cfg["classification_thresholds"],key=lambda t:(threshold_trials[str(t)],t))
        evidence={}
        for sid,(a,p) in loaded.items():
            pred=aggregate_landmark(a,p,threshold,cfg)
            if "center_mm" in pred:
                r=sealed(landmark_source/sid/"inventory.json")["reference_support"]
                pred["signed_error_mm"]=np.array(pred["center_mm"])-r["center_robot_mm"]
            evidence[sid]={k:v for k,v in pred.items() if k in ("reason","center_mm","signed_error_mm","dispersion_mm")}
        arms[arm]={"threshold":threshold,"validation_macro_F1":threshold_trials,"calibration_landmarks":evidence,
                   "checkpoint_sha256":models[arm]["checkpoint_sha256"]}
    receipt(out/"policy.json",{"arms":arms,"fitting_extent_robot_mm":extent,"calibration":d["calibration"],
        "uncertainty":"fixed diagnostic longitudinal radii; four anatomy calibration cases",
        "protocol_sha256":file_sha256(SPEC),"split_sha256":file_sha256(out/"split.json")})


def finish_inference(out,arms_to_fit=ARMS):
    cases={}
    d=sealed(out/"split.json")
    for arm in arms_to_fit:
        cases[arm]={}
        for sid in d["held"]:
            f=out/"predictions/held"/arm/f"{sid}.npz"
            check(f,sealed(f.with_suffix(".json"))["sha256"])
            cases[arm][sid]=file_sha256(f.with_suffix(".json"))
    receipt(out/"inference_freeze.json",{"cases":cases,"policy_sha256":file_sha256(out/"policy.json")})


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root",type=Path)
    arg.add_argument("out",type=Path)
    arg.add_argument("stage",choices=("train","calibration","calibrate","held","freeze"))
    arg.add_argument("--arm",choices=ARMS)
    a=arg.parse_args()
    if a.stage=="train":
        train(a.out,a.arm)
    elif a.stage=="calibrate":
        calibrate(a.root,a.out)
    elif a.stage=="freeze":
        finish_inference(a.out)
    else:
        predict_arm(a.out,a.arm,a.stage)
