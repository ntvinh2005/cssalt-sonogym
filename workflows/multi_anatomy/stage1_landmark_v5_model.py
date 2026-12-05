"""Fit and run semantic classifiers on public measured vertices."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_v2_model import neighborhood_features
from .stage1_multilane_clouds import read_cloud

CONFIG = Path("experiments/multi_anatomy/stage1_model_b_v5/training.json")


def mlp(*widths):
    layers=[]
    for a,b in zip(widths,widths[1:]):
        layers.extend((nn.Linear(a,b),nn.LayerNorm(b),nn.GELU()))
    return nn.Sequential(*layers)


def build_graph(xyz,cfg):
    ranks=np.asarray(cfg["neighbor_ranks"])
    distance,index=cKDTree(xyz).query(xyz,k=np.minimum(ranks,len(xyz)).tolist(),workers=1)
    return np.minimum(index,len(xyz)-1).astype(np.int32),distance.astype(np.float32)


class GeometryEncoder(nn.Module):
    def __init__(self, n_classes, radii):
        super().__init__()
        self.radii=radii
        self.near=mlp(4,28,32)
        self.middle=mlp(68,48,48)
        self.far=mlp(100,64,64)
        self.join=mlp(144,96)
        self.context=mlp(288,96,56)
        self.out=nn.Linear(56,n_classes)

    def forward(self, xyz, index, distances):
        offsets = xyz[index] - xyz[:,None]
        relation = torch.cat((offsets,torch.linalg.vector_norm(offsets,dim=-1,keepdim=True)),dim=-1)
        radius_a,radius_b,radius_c = self.radii

        def pool(values, radius):
            return values.masked_fill(distances[...,None]>radius,-torch.inf).amax(1)

        a=pool(self.near(relation/radius_a),radius_a)
        b=pool(self.middle(torch.cat((a[:,None].expand(-1,index.shape[1],-1),a[index]-a[:,None],
                                     relation/radius_b),dim=-1)),radius_b)
        c=pool(self.far(torch.cat((b[:,None].expand(-1,index.shape[1],-1),b[index]-b[:,None],
                                  relation/radius_c),dim=-1)),radius_c)
        x=self.join(torch.cat((a,b,c),dim=-1))
        context=torch.cat((x,x.mean(0).expand_as(x),x.amax(0).expand_as(x)),dim=-1)
        return self.out(self.context(context))


class PointClassifier(nn.Module):
    def __init__(self, inputs, n_classes):
        super().__init__()
        self.encode=mlp(inputs,48,64,64)
        self.context=mlp(192,96,56)
        self.out=nn.Linear(56,n_classes)

    def forward(self, x):
        h=self.encode(x)
        return self.out(self.context(torch.cat((h,h.mean(0).expand_as(h),h.amax(0).expand_as(h)),dim=-1)))


def architecture(arm,classes,cfg):
    if arm in {"S2","S2-common","S3"}:
        return GeometryEncoder(len(classes),cfg["edge_radii_mm"])
    return PointClassifier(3 if arm=="S0" else 13*len(cfg["statistical_radii_mm"]),len(classes))


def prepare(arm,xyz,cfg,device):
    centered = (xyz.astype(np.float64)-xyz.mean(0,dtype=np.float64)).astype(np.float32)
    def tensor(x):
        return torch.as_tensor(x,device=device)
    if arm=="S0":
        return (tensor(centered/50),)
    if arm=="S1":
        return (tensor(neighborhood_features(centered,cfg["statistical_radii_mm"])),)
    i,d=build_graph(centered,cfg)
    return tensor(centered),tensor(i).long(),tensor(d)


def mask_targets(target,classes):
    labels=np.full(len(target),-1,np.int64)
    for i,c in enumerate(classes):
        labels[target==c]=i
    return labels


def confusion(truth,pred,n):
    keep=truth>=0
    return np.bincount(truth[keep]*(n+1)+np.where(pred[keep]<0,n,pred[keep]),minlength=n*(n+1)).reshape(n,n+1)


def metrics(matrix):
    classes={}
    m=np.asarray(matrix)
    for i in range(len(m)):
        tp=m[i,i]
        n=m[i].sum()
        accepted=m[:,i].sum()
        def rate(a,b):
            return float(a/b) if b else None
        classes[i]={"true":int(n),"predicted":int(accepted),"correct":int(tp),
                    "precision":rate(tp,accepted),"recall":rate(tp,n),"F1":rate(2*tp,n+accepted),
                    "IoU":rate(tp,n+accepted-tp)}
    result={"confusion":m.tolist(),"classes":classes,"known":int(m.sum()),"accepted":int(m[:,:-1].sum())}
    for name,key in (("macro_F1","F1"),("mIoU","IoU"),("balanced_accuracy","recall")):
        vals=[c[key] for c in classes.values() if c[key] is not None]
        result[name]=float(np.mean(vals)) if vals else None
    return result


def dataset(source,out,roles,labels=True):
    for path in (out/"inventory.json",out/"readiness.json"):
        validate_seal(path)
    data,gate=(read_json(out/f"{name}.json") for name in ("inventory","readiness"))
    if gate["inventory_sha256"] != file_sha256(out/"inventory.json"):
        raise ValueError("The sealed readiness decision refers to a different dataset")
    sessions={}
    for session,entry in data["sessions"].items():
        if entry["role"] not in roles:
            continue
        cloudfile=source/"actor"/session/"A_fused.npz"
        if file_sha256(cloudfile) != entry["cloud_sha256"]:
            raise ValueError(f"{session}: changed measured input")
        cloud=read_cloud(cloudfile)
        annotation={}
        if labels:
            path=out/"labels"/f"{session}.npz"
            if file_sha256(path) != entry["labels_sha256"]:
                raise ValueError(f"{session}: changed semantic label file")
            with np.load(path,allow_pickle=False) as z:
                annotation={k.removeprefix("fused_"):z[k] for k in z.files if k.startswith("fused_")}
        sessions[session]={"xyz":cloud["xyz_mm"],"lane":cloud["lane"],"entry":entry,**annotation}
    return data,gate,sessions


def augment(xyz,lane,rng,cfg):
    keep = rng.random(len(xyz)) >= cfg["random_dropout"]
    if rng.random() < cfg["lane_dropout_probability"] and len(np.unique(lane))>2:
        keep &= lane != rng.choice(np.unique(lane))
    angle=rng.uniform(-cfg["rotate_degrees"],cfg["rotate_degrees"],3)
    rotated=xyz[keep] @ Rotation.from_euler("xyz",angle,degrees=True).as_matrix().T
    noisy=rotated+rng.normal(0,cfg["jitter_mm"],rotated.shape)
    return noisy.astype(np.float32),keep


def predict_probability(model,inputs):
    model.eval()
    with torch.no_grad():
        return model(*inputs).softmax(-1).cpu().numpy()


def fit(source,out,arm,seed,device):
    cfg=read_json(CONFIG)
    data,gate,sessions=dataset(source,out,{"training","calibration"})
    classes=[data["classes"].index(c) for c in gate["trainable_classes"]]
    if arm in {"S3","S2-common"}:
        classes=[c for c in classes if c < 3]
    if len(classes) < 2:
        print(f"{arm}: insufficient trainable vocabulary",flush=True)
        return
    if seed not in cfg["arms"][arm]:
        raise ValueError("Run does not match the frozen arm or seed list")
    directory=out/"models"/f"{arm}-{seed}"
    directory.mkdir(parents=True,exist_ok=True)
    target="reviewed_part" if arm=="S3" else "label"
    train=[x for x in sessions.values() if x["entry"]["role"]=="training"]
    cal=next(x for x in sessions.values() if x["entry"]["role"]=="calibration")
    calibration=prepare(arm,cal["xyz"],cfg,device)
    cal_y=mask_targets(cal[target],classes)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=architecture(arm,classes,cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    counts=np.bincount(np.concatenate([mask_targets(x[target],classes) for x in train]).clip(-1)+1,
                       minlength=len(classes)+1)[1:]
    weights=np.minimum(cfg["class_weight_cap"],(counts.max()/np.maximum(1,counts))**cfg["class_weight_power"])
    weight=torch.tensor(weights,dtype=torch.float32,device=device)
    history=[]
    last_change=0
    best=-1.
    start=perf_counter()
    for epoch in range(cfg["epochs"]):
        model.train()
        losses=[]
        for j in rng.permutation(len(train)):
            batch=train[j]
            xyz,keep=augment(batch["xyz"],batch["lane"],rng,cfg)
            target_y=torch.as_tensor(mask_targets(batch[target][keep],classes),device=device)
            if not torch.any(target_y>=0):
                continue
            optimizer.zero_grad(set_to_none=True)
            logits=model(*prepare(arm,xyz,cfg,device))
            loss=nn.functional.cross_entropy(logits,target_y,weight=weight,ignore_index=-1)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        p=predict_probability(model,calibration)
        q=metrics(confusion(cal_y,p.argmax(1),len(classes)))
        value=q["macro_F1"] or 0.
        history.append({"epoch":epoch+1,"loss":float(np.mean(losses)),"calibration":q})
        if value>best+1e-5:
            best,last_change=value,epoch+1
            torch.save(model.state_dict(),directory/"checkpoint.pt")
        if (epoch+1) % 4==0:
            print(arm,seed,epoch+1,"loss",history[-1]["loss"],"cal macro F1",value,flush=True)
        if epoch+1 >= cfg["min_epochs"] and epoch+1-last_change >= cfg["patience"]:
            break
    model.load_state_dict(torch.load(directory/"checkpoint.pt",weights_only=True,map_location=device))
    p=predict_probability(model,calibration)
    maxp=p.max(1)
    trials=[]
    for t in cfg["calibration_thresholds"]:
        m=metrics(confusion(cal_y,np.where(maxp>=t,p.argmax(1),-1),len(classes)))
        trials.append({"threshold":t,"results":m})
    op=max(trials,key=lambda t: (t["results"]["macro_F1"] or 0.,t["results"]["accepted"],-t["threshold"]))
    write_json(directory/"history.json",history)
    receipt={"arm":arm,"seed":seed,"classes":classes,"class_names":[data["classes"][c] for c in classes],
             "label_source":target,"parameters":sum(x.numel() for x in model.parameters()),"device":device,
             "epochs":len(history),"selected_epoch":last_change,"checkpoint_sha256":file_sha256(directory/"checkpoint.pt"),
             "readiness_sha256":file_sha256(out/"readiness.json"),"training_config_sha256":file_sha256(CONFIG),
             "all_fitting_anatomies":data["partition"]["training"],"calibration_anatomy":data["partition"]["calibration"],
             "calibration_trials":trials,"threshold":op["threshold"],"training_seconds":perf_counter()-start,
             "class_weights":weights.tolist(),"class_points_for_weight_calculation":counts.tolist()}
    write_json(directory/"frozen.json",receipt)
    write_seal(directory/"frozen.json")
    print(arm,seed,"frozen",receipt["class_names"],receipt["threshold"],receipt["parameters"],flush=True)


def load_frozen(out,directory,device):
    validate_seal(directory/"frozen.json")
    cfg,receipt=read_json(CONFIG),read_json(directory/"frozen.json")
    if (receipt["training_config_sha256"]!=file_sha256(CONFIG) or receipt["readiness_sha256"]!=file_sha256(out/"readiness.json")
        or receipt["checkpoint_sha256"]!=file_sha256(directory/"checkpoint.pt")):
        raise ValueError("Frozen model or configuration receipt is inconsistent")
    model=architecture(receipt["arm"],receipt["classes"],cfg).to(device)
    model.load_state_dict(torch.load(directory/"checkpoint.pt",weights_only=True,map_location=device))
    return model,cfg,receipt


def locations_for_robustness(xyz,lane,seed):
    full=np.arange(len(xyz))
    center=xyz.mean(0,dtype=np.float64)
    rng=np.random.default_rng(seed)
    rotation=Rotation.from_euler("xyz",[10,-12,15],degrees=True).as_matrix()
    random=np.flatnonzero(rng.random(len(xyz))>.35)
    n=int(np.argmax(np.bincount(lane.astype(int))))
    partial=np.flatnonzero(abs(xyz[:,0]-np.median(xyz[:,0]))>12)
    half=np.flatnonzero(xyz[:,0]>np.median(xyz[:,0]))
    voxel=np.unique(np.floor((xyz-center)/2.7).astype(int),axis=0,return_index=True)[1]
    return {"translation":(xyz.astype(np.float64)+[24,-17,31],full),"rotation":((xyz-center)@rotation.T+center,full),
            "random_dropout":(xyz[random],random),"lane_dropout":(xyz[lane!=n],full[lane!=n]),
            "missing_band":(xyz[partial],partial),"reduced_context":(xyz[half],half),"reduced_density":(xyz[voxel],voxel)}


def infer(source,out,device):
    _,gate,sessions=dataset(source,out,{"evaluation"},labels=False)
    directory=out/"predictions"
    directory.mkdir(exist_ok=True)
    result={}
    for path in sorted((out/"models").glob("*/frozen.json")):
        key=path.parent.name
        model,cfg,receipt=load_frozen(out,path.parent,device)
        summary={}
        for session,record in sessions.items():
            start=perf_counter()
            xyz=record["xyz"]
            p=predict_probability(model,prepare(receipt["arm"],xyz,cfg,device))
            tensors={"probability":p}
            runtime=perf_counter()-start
            if receipt["arm"]=="S2" and receipt["seed"]==cfg["principal_seed"]:
                for name,(pts,idx) in locations_for_robustness(xyz,record["lane"],receipt["seed"]).items():
                    tensors[name]=predict_probability(model,prepare("S2",pts,cfg,device))
                    tensors[name+"_indices"]=idx
            path=directory/f"{key}-{session}.npz"
            np.savez_compressed(path,**tensors)
            summary[session]={"sha256":file_sha256(path),"vertices":len(xyz),"seconds":runtime}
        result[key]={"model_receipt_sha256":file_sha256(path.parent.parent/"models"/key/"frozen.json"),"sessions":summary}
    path=out/"prediction_seal.json"
    write_json(path,result)
    write_seal(path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("fit","infer"))
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--arm")
    p.add_argument("--seed",type=int)
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.stage=="fit":
        fit(args.source,args.out,args.arm,args.seed,args.device)
    else:
        infer(args.source,args.out,args.device)
