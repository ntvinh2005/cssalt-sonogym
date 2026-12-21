"""Strict nested participant OOF A3 candidate discrimination with NONE."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from fit_temporal import environment,loss_function,sampled,select,tensors,write_csv
from fit_verifier import Data,Verifier,scan_curves,metric,THRESHOLDS,ranking
from prepare import candidates,feature_pack
from score import checkpoint
from workflows.multi_anatomy.stage1_model_a_v2 import WideSurfaceUNet

KINDS=("small","multiscale","listwise")


def seal(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def partition(fold,held=None):
    excluded={fold["test"],fold["validation"]}
    if held is not None:
        if held not in fold["train"]:
            raise ValueError("OOF source outside outer training participants")
        excluded.add(held)
    cohort=sorted(set(fold["train"])-excluded)
    if len(cohort)!=(6 if held is not None else 7) or set(cohort)&excluded:
        raise ValueError("Non-independent nested detector split")
    return cohort


def fit_detector(people,grouped,init,args):
    device=torch.device(args.device)
    config=dict(personnel=people,epochs=args.detector_epochs,exposure=args.detector_exposure,
                initialization=seal(init),adaptation_manifest=seal(args.cache/"manifest.json"),
                seed=args.seed,batch=args.batch_size,protocol="A3 fixed full parameter tuning")
    tag=sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    target=args.output/"detector_bank"/tag
    target.mkdir(exist_ok=True,parents=True)
    weights=target/"checkpoint.pt"
    record=target/"complete.json"
    model=WideSurfaceUNet().to(device)
    if record.exists():
        receipt=json.loads(record.read_text())
        if receipt["config"]!=config or receipt["checkpoint_sha256"]!=seal(weights):
            raise ValueError("Nested source-model receipt mismatch")
        model.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
        return model,receipt
    model.load_state_dict(torch.load(init,map_location=device,weights_only=True))
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    enc=list(model.encoder0.parameters())+list(model.encoder1.parameters())+list(model.middle.parameters())
    dec=list(model.decoder0.parameters())+list(model.decoder1.parameters())+list(model.depth.parameters())+list(model.none.parameters())
    opt=torch.optim.AdamW([{"params":enc,"lr":.00003},{"params":dec,"lr":.0003}],weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.detector_epochs)
    updates=0
    history=[]
    began=monotonic()
    for epoch in range(args.detector_epochs):
        model.train()
        mean_loss=0.
        for _ in range(args.detector_exposure//args.batch_size):
            image,label,mask=sampled(grouped,people,rng,args.batch_size,device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
                loss=loss_function(model(image),label,mask)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
            opt.step()
            mean_loss+=float(loss.detach())
            updates+=1
        history.append(dict(epoch=epoch+1,loss=mean_loss/(args.detector_exposure//args.batch_size),
                            encoder_lr=opt.param_groups[0]["lr"],decoder_lr=opt.param_groups[1]["lr"],
                            updates=updates,last_gradient_norm=float(norm.detach())))
        schedule.step()
    torch.save(model.state_dict(),weights)
    write_csv(target/"training_private.csv",history)
    info=dict(config=config,checkpoint_sha256=seal(weights),optimizer_updates=updates,elapsed_s=monotonic()-began)
    write_json(record,info)
    print("nested source detector",len(people),updates,f"{info['elapsed_s']:.1f}s",flush=True)
    return model,info


def extract(source,sweep,receipt,args,with_labels):
    sid=sweep.row["scan"]
    if sid=="" or sweep.row["subject"] in receipt["config"]["personnel"]:
        raise ValueError("Candidate frames are in their source detector fit")
    path=args.output/"candidate_bank"/receipt["checkpoint_sha256"]
    path.mkdir(exist_ok=True,parents=True)
    name=path/(sid+("_labeled.npz" if with_labels else "_actor.npz"))
    if name.exists():
        with np.load(name) as f:
            return dict(f)
    device=torch.device(args.device)
    valid=torch.from_numpy(sweep.raster.valid).to(device)
    source.eval()
    packs,probabilities=[],[]
    with torch.inference_mode():
        for a in range(0,len(sweep.images),32):
            x=torch.as_tensor(np.asarray(sweep.images[a:a+32]),dtype=torch.float32,device=device)[:,None]
            logits=source(x).float()
            logits[:,:-1]=logits[:,:-1].masked_fill(~valid,-1e4)
            p=logits.softmax(1)
            decode=candidates(p,valid,sweep.raster.scale,2)
            decoded=decode["op_row"]
            decode["operational"]=np.where(sweep.raster.valid[decoded,np.arange(decoded.shape[1])],decoded,-1)
            packs.append(decode)
            probabilities.append(p.to(torch.float16).cpu().numpy())
    decoded={k:np.concatenate([r[k] for r in packs]) for k in packs[0]}
    # The two inference partitions carry placeholders and are never used for
    # candidate training. Reference surfaces enter the later evaluation only.
    refs=([sweep.ref[a:b] for a,b in zip(sweep.bounds[:-1],sweep.bounds[1:],strict=True)] if with_labels
          else [np.empty((0,2),np.float32)]*len(sweep.images))
    actor=feature_pack(np.concatenate(probabilities),decoded,sweep.raster,refs,"A")
    np.savez_compressed(name,**actor,op_mass=decoded["op_confidence"])
    actor["op_mass"]=decoded["op_confidence"]
    return actor


class Pool(Data):
    def __init__(self,sweeps,actors,device):
        features,coords,labels,images=[],[],[],[]
        self.slices={}
        self.device=device
        self.records={}
        p,q=0,0
        for sweep in sweeps:
            sid=sweep.row["scan"]
            a=actors[sid]
            z=len(a["row"])
            self.slices[sid]=slice(p,p+z)
            self.records[sid]=(sweep,a)
            features.append(a["features"])
            labels.append(a["label"])
            images.append(sweep.images)
            coords.append(np.column_stack((a["frame"]+q,a["row"],a["col"])))
            p+=z
            q+=len(sweep.images)
        self.images=torch.from_numpy(np.concatenate(images)).to(device)
        self.features=torch.from_numpy(np.concatenate(features)).to(device)
        self.coordinates=torch.from_numpy(np.concatenate(coords).astype(np.int32)).to(device)
        self.labels=np.concatenate(labels)
        k=torch.arange(-10,11,device=device)
        self.offset=torch.stack((k,2*k))

    def features_at(self,selection,kind):
        scalar,image=self.input(selection,"fusion")
        if kind=="small":
            image[:,1]=0
        return scalar,image

    def strata(self,persons,listwise=False):
        groups=defaultdict(list)
        for sid,(sweep,a) in self.records.items():
            key=(sweep.row["subject"],sweep.row["modality"])
            if key[0] not in persons:
                continue
            label=a["label"]
            start=self.slices[sid].start
            if not listwise:
                for y in (0,1):
                    groups[key+(y,)].extend(start+np.flatnonzero(label==y))
                continue
            for nest,label_type in ray_groups(a,supervised=True):
                groups[key+(label_type,)].append(start+nest)
        return {k:v for k,v in groups.items() if v}


def ray_groups(actor,supervised=False):
    key=actor["frame"]*150+actor["col"]
    starts=np.r_[0,np.flatnonzero(key[1:]!=key[:-1])+1,len(key)]
    for a,b in zip(starts[:-1],starts[1:],strict=True):
        index=np.arange(a,b)
        if not supervised:
            yield index,None
            continue
        label=actor["label"][index]
        if (label==1).any():
            yield index[label>=0],1
        elif len(label) and (label==0).all():
            yield index,0


def draw(groups,count,rng):
    keys=list(groups)
    assignments=rng.integers(len(keys),size=count)
    return [groups[keys[i]][rng.integers(len(groups[keys[i]]))] for i in assignments]


class Listwise(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=Verifier("fusion")
        self.none=nn.Linear(2,1)

    def forward(self,scalar,image,valid):
        depth=self.encoder(scalar,image).view(valid.shape)
        chunks=scalar.view(valid.shape+(scalar.shape[-1],))
        none_cues=chunks[:,:,[1,2]].masked_fill(~valid[...,None],0).amax(1)
        return torch.cat((depth.masked_fill(~valid,-1e4),self.none(none_cues)),1)


def padded(groups,width=4):
    size=np.array([len(g) for g in groups])
    if not ((size>0)&(size<=width)).all():
        raise ValueError("Unexpected adapted candidate count")
    return (np.stack([np.pad(g,(0,width-len(g)),constant_values=g[0]) for g in groups]),
            np.arange(width)[None]<size[:,None])


def listwise_value(model,pool,groups,train=False):
    index,real=padded(groups)
    scalar,patch=pool.features_at(index.flatten(),"listwise")
    active=torch.as_tensor(real,device=pool.device)
    logits=model(scalar,patch,active)
    if not train:
        p=logits.softmax(1)
        return p[:,:-1].masked_fill(p[:,:-1]<=p[:,-1:],-torch.inf),real
    y=torch.as_tensor(pool.labels[index]==1,device=pool.device)&active
    targets=torch.cat((y,~y.any(1,keepdim=True)),1)
    return (logits.logsumexp(1)-logits.masked_fill(~targets,-1e4).logsumexp(1)).mean()


def train_verifier(args,pool,fold,kind,output):
    rng=np.random.default_rng(args.seed+fold["fold"])
    torch.manual_seed(args.seed+fold["fold"])
    model=(Listwise() if kind=="listwise" else Verifier("fusion" if kind=="multiscale" else "image")).to(pool.device)
    strata=pool.strata(fold["train"],listwise=kind=="listwise")
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    updates=0
    history=[]
    for epoch in range(args.verifier_epochs):
        model.train()
        avg=0.
        for _ in range(args.verifier_updates):
            opt.zero_grad(set_to_none=True)
            guesses=draw(strata,64 if kind=="listwise" else 128,rng)
            if kind=="listwise":
                value=listwise_value(model,pool,guesses,train=True)
            else:
                index=np.asarray(guesses,dtype=np.int64)
                feats=pool.features_at(index,kind)
                target=torch.as_tensor(pool.labels[index],device=pool.device,dtype=torch.float32)
                value=nn.functional.binary_cross_entropy_with_logits(model(*feats),target)
            value.backward()
            gradient=torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True)
            opt.step()
            updates+=1
            avg+=float(value.detach())
        history.append(dict(epoch=epoch+1,training_loss=avg/args.verifier_updates,steps=updates,
                            learning_rate=.0003,last_gradient_norm=float(gradient.detach())))
    out=output/kind
    out.mkdir(exist_ok=True)
    torch.save(model.state_dict(),out/"checkpoint.pt")
    write_csv(out/"history_private.csv",history)
    write_json(out/"complete.json",dict(kind=kind,fold_index=fold["fold"],optimizer_updates=updates,
                 parameters=sum(x.numel() for x in model.parameters()),train_units=sum(len(v) for v in strata.values()),
                 checkpoint_sha256=seal(out/"checkpoint.pt")))
    return model.eval()


def predict(model,pool,sid,kind):
    part=pool.slices[sid]
    result=np.zeros(part.stop-part.start,np.float32)
    with torch.inference_mode():
        if kind=="listwise":
            groups=[g for g,_ in ray_groups(pool.records[sid][1])]
            for start in range(0,len(groups),512):
                source=groups[start:start+512]
                probability,mask=listwise_value(model,pool,[g+part.start for g in source])
                result[np.concatenate(source)]=probability.cpu().numpy()[mask]
        else:
            for start in range(part.start,part.stop,1024):
                stop=min(start+1024,part.stop)
                features=pool.features_at(np.arange(start,stop),kind)
                result[start-part.start:stop-part.start]=model(*features).sigmoid().cpu().numpy()
    return result


def protocol_curves(scan,actor,scores,gate):
    selective={**actor,"rank":actor["rank"].copy()}
    choose=actor["rank"]==0
    f,c=actor["frame"][choose],actor["col"][choose]
    admission=(actor["op_mass"][f,c]>=gate)&(actor["op_mass"][f,c]>actor["features"][choose,2])
    selective["rank"][np.flatnonzero(choose)[~admission]]=-1
    total=scan_curves(dict(scale=scan.raster.scale,origin=scan.raster.offset*scan.raster.spacing,
                           reference=scan.ref,offsets=scan.bounds,
                           area=float(scan.raster.valid.sum()*scan.raster.scale**2)),
                      selective,scores)
    return total


def subgroup_scores(subject,scans,actors,pool,models,gate,test_output=None):
    by_protocol=defaultdict(lambda:np.zeros((len(THRESHOLDS),6)))
    for scan in scans:
        if scan.row["subject"]!=subject:
            continue
        sid=scan.row["scan"]
        scores={kind:predict(model,pool,sid,kind) for kind,model in models.items()}
        scores["operational"]=None
        counts=protocol_curves(scan,actors[sid],scores,gate)
        for method,value in counts.items():
            by_protocol["all",method]+=value
            by_protocol[scan.row["protocol"],method]+=value
        if test_output is not None:
            test_output.mkdir(exist_ok=True)
            candidate=actors[sid]
            np.savez_compressed(test_output/(sid+".npz"),
                                **{k:candidate[k] for k in ("frame","row","col","rank")},
                                **{k:v for k,v in scores.items() if v is not None})
    return by_protocol


def evaluate(args,fold,scans,actors,pool,models,gate,out):
    validation=subgroup_scores(fold["validation"],scans,actors,pool,models,gate)
    calibration={}
    val_curves=[]
    for mode in (*models, "operational"):
        curve=metric(validation["all",mode])
        f1=curve[:,2]
        calibration[mode]=0 if mode=="operational" else len(f1)-1-int(np.argmax(f1[::-1]))
        for i,value in enumerate(curve):
            val_curves.append(dict(mode=mode,threshold=float(THRESHOLDS[i]),precision=value[0],
                                   recall=value[1],f1=value[2],operating=i==calibration[mode]))
    write_csv(out/"validation_calibration_private.csv",val_curves)
    write_json(out/"calibration_private.json",dict(
        fold=fold["fold"],validation_person=fold["validation"],
        thresholds={mode:float(THRESHOLDS[i]) for mode,i in calibration.items()},
        baseline_detector_threshold=gate))
    held=subgroup_scores(fold["test"],scans,actors,pool,models,gate,out/"test_predictions_private")
    rows=[]
    for (protocol,mode),sums in held.items():
        for i,row in enumerate(metric(sums)):
            rows.append(dict(subject=fold["test"],protocol=protocol,fold=fold["fold"],mode=mode,
                             threshold=float(THRESHOLDS[i]),operating=i==calibration[mode],precision=row[0],
                             recall=row[1],f1=row[2],unmatched_per_cm2=row[3],
                             predicted_points=row[4],reference_points=row[5],unmatched_per_frame=row[6]))
    write_csv(out/"held_private.csv",rows)


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    source,scans,grouped=environment(args)
    init,_=checkpoint(args.root,args.prior,args.v4/"artifacts/model-a-v4","A")
    device=torch.device(args.device)
    for fold in source["folds"]:
        if args.folds is not None and fold["fold"] not in args.folds:
            continue
        out=args.output/"fits"/f"fold_{fold['fold']:02d}"
        out.mkdir(exist_ok=True,parents=True)
        if (out/"complete.json").exists():
            continue
        t=monotonic()
        actors={}
        lineage=[]
        for person in fold["train"]:
            model,receipt=fit_detector(partition(fold,person),grouped,init,args)
            for scan in scans:
                if scan.row["subject"]==person:
                    actors[scan.row["scan"]]=extract(model,scan,receipt,args,with_labels=True)
            lineage.append(dict(oof_person=person,source=receipt))
            del model
        outer, receipt=fit_detector(partition(fold),grouped,init,args)
        validation=[s for s in scans if s.row["subject"]==fold["validation"]]
        gate_index,_=select(outer,validation,None,device,1)
        from fit_temporal import GRID
        gate=float(GRID[gate_index])
        for scan in scans:
            if scan.row["subject"] in (fold["test"],fold["validation"]):
                actors[scan.row["scan"]]=extract(outer,scan,receipt,args,with_labels=False)
        del outer
        pool=Pool(scans,actors,device)
        models={k:train_verifier(args,pool,fold,k,out) for k in KINDS}
        baseline=args.v40/"artifacts/stage1-v40/surface_verifier/loso"/f"fold_{fold['fold']:02d}"/"fusion"
        baseline_receipt=json.loads((baseline/"fit_receipt.json").read_text())
        baseline_weights=baseline/"checkpoint.pt"
        old=baseline_receipt["fold"]
        if (old["test"]!=fold["test"] or old["validation"]!=fold["validation"]
            or set(old["training"])!=set(fold["train"]) or seal(baseline_weights)!=baseline_receipt["checkpoint_sha256"]):
            raise ValueError("Historical verifier provenance does not match outer fold")
        historical=Verifier("fusion").to(device).eval()
        historical.load_state_dict(torch.load(baseline_weights,map_location=device,weights_only=True))
        models["historical"]=historical
        evaluate(args,fold,scans,actors,pool,models,gate,out)
        write_json(out/"complete.json",dict(fold=fold,inner_calibration_person=fold["validation"],
                   oof_train_lineage=lineage,detector_receipt=receipt,detector_threshold=gate,
                   elapsed_s=monotonic()-t))
        print("nested verification done",fold["fold"],f"{monotonic()-t:.1f}s",flush=True)
        del models,pool,actors


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("v4","v40","external","data","cache","output","root","prior"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--folds",nargs="+",type=int)
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--detector-epochs",type=int,default=6)
    p.add_argument("--detector-exposure",type=int,default=512)
    p.add_argument("--verifier-epochs",type=int,default=10)
    p.add_argument("--verifier-updates",type=int,default=48)
    p.add_argument("--seed",type=int,default=414119)
    run(p.parse_args())
