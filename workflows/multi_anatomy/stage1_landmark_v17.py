"""Matched full-scene J-Long training on archived, A2 and mixed geometry."""

from pathlib import Path
from time import perf_counter
import os

import numpy as np
import torch

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v9_model import instance_loss,supervision
from .stage1_landmark_v11_data import V9
from .stage1_landmark_v11_model import JointAnatomicalModel,centered,geometry,shared_grad
from .stage1_landmark_v11_run import decoded
from .stage1_landmark_v51_model import semantic_loss
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v17_data import ARMS,FOLDS,SPEC,materialize,measured,paths,plan,qualification


TEST_DOMAIN={"E2":"D0","E3":"D1","E4":"D1","X2":"D1","X3":"D0","X4":"D0"}
MODELS={"X2":"E2","X3":"E3","X4":"E4"}


def reference_rows(ref,xyz):
    result=[]
    for group in np.unique(ref["truth"][ref["truth"]>=0]):
        at=np.flatnonzero(ref["truth"]==group)
        i=at[0]
        name=f'L{ref["owner"][i]}_{("TP","SAP","SP")[ref["part"][i]]}'
        if ref["part"][i]<2:
            name+=f'_{("L","R")[ref["side"][i]]}'
        result.append({"identity":name,"vertices":at,"part":int(ref["part"][i]),"side":int(ref["side"][i]),
                       "eligible":len(at)>=read_json(V8)["minimum_reference_vertices"],
                       "extent_mm":np.ptp(xyz[at],axis=0)})
    return result


def decoder(root):
    from .stage1_landmark_v11_data import decoder,sources
    cfg,factor=decoder(sources(root/"stage1-model-b-v10-1-20261207"))
    return {"decoder":cfg,"decoder_factor":factor}


def scene(root,out,stage,sid,domain,manifest,device,supervised):
    source=paths(root,out,stage,sid,domain)
    raw,fused,index=measured(source)
    xyz=fused["xyz_mm"]
    cfg=read_json(V9)
    tensor=lambda v:torch.from_numpy(v).to(device)
    row={"xyz":xyz,"vertex_index":np.arange(len(xyz)),"shape":tensor(centered(xyz,cfg)),
         "geometry":geometry(xyz,device),"raw_to_fused":index,"source":str(source)}
    if supervised:
        ref=qualification(root,out,stage,sid,domain,manifest)
        np.testing.assert_array_equal(ref["vertex_index"],row["vertex_index"])
        row["target"]=tensor(ref["part"].astype(np.int64))
        row["pairs"]=[(tensor(at),tensor(g),n,tensor(p),tensor(q)) for at,g,n,p,q in
                      supervision(xyz,ref["truth"],ref["part"],cfg["hard_negative_distance_mm"],61)]
        row["ref"]=ref
        row["refs"]=reference_rows(ref,xyz)
    return row


def mixed_domain(pass_number,position):
    return "D0" if (pass_number+position)%2==0 else "D1"


@torch.inference_mode()
def decode_case(model,row,split):
    logits,embedding=model(row["geometry"],row["shape"])
    value=decoded(row,split,logits.softmax(-1).cpu().numpy(),embedding.cpu().numpy())
    value["raw_to_fused"]=row["raw_to_fused"]
    return value


def validation(model,scenes,split):
    model.eval()
    rows=[]
    for row in scenes.values():
        pred=decode_case(model,row,split)
        ref=row["ref"]
        f1=[]
        for part in range(4):
            p,t=pred["semantic"]==part,ref["part"]==part
            n=int((p&(ref["part"]>=0)).sum()+t.sum())
            if n:
                f1.append(2*(p&t).sum()/n)
        strict=score_prediction(pred["membership"],pred["semantic"],ref["truth"],row["refs"])
        matched=sum(strict["groups"][p]["matched_50"] for p in ("TP","SAP","SP"))
        possible=sum(strict["groups"][p]["reference"] for p in ("TP","SAP","SP"))
        if possible:
            rows.append([float(np.mean(f1)),matched/possible])
    if not rows:
        raise ValueError("Validation lacks qualified anatomical instances")
    f1,strict=np.mean(rows,axis=0)
    return {"f1":float(f1),"strict":float(strict),"score":float((f1+strict)/2)}


class Fit:
    def __init__(self,arm,folder,device,cfg,seed):
        self.arm=arm
        self.dest=folder/arm
        self.dest.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(seed)
        self.model=JointAnatomicalModel().to(device)
        width=sum(p.numel() for p in self.model.parameters())
        if width!=74648 or self.model.r2.radii!=[4,8,16]:
            raise ValueError(f"Unexpected J-Long architecture: {width}, {self.model.r2.radii}")
        self.opt=torch.optim.AdamW([{"params":self.model.r2.parameters(),"lr":cfg["encoder_lr"]},
                                  {"params":self.model.m1.parameters(),"lr":cfg["instance_lr"]}],
                                  weight_decay=cfg["weight_decay"])
        self.history=[]
        self.elapsed=0.
        self.peak=0
        self.gradient=[]
        self.exposure={d:dict(scenes=0,points=0,semantic=0,instance=0) for d in ("D0","D1")}
        self.best=None
        self.checkpoint=self.dest/"checkpoint.pt"

    def advance(self,limit,scenes,valid,split,cfg,seed,final=False):
        model=self.model
        instance_cfg=read_json(V9)
        torch.cuda.reset_peak_memory_stats()
        ids=sorted(scenes)
        start=perf_counter()
        for epoch in range(len(self.history)+1,limit+1):
            model.train()
            rng=np.random.default_rng(seed+epoch)
            vals=[]
            for position in rng.permutation(len(ids)):
                domain={"E2":"D0","E3":"D1","E4":mixed_domain(epoch,int(position))}[self.arm]
                row=scenes[ids[position]][domain]
                logits,emb=model(row["geometry"],row["shape"],instance_cfg)
                sem=semantic_loss(logits,row["target"])
                keep=torch.rand(len(emb),device=emb.device)<instance_cfg["point_keep_probability"]
                inst,terms=instance_loss(emb,row["pairs"],instance_cfg,keep)
                loss=sem+cfg["instance_weight"]*inst
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite joint loss")
                if len(vals)==0 and epoch in (1,36,72,108):
                    self.gradient.append({"pass":epoch,"semantic":shared_grad(sem,model),
                                          "instance":shared_grad(inst,model)})
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                vals.append([float(loss.detach()),float(sem.detach()),float(inst.detach()),*terms.detach().tolist()])
                counted=self.exposure[domain]
                counted["scenes"]+=1
                counted["points"]+=len(emb)
                counted["semantic"]+=row["semantic_count"]
                counted["instance"]+=sum(int(keep[r[0]].sum()) for r in row["pairs"])
            check_pass=epoch%12==0 or epoch==limit
            value=validation(model,valid,split) if valid and check_pass else None
            self.history.append({"pass":epoch,"updates":epoch*len(ids),"loss":np.mean(vals,axis=0),
                                 "validation":value})
            if check_pass:
                torch.save(model.state_dict(),self.dest/f"pass-{epoch}.pt")
                if value and (self.best is None or value["score"]>self.best["score"]):
                    self.best={"pass":epoch,**value}
                    torch.save(model.state_dict(),self.checkpoint)
                print(self.arm,epoch,epoch*len(ids),self.history[-1]["loss"][0],value,flush=True)
        if final:
            torch.save(model.state_dict(),self.checkpoint)
        self.elapsed+=perf_counter()-start
        self.peak=max(self.peak,torch.cuda.max_memory_allocated())
        receipt(self.dest/"history.json",self.history)

    def seal(self,stage,split,plan_path):
        result={"stage":stage,"arm":self.arm,"fit":split["fit"],"inner":split["inner"],"held":split["held"],
                 "parameters":sum(p.numel() for p in self.model.parameters()),"best":self.best,
                 "passes":len(self.history),"updates":self.history[-1]["updates"],"exposure":self.exposure,
                 "gradient":self.gradient,"seconds":self.elapsed,"peak_gpu_bytes":self.peak,
                 "gpu":torch.cuda.get_device_name(),"job":os.getenv("SLURM_JOB_ID"),
                 "plan":file_sha256(plan_path),"checkpoint":file_sha256(self.checkpoint)}
        receipt(self.dest/"training.json",result)
        return result


def run(root,out,stage):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    manifest=sealed(out/"plan.json")
    check(SPEC,manifest["protocol"])
    split=manifest["splits"][stage]
    if stage=="final":
        candidates={a:[] for a in ("E3","E4")}
        for f in FOLDS:
            prior=sealed(out/"fitting"/f"{f}.json")
            for arm in candidates:
                candidates[arm].append(prior["arms"][arm]["best"]["score"])
        best=max(candidates,key=lambda a:(np.mean(candidates[a]),a=="E3"))
        stage_records=[sealed(out/"fitting"/f"{f}.json")["arms"][best] for f in FOLDS]
        limit=max(36,int(np.median([a["best"]["pass"] for a in stage_records])))
        receipt(out/"final_recipe.json",{"selected":best,"passes":limit,"validation":candidates,"fit":split["fit"]})
    else:
        limit=36
        materialize(root,out,stage,manifest)
    cfg=read_json(SPEC)
    device=torch.device("cuda")
    plan_path=out/"plan.json"
    folder=out/"fits"/stage
    g0=decoder(root)
    if all((folder/a/"training.sha256").exists() for a in ARMS):
        cards={a:sealed(folder/a/"training.json") for a in ARMS}
        fits={}
    else:
        train={s:{d:scene(root,out,stage,s,d,manifest,device,True) for d in ("D0","D1")} for s in split["fit"]}
        for options in train.values():
            for row in options.values():
                row["semantic_count"]=int((row["target"]>=0).sum())
        inner={s:scene(root,out,stage,s,"D1",manifest,device,True) for s in split["inner"]}
        seed=cfg["seed"]+(FOLDS.index(stage) if stage in FOLDS else 4)
        fits={a:Fit(a,folder,device,cfg,seed) for a in ARMS}
        for model in fits.values():
            model.advance(limit,train,inner,g0,cfg,seed,stage=="final")
        if stage!="final":
            if max(m.history[35]["validation"]["score"]-m.history[23]["validation"]["score"]
                   for m in fits.values())>=cfg["extension_delta"]:
                for model in fits.values():
                    model.advance(72,train,inner,g0,cfg,seed)
                if max(m.history[71]["validation"]["score"]-m.history[35]["validation"]["score"]
                       for m in fits.values())>=cfg["extension_delta"]:
                    for model in fits.values():
                        model.advance(108,train,inner,g0,cfg,seed)
        cards={a:m.seal(stage,split,plan_path) for a,m in fits.items()}
        del inner,train
    best=sealed(out/"final_recipe.json")["selected"] if stage=="final" else max(
        ("E3","E4"),key=lambda a:(cards[a]["best"]["score"],a=="E3"))
    receipt(out/"fitting"/f"{stage}.json",{"selected":best,"arms":cards})
    models={}
    for a,card in cards.items():
        ckpt=folder/a/"checkpoint.pt"
        check(ckpt,card["checkpoint"])
        models[a]=fits[a].model if a in fits else JointAnatomicalModel().to(device)
        models[a].load_state_dict(torch.load(ckpt,map_location=device,weights_only=True))
        models[a].eval()
    for sid in split["held"]+split["inner"]:
        # Evaluation geometry is opened after fitting is sealed, and references never enter this loop.
        for domain in ("D0","D1"):
            arms=[a for a,d in TEST_DOMAIN.items() if d==domain and (sid in split["held"] or a==best)]
            if not arms:
                continue
            row=scene(root,out,stage,sid,domain,manifest,device,False)
            for a in arms:
                dest=out/"semantic"/stage/a/sid
                dest.mkdir(parents=True,exist_ok=True)
                actor=decode_case(models[MODELS.get(a,a)],row,g0)
                sha=emit(dest/"prediction.npz",**actor)
                receipt(dest/"actor.json",{"checkpoint":cards[MODELS.get(a,a)]["checkpoint"],"cloud":row["source"],
                                           "sha256":sha,"domain":domain,"stage":stage})
        print(stage,"model B predictions",sid,flush=True)


if __name__=="__main__":
    import sys
    action,root,out,*args=sys.argv[1:]
    {"plan":plan,"run":run}[action](Path(root),Path(out),*args)
