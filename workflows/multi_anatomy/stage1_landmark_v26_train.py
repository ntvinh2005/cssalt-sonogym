"""Annotation qualification and matched fine-tuning of the existing J-Long model."""

import argparse
from collections import Counter
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v11_data import V9
from .stage1_landmark_v11_model import centered, geometry, shared_grad
from .stage1_landmark_v17 import mixed_domain
from .stage1_landmark_v17_data import FOLDS, V3, measured, paths
from .stage1_landmark_v24_decoder import spatial_components
from .stage1_landmark_v26 import PROTOCOL, CONTROLS, frozen, model_card, network, targets, upstream
from .stage1_landmark_v51_model import semantic_loss
from .stage1_landmark_v5_data import transfer, reject_conflicting_voxels
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v9_model import instance_loss, supervision
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_a_v2_evaluate import Geometry, V5CFG

HEAD = ("SemanticControl", "SemanticTarget")
JOINT = ("JointControl", "JointTarget")


def stable_region_loss(logits, semantic, hard=None, weight=2.):
    """Use existing four classes and normalize each region independently."""
    if logits.shape[-1] != 4:
        raise ValueError("Expected the original four-way semantic scores")
    valid = semantic >= 0
    if not valid.any():
        return logits.sum()*0
    y = (semantic[valid] == 3).long()
    scores = logits[valid]
    region_scores = torch.stack((scores[:,:3].logsumexp(-1),scores[:,3]),dim=-1)
    loss = F.cross_entropy(region_scores,y,reduction="none")
    scale = torch.where(hard[valid],weight,1.).to(loss.dtype) if hard is not None else torch.ones_like(loss)
    return torch.stack([(loss[y==i]*scale[y==i]).sum()/scale[y==i].sum()
                        for i in (0,1) if (y==i).any()]).mean()


def objective_params(model, joint, lr):
    model.requires_grad_(joint)
    model.r2.out.requires_grad_(True)
    params=[{"params":model.r2.out.parameters(),"lr":lr["semantic"]}]
    if joint:
        params += [{"params":[p for n,p in model.r2.named_parameters() if not n.startswith("out.")],
                   "lr":lr["encoder"]},{"params":model.m1.parameters(),"lr":lr["instance"]}]
    return params


def reliable_rays(raw, mapping, ref, transfer_raw, transfer_fused, cfg):
    part = ref["part"]
    level = np.where(part==3,25,32-ref["owner"])
    near=cfg["hard_region_maximum_surface_mm"]
    ok=((transfer_raw["quality"]==5) & (transfer_raw["label"]==part[mapping])
        & (transfer_raw["level"]==level[mapping]) & (transfer_raw["surface_distance_mm"]<=near))
    unique=np.unique(np.column_stack((mapping[ok],raw["frame"][ok])),axis=0)
    supports=np.bincount(unique[:,0],minlength=len(part)) if len(unique) else np.zeros(len(part),int)
    mask=((part>=0)&(transfer_fused["quality"]==5)&(transfer_fused["label"]==part)
          &(transfer_fused["level"]==level)&(transfer_fused["surface_distance_mm"]<=near)
          &(supports>=cfg["hard_region_minimum_ray_frames"]))
    return mask,supports


def allowed_training(plan, fold, sid):
    z=plan["splits"][fold]
    if sid not in z["fit"] or sid in z["held"] or sid in z["inner"]:
        raise ValueError("Fine-tuning may consume only the sealed fitting set")


def qc_case(root,out,v17,plan,fold,sid,domain,annotation,cfg):
    allowed_training(plan,fold,sid)
    cloud=paths(root,v17,fold,sid,domain)
    raw,fused,index=measured(cloud)
    target,old=targets(v17,fold,sid,domain,cloud)
    gold,receipt_=annotation.native(raw,fused,{"raw_to_fused":index})
    for k in ("part","owner","side","truth"):
        np.testing.assert_array_equal(target[k],gold[k],err_msg=f"{fold}/{sid}/{domain} qualified transfer")
    if receipt_ != old["transfer"]:
        raise ValueError("Registered transfer receipt differs")
    np.testing.assert_array_equal(target["vertex_index"],np.arange(len(fused["xyz_mm"])))
    refs=(annotation.r2,annotation.proposal,annotation.valid,annotation.boundary,annotation.owners,annotation.tree,V5CFG)
    a,b=(transfer(c,*refs) for c in (raw,fused))
    conflict=reject_conflicting_voxels(raw,fused,a,b,1.5)
    hard,support=reliable_rays(raw,index,target,a,b,cfg)
    if np.any(hard & conflict):
        raise ValueError("Ambiguous voxels cannot enter additional weighting")
    file=out/"quality"/fold/domain/f"{sid}.npz"
    sha=emit(file,hard=hard,supporting_frames=support,vertex_index=target["vertex_index"])
    sources=plan["cases"][sid]["source_hashes"]
    receipt(file.with_suffix(".json"), {"sha256":sha,"target":old["sha256"],"cloud":old["cloud_receipt"],
             "radiographic_sources":sources,"qualified":old["semantic_points"],
             "qualified_instance":old["instance_points"],"extra_weight_eligible":[int((hard&(target["part"]==i)).sum()) for i in range(4)],
             "rejected_boundary_or_conflict":int(np.isin(b["quality"],[3,4]).sum()),
             "unknown":int((target["part"]<0).sum()),"raw_rays":len(raw["frame"]),
             "mask":"unchanged original supervision; extra weighting requires agreement, >=2 registered frames and <=1 mm surface distance"})
    print("Qualified CT transfer",fold,sid,domain,int(hard.sum()),flush=True)


def annotation_audit(root,out,v17,plan,cfg,shard,workers):
    if not sealed(out/"initialization.json")["train"]:
        return
    initializer=sealed(out/"initialization.json")["initialization"]
    domains=("D0","D1") if initializer=="E4" else ("D1",)
    cases=sorted({s for f in (*FOLDS,"final") for s in plan["splits"][f]["fit"]})
    for sid in cases[shard::workers]:
        rays=npz(root/V3/"supervision"/sid/"rays.npz")
        annotation=Geometry(root,sid,plan["cases"][sid],rays)
        for fold in (*FOLDS,"final"):
            if sid in plan["splits"][fold]["fit"]:
                for domain in domains:
                    qc_case(root,out,v17,plan,fold,sid,domain,annotation,cfg)


def targeted_pairs(xyz, owner, truth, baseline, trust, embedding, cfg):
    """Keep the original hard loss and add bounded reliable ordinal pairs."""
    cap=cfg["joint_extra_pair_cap_per_class"]
    pair_limit=cfg["joint_extra_pairs_per_instance_pair"]
    additional=[]
    diagnostics=[]
    for ids,group,n,positive,negative in baseline:
        supports=[ids[(group==i)&trust[ids]] for i in range(n)]
        extra_positive,extra_negative=[],[]
        for i,a in enumerate(supports):
            if not len(a):
                continue
            component=spatial_components(xyz[a],4.)
            groups=[a[component==k] for k in np.unique(component)]
            groups.sort(key=len,reverse=True)
            if len(groups)>1:
                main=groups[0]
                # Geometrically disconnected but identity-consistent reliable anchors.
                for frag in groups[1:]:
                    d,j=cKDTree(embedding[main]).query(embedding[frag])
                    top=np.argsort(-d,kind="stable")[:pair_limit]
                    extra_positive.extend((float(-d[k]),int(main[j[k]]),int(frag[k])) for k in top)
            for b in supports[i+1:]:
                if not len(b) or abs(int(owner[a[0]])-int(owner[b[0]]))!=1:
                    continue
                neighbors=cKDTree(xyz[b]).query_ball_point(xyz[a],cfg["joint_near_mm"])
                matches=[]
                for u, js in zip(a,neighbors,strict=True):
                    if len(js):
                        r=b[js]
                        distance=np.linalg.norm(embedding[r]-embedding[u],axis=1)
                        k=int(distance.argmin())
                        matches.append((float(distance[k]),int(u),int(r[k])))
                extra_negative.extend(sorted(matches)[:pair_limit])
        def extra(original, options):
            used={tuple(sorted(pair)) for pair in original.tolist()}
            accepted=[]
            for _,u,v in sorted(options):
                pair=tuple(sorted((u,v)))
                if pair not in used:
                    used.add(pair)
                    accepted.append((u,v))
                    if len(accepted)==cap:
                        break
            return np.concatenate((original,np.asarray(accepted,dtype=np.int64).reshape(-1,2))),len(accepted)
        pos,npair=extra(positive,extra_positive)
        neg,nneg=extra(negative,extra_negative)
        additional.append((ids,group,n,pos,neg))
        diagnostics.append({"added_positive":npair,"added_adjacent_negative":nneg})
    return additional,diagnostics


def prepare(root,out,v17,plan,fold,sid,domain,model,device,cfg):
    allowed_training(plan,fold,sid)
    cloud=paths(root,v17,fold,sid,domain)
    raw,fused,index=measured(cloud)
    ref,card=targets(v17,fold,sid,domain,cloud)
    xyz=fused["xyz_mm"]
    quality=out/"quality"/fold/domain/f"{sid}.npz"
    qc=sealed(quality.with_suffix(".json"))
    check(quality,qc["sha256"])
    if (qc["target"],qc["cloud"])!=(card["sha256"],card["cloud_receipt"]):
        raise ValueError("Hard-example mask is tied to another geometry or target")
    reliable=npz(quality)
    np.testing.assert_array_equal(reliable["vertex_index"],ref["vertex_index"])
    conf=read_json(V9)
    inputs=geometry(xyz,device)
    centered_xyz=torch.from_numpy(centered(xyz,conf)).to(device)
    with torch.inference_mode():
        f=model.r2.features(*inputs)
        p=model.r2.out(f).softmax(-1)
        e=model.embed(centered_xyz,f,p,None).cpu().numpy()
        p=p.cpu().numpy()
    label=ref["part"]
    top=p.argmax(1)
    hard=(top!=label) & (p.max(1)>=cfg["hard_semantic_confidence"]) & reliable["hard"]
    ordinary=supervision(xyz,ref["truth"],label,conf["hard_negative_distance_mm"],61)
    revised,count=targeted_pairs(xyz,ref["owner"],ref["truth"],ordinary,reliable["hard"],e,cfg)
    tensor=lambda v: torch.as_tensor(v,device=device)
    def packed(pairs):
        return [(tensor(a),tensor(g),n,tensor(pos),tensor(neg)) for a,g,n,pos,neg in pairs]
    # Clone outside inference_mode so the semantic-head gradient can save features.
    return {"inputs":inputs,"xyz":centered_xyz,"shared":f.clone(),"labels":tensor(label.astype(np.int64)),
            "hard":tensor(hard),"ordinary":packed(ordinary),"targeted":packed(revised),
            "counts":{"points":len(label),"semantic":int((label>=0).sum()),"instance":int((ref["truth"]>=0).sum()),
                      "hard":int(hard.sum()),"hard_lumbar_to_sacrum":int((hard&(label<3)&(top==3)).sum()),
                      "hard_sacrum_to_lumbar":int((hard&(label==3)&(top<3)).sum()),
                      "hard_within_lumbar":int((hard&(label<3)&(top<3)).sum()),
                      "extra_positive":sum(x["added_positive"] for x in count),
                      "extra_adjacent_negative":sum(x["added_adjacent_negative"] for x in count),
                      "target_sha256":card["sha256"],"quality_sha256":qc["sha256"]}}


def fit(root,out,v17,plan,state,fold,arm,cfg):
    initializer=sealed(out/"initialization.json")["initialization"]
    start_info=model_card(state,fold,initializer)
    if start_info["held_overlap"]:
        raise ValueError(f"Training initialization has inherited held exposure in {fold}")
    folder=out/"training"/fold/arm
    model_path=folder/"pass-12.pt"
    if (folder/"fit.sha256").exists():
        stamp=sealed(folder/"fit.json")
        check(model_path,stamp["checkpoint"])
        return
    folder.mkdir(parents=True,exist_ok=True)
    joint=arm in JOINT
    target=arm.endswith("Target")
    device=torch.device("cuda")
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise ValueError("Authorized GPU allocation did not expose CUDA")
    seed=cfg["seed"]+((*FOLDS,"final").index(fold))
    torch.manual_seed(seed)
    model=network(start_info["path"],start_info["sha256"],device)
    domains=("D0","D1") if initializer=="E4" else ("D1",)
    scenes=sorted(plan["splits"][fold]["fit"])
    started=perf_counter()
    torch.cuda.reset_peak_memory_stats()
    cache={s:{d:prepare(root,out,v17,plan,fold,s,d,model,device,cfg) for d in domains} for s in scenes}
    opt=torch.optim.AdamW(objective_params(model,joint,cfg["lr"]),weight_decay=cfg["weight_decay"])
    inst_cfg=read_json(V9)
    curve,gradient,exposures=[],[],Counter()
    for epoch in range(1,cfg["passes"]+1):
        model.train()
        vals=[]
        for order in np.random.default_rng(seed+epoch).permutation(len(scenes)):
            sid=scenes[order]
            view=mixed_domain(epoch,int(order)) if initializer=="E4" else "D1"
            row=cache[sid][view]
            if joint:
                logits,embedding=model(row["inputs"],row["xyz"],inst_cfg)
                keep=torch.rand(len(embedding),device=device)<inst_cfg["point_keep_probability"]
                pairs=row["targeted" if target else "ordinary"]
                ins,parts=instance_loss(embedding,pairs,inst_cfg,keep)
                exposures["sampled_instance"]+=sum(int(keep[p[0]].sum()) for p in pairs)
            else:
                logits=model.r2.out(row["shared"])
                ins=logits.sum()*0
                parts=ins.repeat(4)
            sem=semantic_loss(logits,row["labels"])
            reg=stable_region_loss(logits,row["labels"],row["hard"] if target else None,
                                   cfg["hard_semantic_multiplier"])
            loss=sem+(cfg["region_weight"]*reg if target else 0)+(cfg["instance_weight"]*ins if joint else 0)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite fine-tuning objective")
            if not vals and epoch in (1,6,12):
                gradient.append({"pass":epoch,"semantic_shared":shared_grad(sem,model) if joint else 0.,
                                 "region_shared":shared_grad(reg,model) if joint and target else 0.,
                                 "instance_shared":shared_grad(ins,model) if joint else 0.,
                                 "semantic_head":float(torch.autograd.grad(loss,model.r2.out.weight,retain_graph=True)[0].norm())})
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            vals.append([float(z.detach()) for z in (loss,sem,reg,ins,*parts)])
            exposures["updates"]+=1
            exposures[f"{view}_scenes"]+=1
            for k in ("points","semantic","instance","hard"):
                exposures[f"{view}_{k}"]+=row["counts"][k] if k!="hard" or target else 0
        curve.append({"pass":epoch,"updates":exposures["updates"],"loss":np.mean(vals,axis=0)})
        if epoch in cfg["save_passes"]:
            path=folder/f"pass-{epoch}.pt"
            torch.save(model.state_dict(),path)
            receipt(folder/f"pass-{epoch}.json",{"sha256":file_sha256(path),"updates":exposures["updates"]})
        print(fold,arm,epoch,exposures["updates"],curve[-1]["loss"][:4],flush=True)
    receipt(folder/"fit.json",{"checkpoint":file_sha256(model_path),"initializer":start_info,
             "train":scenes,"inner":plan["splits"][fold]["inner"],"held":plan["splits"][fold]["held"],
             "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
             "parameters":74648,"semantic_weights_only":not joint,"targeted":target,
             "curve":curve,"loss_names":["total","semantic","region","instance","pull","push","regularization","hard_pair"],
             "gradient":gradient,"exposures":dict(exposures),"data":{s:{d:z["counts"] for d,z in v.items()} for s,v in cache.items()},
             "seconds":perf_counter()-started,"peak_gpu_bytes":torch.cuda.max_memory_allocated(),
             "gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"job":os.environ.get("SLURM_JOB_ID")})


def trained_card(out,fold,arm):
    path=out/"training"/fold/arm
    stamp=sealed(path/"fit.json")
    name=path/"pass-12.pt"
    check(name,stamp["checkpoint"])
    return {"path":str(name),"sha256":stamp["checkpoint"]}


def evaluated_arms(out,fold,phase,state):
    parent=sealed(out/"initialization.json")["initialization"]
    return {"Selected":model_card(state,fold,"Selected"),"Parent":model_card(state,fold,parent),
            **{k:trained_card(out,fold,k) for k in (HEAD if phase=="semantic" else JOINT)}}


def finalists(choice):
    if not choice["trained"]:
        return ()
    return JOINT if choice["model"] in JOINT else HEAD


def final_arms(out,fold,state):
    lock=sealed(out/"held_lock.json")
    check(out/"protocol_lock.json",lock["protocol"])
    models={m:model_card(state,fold,m) for m in CONTROLS}
    models.update({m:trained_card(out,fold,m) for m in finalists(lock["choice"])})
    return models


def links_to_reassessment(out,fold,phase,state):
    parent=sealed(out/"initialization.json")["initialization"]
    from_dir=out/"reassess"/"actor"/fold
    target=out/phase/"actor"/fold
    target.mkdir(parents=True,exist_ok=True)
    for scheme,m in (("Selected",state["checkpoints"][fold]["selected"]),("Parent",parent)):
        path=target/scheme
        if not path.exists():
            path.symlink_to(from_dir/m,target_is_directory=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("train-lock","qc","fit-semantic","fit-joint","fit-final"))
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    v17,plan=upstream(a.root)
    state=frozen(a.out)
    cfg=read_json(PROTOCOL)
    init = sealed(a.out/"initialization.json")
    train_lock = a.out/"training_lock.json"
    if a.action=="train-lock":
        receipt(train_lock,{"trainer":file_sha256(Path(__file__)),"initialization":file_sha256(a.out/"initialization.json"),
                            "protocol":file_sha256(PROTOCOL),"activated":init["train"],"job":os.getenv("SLURM_JOB_ID")})
        return
    record = sealed(train_lock)
    check(Path(__file__),record["trainer"])
    check(PROTOCOL,record["protocol"])
    check(a.out/"initialization.json",record["initialization"])
    if a.action=="qc":
        annotation_audit(a.root,a.out,v17,plan,cfg,a.shard,a.workers)
        return
    if not init["train"]:
        raise ValueError("Reassessment retained the no-training alternative")
    if a.action=="fit-final":
        fold="final"
        arms=finalists(sealed(a.out/"held_lock.json")["choice"])
    else:
        fold=FOLDS[a.shard]
        arms=HEAD if a.action=="fit-semantic" else JOINT
        if arms==JOINT and not sealed(a.out/"semantic_decision.json")["joint"]:
            raise ValueError("Fitting-side joint gate did not pass")
        links_to_reassessment(a.out,fold,a.action.removeprefix("fit-"),state)
    for arm in arms:
        fit(a.root,a.out,v17,plan,state,fold,arm,cfg)


if __name__=="__main__":
    main()
