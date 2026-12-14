"""Rebuild the arm-local anatomical decoder and replay side controls."""

import argparse

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v11_data import V9
from .stage1_landmark_v11_model import centered,geometry
from .stage1_landmark_v17 import decoder
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v17_actor import context,infer
from .stage1_landmark_v24_decoder import spatial_components
from .stage1_landmark_v25_routing import confidence_route
from .stage1_landmark_v26 import phase_cases, route_threshold, same_a2, upstream
from .stage1_landmark_v27 import load_scene
from .stage1_landmark_v30 import original as v30_original
from .stage1_landmark_v31_data import PROTOCOL, load
from .stage1_landmark_v31_sequence import sequence_observations,scores
from .stage1_landmark_v31_side import frame_controls,old_official
from .stage1_landmark_v31_train import load_checkpoint,observations,variants
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v92_evaluate import npz


def route(out,phase,fold,sid,name,epoch=12):
    return out/"anatomy"/phase/fold/sid/f"{name}-{epoch}"


def predict_model(out,fold,name,epoch,observation):
    device=torch.device("cpu")
    model,checkpoint=load_checkpoint(out,fold,name,epoch,device)
    xyz=observation["xyz"]
    inputs=geometry(xyz,device)
    ctr=torch.as_tensor(centered(xyz,read_json(V9)))
    with torch.inference_mode():
        if name in ("B3","B3Geometry"):
            pick=sealed(out/"observation_gate.json")["selected"]["source"]
            p,e,_=model(inputs,ctr,torch.as_tensor(observations(observation,pick)),
                        torch.as_tensor(observation["view_mask"].any(1)).float())
        else:
            p,e=model(inputs,ctr)
    return p.softmax(-1).numpy(),e.numpy(),checkpoint


def decode_scene(root,out,fold,xyz,mapping,probability,embedding):
    dec=decoder(root)
    info={"xyz_mm":xyz,"vertex_index":np.arange(len(xyz)),"raw_to_fused":mapping,
          "probability":probability,"embedding":embedding}
    routed=confidence_route(info,dec["decoder"],dec["decoder_factor"],threshold=route_threshold(out,fold))
    return {**info,**{k:routed[k] for k in ("semantic","membership","centers_xyz_mm","center_part",
        "center_instance_id","center_support","center_status","center_accepted")},"decoder_eligible":routed["admitted"]}


def evidence_partition(pred,raw,side):
    """One physical and embedding-supported split, or one compatible merge per group."""
    xyz=pred["xyz_mm"]; e=pred["embedding"]; part=pred["semantic"]
    member=pred["membership"]; z=member.copy()
    lanes=raw["lane"]; mapping=pred["raw_to_fused"]
    receipts=[]; reserved=set()
    ids={int(i):np.flatnonzero(member==i) for i in np.unique(member[member>=0])}
    idx=max(ids,default=-1)+1
    for i,s in ids.items():
        if len(s)<32:
            continue
        cc=spatial_components(xyz[s],4.)
        parts=sorted([s[cc==j] for j in np.unique(cc)],key=len,reverse=True)
        if len(parts)<2 or min(map(len,parts[:2]))<max(16,.2*len(s)):
            continue
        left,right=parts[:2]
        if len(left)+len(right)<.97*len(s):
            continue
        if len(np.unique(lanes[np.isin(mapping,left)]))<2 or len(np.unique(lanes[np.isin(mapping,right)]))<2:
            continue
        c0,c1=[np.median(e[y],axis=0) for y in (left,right)]
        gap=float(cKDTree(xyz[left]).query(xyz[right])[0].min())
        separated=np.linalg.norm(c0-c1)>.35+max(np.median(np.linalg.norm(e[y]-c,axis=1))
                                               for y,c in ((left,c0),(right,c1)))
        opposite=(np.mean(side[left]==0)>.8 and np.mean(side[right]==1)>.8 or
                  np.mean(side[left]==1)>.8 and np.mean(side[right]==0)>.8)
        if gap>=5. and (separated or opposite):
            z[right]=idx
            receipts.append({"kind":"split","original":i,"new":idx,"gap_mm":gap,
                             "opposite_side":bool(opposite),"units":[len(left),len(right)]})
            reserved.add(i);idx+=1
    for i,s in ids.items():
        if i in reserved:
            continue
        valid_side=np.unique(side[s][side[s]>=0])
        if len(valid_side)!=1 or not len(s):
            continue
        c=np.median(e[s],axis=0)
        tree=cKDTree(xyz[s])
        for j,t in ids.items():
            if j<=i or j in reserved or part[t[0]]!=part[s[0]]:
                continue
            other=np.unique(side[t][side[t]>=0])
            if not np.array_equal(other,valid_side) or np.linalg.norm(c-np.median(e[t],axis=0))>.08:
                continue
            if abs(np.median(xyz[s,0])-np.median(xyz[t,0]))>3:
                continue
            d=tree.query(xyz[t])[0]
            if (d<=3.).sum()>=8:
                z[t]=i
                receipts.append({"kind":"merge","original":j,"new":i,"near_points":int((d<=3).sum())})
                reserved.update((i,j))
                break
    assert np.array_equal(z>=0,member>=0)
    return z,receipts


def scene(root,out,v17,plan,phase,fold,sid,arm,epoch):
    start=perf_counter()
    name="reassess" if phase=="inner" else "held"
    cloud,raw,fused,mapping=same_a2(root,v17,plan,fold,sid,name)
    if arm=="B0":
        d,card,p=load_scene(out,plan,"fitting" if phase=="inner" else "held","E3",fold,sid)
    else:
        d=route(out,phase,fold,sid,arm,epoch)
        data=load(out,phase,fold,sid)[0]
        np.testing.assert_array_equal(data["xyz"],fused["xyz_mm"])
        probability,embedding,ckpt=predict_model(out,fold,arm,epoch,data)
        p=decode_scene(root,out,fold,data["xyz"],mapping,probability,embedding)
        stage=fold if fold!="final" else plan["cases"][sid]["cohort"]
        infer(d,sid,plan["cases"][sid]["cohort"],fold,p,cloud,ckpt,context(root,stage))
        card=sealed(d/"actor.json");p=npz(d/"prediction.npz")
    np.testing.assert_array_equal(p["xyz_mm"],fused["xyz_mm"])
    np.testing.assert_array_equal(p["raw_to_fused"],mapping)
    prior=sealed(out.parent/"sonogym-v29"/"priors"/f"{fold}.json")
    sides,frames,local,unc=frame_controls(p,raw,card["nodes"],card["anchors"],prior)
    refined,actions=evidence_partition(p,raw,sides["S0"]) if phase=="inner" else (p["membership"],[])
    dest=out/"actors"/phase/fold/sid/f"{arm}-{epoch}.npz"
    h=emit(dest,vertex_index=p["vertex_index"],member=p["membership"],refined=refined,
           local=local,unc=unc,**sides)
    receipt(dest.with_suffix(".json"),{"arrays":h,"actor_source":str(d),"actor_sha256":file_sha256(d/"actor.json"),
                 "checkpoint":card["model_b"],"seconds":perf_counter()-start,"frames":frames,
                 "partition_test":actions,"arm":arm,"epoch":epoch,"fold":fold,"sid":sid})
    print(phase,fold,sid,arm,epoch,len(card["inventory"]),len(actions),round(perf_counter()-start,2),flush=True)


def controls(root,out,v17,plan,fold,sid,cfg):
    prior=sealed(out.parent/"sonogym-v30"/"e0_offsets"/f"{fold}.json")
    pred,raw,rows,anchors,old,seal=old_official(root,v17,plan,fold,sid)
    args=frame_controls(pred,raw,rows,anchors,prior)
    sides,frames,local,unc=args
    file=out/"controls"/f"{sid}.npz"
    digest=emit(file,level=pred["level"],part=pred["semantic"],member=pred["membership"],
                xyz_mm=pred["xyz_mm"],vertex_index=pred["vertex_index"],local=local,uncertainty=unc,**sides)
    data,_=load(out,"held",fold,sid)
    summaries={}
    for model in ("Selected","JLong","E0"):
        src=out.parent/"sonogym-v30"/"actor"/"held"/model/fold/f"{sid}.npz"
        stamp=sealed(src.with_suffix(".json"))
        check(src,stamp["arrays"])
        a=npz(src)
        p,c,pool,_,info=v30_original(root,out.parent/"sonogym-v30",v17,plan,model,fold,sid,"held")
        np.testing.assert_array_equal(a["original"][:,0],p["semantic"])
        np.testing.assert_array_equal(a["original"][:,1],p["level"])
        rs,_,mapping=measured(Path(c["reconstruction_dir"]))
        offsets=prior if model=="E0" else sealed(out.parent/"sonogym-v29"/"priors"/f"{fold}.json")
        side,ff,l,u=frame_controls(p,rs,c["nodes"],c["anchors"],offsets)
        for k in ("S0","S1","S2"):
            np.testing.assert_array_equal(side[k],a[k])
        summaries[model]={"score_source":str(src),"sha256":stamp["arrays"],"frame":ff}
        if model=="Selected":
            trace=sealed(Path(info["trace"]))
            scenes,tracks=sequence_observations(data,rs,p["membership"],mapping,{r["id"]:r for r in c["nodes"]},
                                                c["anchors"],trace["landmark"],trace["spacing"],cfg)
            summaries[model].update(sequence_coverage=scenes,paths=tracks,
                candidate_evidence=scores(pool,tracks),landmark_status=trace["landmark"]["status"],
                landmark_ambiguous=trace["landmark"].get("ambiguous",True),
                pool_trace=str(info["trace"]), graph_source=str(c["reconstruction_dir"]),
                wrong_gap_proxy_count=trace["landmark"].get("wrong_gap_proxy_count",0))
    receipt(file.with_suffix(".json"),{"sid":sid,"fold":fold,"arrays":digest,"official_actor":seal,
             "official_anchor":old["anchor"],"frames":frames,"controls":summaries})
    print("Exact side controls",sid,len(summaries["Selected"]["paths"]),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    p.add_argument("phase",choices=("fit-actor","actor","controls"))
    p.add_argument("--workers",type=int,default=1);p.add_argument("--shard",type=int,default=0)
    a=p.parse_args()
    torch.set_num_threads(1)
    v17,plan=upstream(a.root)
    cfg=read_json(PROTOCOL)
    if a.phase=="controls":
        for fold,sid in phase_cases(plan,"held")[a.shard::a.workers]:
            controls(a.root,a.out,v17,plan,fold,sid,cfg)
        return
    phase="inner" if a.phase=="fit-actor" else "held"
    if phase=="inner":
        arms=[(v,i) for v in variants(a.out) for i in ((12,) if v=="B0" else cfg["save_passes"])]
    else:
        lock=sealed(a.out/"selection.json")
        arms=[("B0",12),(lock["representation"],lock["pass"])]
        arms=list(dict.fromkeys(arms))
    tasks=[(f,s,arm,e) for f,s in phase_cases(plan,"fitting" if phase=="inner" else "held") for arm,e in arms]
    for f,s,arm,e in tasks[a.shard::a.workers]:
        scene(a.root,a.out,v17,plan,phase,f,s,arm,e)


if __name__=="__main__":
    main()
