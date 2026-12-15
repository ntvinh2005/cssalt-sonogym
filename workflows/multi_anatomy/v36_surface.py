"""Seal archive-only connectivity measurements before opening reference ownership."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .v36_surface_graph import distinct_lanes,graphs,measure_all,observed_links,registered

PROTOCOL=Path("experiments/multi_anatomy/v36_surface/protocol.json")
A3="stage1-model-a-v3-20261211"
V17="stage1-model-b-v17-20261211"


def public_pose(root,case,dataset):
    d=root/A3/"supervision"/case
    card=dataset["cases"][case]
    check(d/"rays.npz",card["files"]["rays.npz"])
    check(d/"images.npy",card["files"]["images.npy"])
    with np.load(d/"rays.npz",allow_pickle=False) as z:
        # Explicit whitelist excludes ownership, interfaces, and reference labels.
        pose={k:z[k] for k in ("frame","lane","origin","basis")}
    packed=np.column_stack((np.round(pose["origin"]/4),np.round(pose["basis"][:,:,2]/.15)))
    pose["view_cell"]=np.unique(packed,axis=0,return_inverse=True)[1]
    return pose,card["files"]


def existing(root,work,case,pose):
    d,= (work/"sonogym-v32/inventory").glob(f"*/{case}")
    base,stamp=read_map(d/"E0-S1.npz")
    repair=Path(sealed(work/"sonogym-v34/repair/actor_seal.json")["maps"][case])
    v34,card=read_map(repair.with_suffix(".npz"))
    d=Path(stamp["source"]["source"])
    check(d/"actor.json",stamp["source"]["actor_hash"])
    actor=sealed(d/"actor.json")
    check(d/"prediction.npz",actor["sha256"])
    pred=npz(d/"prediction.npz")
    cloud=Path(actor["reconstruction_dir"])
    cloud_receipt=sealed(cloud/"actor.json")
    raw,fused,index=measured(cloud)
    for name,a,b in (("geometry",base["xyz_mm"],fused["xyz_mm"]),("actor geometry",pred["xyz_mm"],base["xyz_mm"]),
                     ("map geometry",v34["xyz_mm"],base["xyz_mm"]),("vertex",v34["vertex"],base["vertex"]),
                     ("membership",pred["membership"],base["membership"]),("repair membership",v34["membership"],base["membership"]),
                     ("part",v34["part"],base["part"]),("side",v34["side"],base["side"]),("raw fusion",pred["raw_to_fused"],index)):
        if not np.array_equal(a,b):
            raise ValueError(f"{case} E0 archive differs for {name}")
    frame,err=registered(raw,pose)
    receipts=dict(endpoint=stamp["sha256"],v34=card["sha256"],raw=cloud_receipt["files"]["A_raw.npz"],
                  e2=stamp["source"]["actor_hash"])
    return base,pred,actor,(raw,fused["xyz_mm"],index,frame,err,base["membership"]),receipts


def a2(work,case,base,pose):
    p,=(work/"sonogym-v31/observation/held").glob(f"*/{case}.npz")
    card=sealed(p.with_suffix(".json"))
    check(p,card["arrays"])
    d=Path(card["cloud"])
    check(d/"actor.json",card["cloud_seal"])
    raw,fused,index=measured(d)
    xyz=fused["xyz_mm"]
    frame,err=registered(raw,pose)
    with np.load(p,allow_pickle=False) as obs:
        for x,y in ((xyz,obs["xyz"]),(raw["frame"],obs["raw_frame"]),(raw["lane"],obs["raw_lane"]),
                    (raw["pixel_row"],obs["raw_pixel"][:,0]),(raw["pixel_col"],obs["raw_pixel"][:,1]),
                    (index[obs["raw_order"]],np.repeat(obs["vertex_index"],np.diff(obs["raw_ptr"])))):
            np.testing.assert_array_equal(x,y)
        lanes=obs["lanes"]
    np.testing.assert_equal((len(xyz),len(index),int((lanes>1).sum())),
                            (card["vertices"],card["raw_hits"],card["multiple_lanes"]))
    distance,nearest=cKDTree(base["xyz_mm"]).query(xyz,k=2)
    near=base["membership"][nearest]
    good=(distance[:,0]<=2)&((near[:,0]==near[:,1])|(distance[:,1]-distance[:,0]>=.25))
    # Ambiguous measurements stay as surface points and cannot become endpoints.
    member=np.where(good,near[:,0],-1)
    # A point that could belong to a competing measured cluster ends the route.
    blocked=np.where((distance[:,0]<=2)&~good&(near[:,0]>=0),near[:,0],-1)
    receipt_data=dict(observations=card["arrays"],frames=card["frames"],raw_hits=card["raw_hits"],
                      vertices=card["vertices"],multiple_lanes=card["multiple_lanes"],checkpoint=card["A2_checkpoint"])
    return (raw,xyz,index,frame,err,member),receipt_data,blocked


def nodes(base,pred):
    out={}
    mem=base["membership"]
    for k in np.unique(mem[mem>=0]):
        ix=np.flatnonzero(mem==k)
        if len(ix)<6:
            continue
        part=np.bincount(base["part"][ix],minlength=4)
        p=part.argmax()
        if p>=3 or part[p]<.8*len(ix):
            continue
        sides=base["side"][ix]
        s=int(np.median(sides)) if p<2 else 2
        q=base["xyz_mm"][ix]
        emb=np.mean(pred["embedding"][ix],axis=0)
        out[int(k)]=dict(indices=ix,part=int(p),side=s,center=np.median(q,axis=0),embedding=emb,
                         extent=np.quantile(q,.9,axis=0)-np.quantile(q,.1,axis=0))
    return out


def combinations_on_geometry(endpoints,cfg):
    out=[]
    for i,j in combinations(sorted(endpoints),2):
        a,b=endpoints[i],endpoints[j]
        delta=np.abs(a["center"]-b["center"])
        center=np.linalg.norm(delta)
        if center<=cfg["candidate_center_distance_mm"] and delta[0]<=cfg["candidate_longitudinal_distance_mm"]:
            p=("TP","SAP","SP")
            family="–".join(sorted((p[a["part"]],p[b["part"]])))
            if a["part"]==b["part"] and a["part"]<2:
                family+=" bilateral" if {a["side"],b["side"]}=={0,1} else " other side"
            out.append((i,j,family,delta,center,float(np.linalg.norm(a["embedding"]-b["embedding"]))))
    return out


def corridor(xyz,tree,member,xa,xb,cfg):
    mid=(xa+xb)/2
    delta=xb-xa
    distance=np.linalg.norm(delta)
    radius=cfg["corridor_radius_mm"]
    selection=np.asarray(tree.query_ball_point(mid,distance/2+radius),dtype=int)
    t=np.clip((xyz[selection]-xa)@delta/max(.01,distance**2),0,1)
    use=(t>.08)&(t<.92)&(np.linalg.norm(xyz[selection]-(xa+t[:,None]*delta),axis=1)<=radius)
    sample=selection[use]
    slot=max(1,int(np.ceil(.84*distance/cfg["corridor_bin_mm"])))
    free=member[sample]<0
    count=len(np.unique(np.floor((t[use][free]-.08)/.84*slot).astype(int)))
    return int(free.sum()),count/slot,int((~free).sum())


def score_route(data,endpoints,pairs,actor,pose,cfg,blocked=None):
    raw,xyz,member_raw,frame,err,member=data
    raw["view_cell"]=pose["view_cell"][frame]
    tree=cKDTree(xyz)
    lane_count=distinct_lanes(member_raw,raw,len(xyz))
    qualified={}
    for g,row in endpoints.items():
        at=np.flatnonzero(member==g)
        if len(at)>=max(6,.6*len(row["indices"])):
            qualified[g]=at
    attempts=[(i,j) for i,j,*_ in pairs if i in qualified and j in qualified]
    group_trees={g:cKDTree(xyz[ids]) for g,ids in qualified.items()}
    merged=np.where((member<0)&(blocked>=0),blocked,member) if blocked is not None else member
    witnessed=observed_links(raw,pose,frame,member_raw,len(xyz),cfg)
    graphs_,normal,normal_mask=graphs(xyz,tree,witnessed,cfg)
    scores=measure_all(xyz,merged,qualified,attempts,raw,member_raw,witnessed,graphs_,normal,normal_mask,cfg)
    probabilities={}
    for n,(i,j) in enumerate(actor["edges"]):
        probabilities[min(i,j),max(i,j)]={k:float(v[n][4]) for k,v in actor["probabilities"].items()}
    rows=[]
    for i,j,family,delta,c,embedding in pairs:
        e=probabilities.get((i,j),{})
        row=dict(i=i,j=j,part_pair=family,center_mm=c,longitudinal_mm=float(delta[0]),lateral_mm=float(delta[1]),
                 depth_mm=float(delta[2]),embedding_distance=embedding,e2=e.get("E2_only",e.get("learned")),
                 e2_geometric=e.get("geometric"),e2_learned=e.get("learned"),arms={})
        if i in qualified and j in qualified:
            aa,bb=qualified[i],qualified[j]
            d,to=group_trees[j].query(xyz[aa])
            a=int(d.argmin())
            dist=float(d[a])
            intermediate,cover,other=corridor(xyz,tree,merged,xyz[aa[a]],xyz[bb[to[a]]],cfg)
            density=float(min(len(aa)/max(1,np.prod(endpoints[i]["extent"]+2)),
                              len(bb)/max(1,np.prod(endpoints[j]["extent"]+2))))
            support=float(min((lane_count[aa]>1).mean(),(lane_count[bb]>1).mean()))
            arms={m:scores[i,j,m] for m in graphs_}
            possible=all(lane_count[g].sum()>=6 for g in (aa,bb))
            # Corridor coverage is a bracket on observed support, never a ground-truth disconnection.
            bracket="intermediate" if cover>=.70 else "partial" if intermediate>=3 else "insufficient"
            if arms["B1"]["path"]:
                bracket="intermediate"
            elif arms["B0"]["path"] and bracket!="intermediate":
                bracket="uncertain provenance"
            for m,v in arms.items():
                v["state"]="connected" if v["path"] else (
                    "no supported path" if possible and cover>=.70 and intermediate>=3 else "unknown")
            row.update(nearest_mm=dist,intermediate=intermediate,corridor_fraction=float(cover),blocked=other,
                       density=density,lane_support=support,availability=bracket,arms=arms)
        else:
            row.update(availability="unmapped endpoint",nearest_mm=None,corridor_fraction=None,lane_support=None,density=None)
        rows.append(row)
    counts=dict(points=len(xyz),echoes=len(member_raw),multi_lane=int((lane_count>1).sum()),
                maximum_reprojection_mm=err,endpoint_clusters=len(qualified),pairs=len(rows),
                native_links=witnessed.get("native_links",0),temporal_links=witnessed.get("temporal_links",0),
                **{m+"_edges":len(e[0]) for m,e in graphs_.items()})
    return rows,counts


def actor_stage(root,work,out,cases,dataset,cfg):
    result={}
    for case in cases:
        t=perf_counter()
        pose,hashes=public_pose(root,case,dataset)
        base,pred,actor,source,stamps=existing(root,work,case,pose)
        endpoints=nodes(base,pred)
        ep=combinations_on_geometry(endpoints,cfg)
        rows,e0counts=score_route(source,endpoints,ep,actor,pose,cfg)
        source2,a2card,blocked=a2(work,case,base,pose)
        rows2,a2counts=score_route(source2,endpoints,ep,actor,pose,cfg,blocked)
        receipt(out/"actor"/f"{case}.json",
                dict(case=case,cohort=dataset["cases"][case]["cohort"],inputs=stamps|hashes,
                     a2_inputs=a2card,counts={"E0":e0counts,"A2":a2counts},pairs={"E0":rows,"A2":rows2},
                     duration_s=perf_counter()-t))
        result[case]=file_sha256(out/"actor"/f"{case}.json")
        print(case,e0counts["pairs"],sum(x["arms"].get("B1",{}).get("state")=="connected" for x in rows),
              sum(x["arms"].get("B1",{}).get("state")=="connected" for x in rows2),flush=True)
    receipt(out/"actor_seal.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","work","out"):
        p.add_argument(k,type=Path)
    p.add_argument("phase",choices=("preflight","full"))
    p.add_argument("--revision",required=True)
    a=p.parse_args()
    start=perf_counter()
    cfg=json.loads(PROTOCOL.read_text())
    data=sealed(a.root/A3/"dataset.json")
    plan=sealed(a.root/V17/"plan.json")
    fit=cfg["preflight_cases"]
    if not set(fit)<=set(plan["splits"][cfg["preflight_fitting_fold"]]["fit"]):
        raise ValueError("Preflight must use fitting anatomies")
    cases=fit if a.phase=="preflight" else sorted(set(data["cases"])-set(fit))
    if a.phase=="full":
        gate=sealed(a.out.parent/"preflight/gate.json")
        if not gate["expand"] or gate["protocol"]!=file_sha256(PROTOCOL) or gate["actor_code"]!=file_sha256(Path(__file__)):
            raise ValueError("Preflight gate or method lock failed")
    result=actor_stage(a.root,a.work,a.out,cases,data,cfg)
    if a.phase=="preflight":
        arm_available=[sum(r["availability"]=="intermediate" for case in cases for r in sealed(
            a.out/"actor"/f"{case}.json")["pairs"][key]) for key in ("E0","A2")]
        receipt(a.out/"gate.json",dict(expand=any(arm_available),measured_intermediate=arm_available,
                protocol=file_sha256(PROTOCOL),actor_code=file_sha256(Path(__file__)),cases=cases))
    else:
        from .v36_surface_evaluate import run
        run(a.root,a.work,a.out,cfg)
    receipt(a.out/"execution.json",dict(revision=a.revision,job=os.getenv("SLURM_JOB_ID"),stage=a.phase,
            seconds=perf_counter()-start,protocol=file_sha256(PROTOCOL),cases=cases))


if __name__=="__main__":
    main()
