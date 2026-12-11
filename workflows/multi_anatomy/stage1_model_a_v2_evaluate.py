"""Evaluate native maps and paired physical support after the actor seal."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v5_data import BONE_CODES,anatomy_geometry,owner_labels,reject_conflicting_voxels,side_labels,transfer
from .stage1_landmark_v6_data import LUMBAR,V5CFG,check,sealed
from .stage1_landmark_v7_study import reference
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v8_evaluation import references
from .stage1_landmark_v81_data import CODES,emit,ownership,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_rules import positions
from .stage1_landmark_v131_run import cluster_score,qualified_anchor
from .stage1_landmark_v134a_evaluate import score,perfect_mask
from .stage1_landmark_v134b_priors import qualified_owners
from .stage1_landmark_v138_run import config
from .stage1_landmark_v150 import chart_sources
from .stage1_landmark_v161_surface import bin_keys,surfaces
from .stage1_learned_surface import classify,performance
from .stage1_model_a_v2 import project
from .stage1_model_a_v2_data import ARMS,BASE,OBS,SCAN,SPEC
from .stage1_multilane_clouds import read_cloud
from .stage1_multilane_evaluate import exterior_faces


def reduction(xyz,code=None,spacing=3.):
    """A fixed first measured sample per physical bin, excluding mixed identities."""
    if not len(xyz):
        return np.empty(0,dtype=int)
    voxels=np.floor(xyz/spacing).astype(np.int64)
    _,at,ix=np.unique(voxels,axis=0,return_index=True,return_inverse=True)
    if code is None:
        return at
    code=np.asarray(code,dtype=np.int32)
    lo=np.full(len(at),np.iinfo(code.dtype).max,dtype=code.dtype)
    hi=np.full_like(lo,-1)
    np.minimum.at(lo,ix,code)
    np.maximum.at(hi,ix,code)
    return at[lo==hi]


class Geometry:
    def __init__(self,root,sid,source,rays):
        self.public=Path(source["public"])
        self.inventory=sealed(root/OBS/"observability"/sid/"inventory.json")
        label,seg,register,metrics,_=chart_sources(root,sid,SimpleNamespace(public=self.public))
        self.sim=nib.load(label)
        self.seg=nib.load(seg)
        volume=np.asarray(self.sim.dataobj,dtype=np.uint8)
        rotation=np.asarray(metrics["native_to_base_rotation"])
        translation=np.asarray(metrics["native_to_base_translation_mm"])
        self.r1,self.r2=(read_cloud(register.with_name(f"{name}_raw.npz")) for name in ("R1","R2"))
        self.proposal,self.valid,self.boundary,self.owners=owner_labels(self.r2,self.sim,volume,self.seg,metrics,
                                                                      self.public.parent,V5CFG)
        self.valid &= np.isin(self.r2["level"],CODES)
        volume_surfaces,*_=exterior_faces(volume,np.isin(volume,BONE_CODES))
        self.surface_xyz=volume_surfaces@rotation.T+translation
        self.tree=cKDTree(self.surface_xyz)
        self.by_part=surfaces(root,self.inventory)
        _,self.mid=anatomy_geometry(volume,self.sim.affine)
        fixed={"label":self.proposal,"level":self.r2["level"],"owner_ijk":self.owners}
        side_labels(fixed,self.sim.affine,self.mid,V5CFG["boundary_side_deadband_mm"])
        frame=np.searchsorted(rays["frame"],self.r2["frame"])
        present=(frame<len(rays["frame"]))&(rays["frame"][frame.clip(0,len(rays["frame"])-1)]==self.r2["frame"])
        np.testing.assert_array_equal(present,np.ones(len(present),bool))
        c=self.r2["pixel_col"]
        row=rays["target"][frame,c]
        observed=(row>=0)&(row<200)
        o=np.flatnonzero(observed)
        echo=project(rays,row[o],c[o],frame[o])
        self.echo_xyz=echo[reduction(echo)]
        recognized=self.valid[o]&~self.boundary[o]&np.isin(fixed["label"][o],(0,1,2,3))
        side=fixed["side"][o]
        owner=self.r2["level"][o]
        part=fixed["label"][o]
        success=recognized&((side>=0)|(part==3))
        idx=np.flatnonzero(success)
        selected=idx[reduction(echo[idx],(owner[idx]*16+part[idx]*4+side[idx]+1))]
        self.fixed={"xyz":echo[selected],"owner":np.where(part[selected]==3,0,32-owner[selected]),
                    "part":part[selected],"side":side[selected],"frame":self.r2["frame"][o[selected]],
                    "column":c[o[selected]]}
        self.full=np.concatenate([r["full"] for r in self.by_part.values()])
        self.visible=np.concatenate([r["visible"] for r in self.by_part.values() if len(r["visible"])])
        self.full=self.full[reduction(self.full)]
        self.visible=self.visible[reduction(self.visible)]

    def native(self,raw,fused,pred):
        a,b=(transfer(c,self.r2,self.proposal,self.valid,self.boundary,self.owners,self.tree,V5CFG) for c in (raw,fused))
        reject_conflicting_voxels(raw,fused,a,b,1.5)
        owned,conflict,competing,_=ownership(fused,self.r2,self.valid,a,b,pred["raw_to_fused"],1.5)
        part=np.where((owned>0)&np.isin(b["label"],(0,1,2,3)),b["label"],-1)
        side_labels(b,self.sim.affine,self.mid,V5CFG["boundary_side_deadband_mm"])
        side=np.where(part>=0,b["side"],-1)
        instance=np.where(np.isin(owned,LUMBAR),owned-27,np.where(owned==25,-2,np.where(owned==26,-3,-1)))
        record={"xyz":fused["xyz_mm"],"owner_level":owned,"semantic":part,"side":side,"instance":instance}
        truth,rows,_=references(record,{"map":pred["raw_to_fused"],"frame":raw["frame"],"lane":raw["lane"]},
                               read_json(V8))
        owner,part,side,lumbar,sacrum,joint=reference(record)
        return {"owner":owner,"part":part,"side":side,"lumbar":lumbar,"sacrum":sacrum,"joint":joint,
                "truth":truth,"references":rows}, {"qualified":int((owned>0).sum()),
                "conflicting":int(conflict.sum()),"competing":int(competing.sum())}

    def fixed_result(self,pred):
        d,i=cKDTree(pred["xyz_mm"]).query(self.fixed["xyz"])
        take=d<=2.
        idx=i.clip(0,max(0,len(pred["xyz_mm"])-1))
        if not len(pred["xyz_mm"]):
            return take,take,take, np.full(len(i),-1)
        part=pred["semantic"][idx]
        side=np.where(part==2,2,pred["side"][idx])
        part_ok=take&(part==self.fixed["part"])
        part_level=part_ok&((pred["level"][idx]==self.fixed["owner"])|(part==3))
        all_ok=part_level&((side==self.fixed["side"])|(part==3))
        return take,part_level,all_ok,np.where(take,i,-1)

    def geometry(self,xyz,original=None):
        actor=cKDTree(xyz)
        view={}
        for name,ref in (("full",self.full),("first_hit",self.visible),("echo",self.echo_xyz)):
            d=actor.query(ref)[0]
            view[name]={"count":len(ref),"within_1":int((d<=1).sum()),"within_2":int((d<=2).sum()),
                        "within_5":int((d<=5).sum()),"median_mm":float(np.median(d)), "p90_mm":float(np.quantile(d,.9))}
            if original is not None:
                before=original.query(ref)[0]<=2.
                now=d<=2.
                view[name].update(recovered=int((now&~before).sum()),lost=int((before&~now).sum()),
                                  previously=int(before.sum()))
        accuracy=self.tree.query(xyz)[0]
        by_group={}
        for name,rec in self.by_part.items():
            points=rec["visible"][reduction(rec["visible"])]
            if len(points):
                d=actor.query(points)[0]
                row={"visible_bins":len(points),"covered_2":int((d<=2).sum())}
                if original is not None:
                    before=original.query(points)[0]<=2.
                    row.update(gained=int(((d<=2)&~before).sum()),lost=int(((d>2)&before).sum()))
                by_group[name]=row
        view.update(point_distance_median_mm=float(np.median(accuracy)),point_distance_p90_mm=float(np.quantile(accuracy,.9)),
                    outliers_5=int((accuracy>5.).sum()),points=len(xyz),extent_mm=np.ptp(xyz,axis=0),
                    visible_by_identity=by_group)
        return view


def columns(rays,model,cfg,cloud,threshold):
    row,confidence,none=(model[k] for k in ("row","confidence","none"))
    target=rays["target"]
    assert target.shape==row.shape
    pos,neg,accepted,error=classify(target,row,confidence,none,threshold,cfg)
    scored=performance(target,row,confidence,none,threshold,cfg)
    known_frame=np.searchsorted(rays["frame"],cloud["frame"])
    emitted=np.zeros_like(accepted)
    emitted[known_frame,cloud["pixel_col"]]=True
    def f(m):
        match=m&pos&(error<=cfg["matching_mm"])
        hits=int(match.sum())
        den=int((m&(pos|neg)).sum())
        return {"matched":hits,"accepted_known":den,"accepted_ignore":int((m&~(pos|neg)).sum()),
                "false_none":int((m&neg).sum()),"f1":2*hits/(den+int(pos.sum())),
                "depth_median":float(np.median(error[match])) if hits else None,
                "depth_p90":float(np.quantile(error[match],.9)) if hits else None,
                "depth_p95":float(np.quantile(error[match],.95)) if hits else None}
    emitted_metrics=f(emitted)
    prec=[]
    for t in cfg["threshold_grid"]:
        p=f((confidence>=t)&(confidence>none))
        prec.append({"threshold":t,**p})
    match=(error<=cfg["matching_mm"])&pos
    qualified=pos|neg
    bins=[]
    for low in np.linspace(0,1,11)[:-1]:
        m=qualified&(confidence>=low)&(confidence<low+.1)
        bins.append({"low":float(low),"n":int(m.sum()),"matches":int((m&match).sum()),
                     "confidence_sum":float(confidence[m].sum())})
    n_hit=int((rays["interface"]>=0).sum())
    loss={"geometric_columns":n_hit,"verified_echo":int(pos.sum()),"geometric_without_verified_echo":int(n_hit-pos.sum()),
          "observable_NONE_predicted":int((pos&(none>=confidence)).sum()),
          "observable_incorrect_depth":int((pos&(none<confidence)&~match).sum()),
          "correct_depth_below_threshold":int((match&(none<confidence)&~emitted).sum()),
          "qualified_accepted_correct":int((match&emitted).sum())}
    return {"operating":scored,"emitted":emitted_metrics,"precision_recall":prec,"reliability":bins,"loss":loss,
            "ignore_rate":float((emitted&~(pos|neg)).sum()/max(1,(~(pos|neg)).sum()))}


def native_score(pred,numbering,ref,inventory):
    mask=perfect_mask(pred,ref)
    x=positions(pred["xyz_mm"],config()[1])
    structure=cluster_score(pred,ref)
    edge=qualified_anchor(x,ref,config()[1])
    values=score(pred,numbering,ref,structure,edge,mask)
    part=pred["semantic"]
    side=np.where(part==2,2,pred["side"])
    qualified=mask.target & (ref["side"]>=0)
    joint=qualified & (pred["level"]==ref["owner"]) & (part==ref["part"]) & (side==ref["side"])
    by_part={}
    for i in range(4):
        actual=ref["part"]==i
        predicted=part==i
        known=ref["part"]>=0
        tp=int((actual&predicted).sum())
        fp=int((known&~actual&predicted).sum())
        fn=int((actual&~predicted).sum())
        by_part[str(i)]={"tp":tp,"fp":fp,"fn":fn,"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
                         "f1":2*tp/max(1,2*tp+fp+fn)}
    counters={int(i):np.bincount(ref["owner"][mask.target&(pred["membership"]==i)],minlength=6)
              for i in np.unique(pred["membership"])}
    ceiling=max((sum(int(counters[int(i)][l]) for i,l in c["completed"].items()) for c in inventory),default=0)
    fragment=Counter()
    centroids=[]
    for r in ref["references"]:
        ids,n=np.unique(pred["membership"][r["vertices"]],return_counts=True)
        supported=n[(ids>=0)&(n>=3)]
        fragment["fragmented"]+=int(len(supported)>1)
        if len(supported):
            major=int(ids[np.argmax(np.where(ids>=0,n,-1))])
            centroids.append(float(np.linalg.norm(np.median(pred["xyz_mm"][r["vertices"]],axis=0)-
                                                  np.median(pred["xyz_mm"][pred["membership"]==major],axis=0))))
    groups={i:set() for i in np.unique(pred["membership"]) if i>=0}
    for r in ref["references"]:
        ids,n=np.unique(pred["membership"][r["vertices"]],return_counts=True)
        for i,q in zip(ids,n,strict=True):
            if q>=3 and i>=0:
                groups[i].add(r["identity"])
    return {"numbering":values["domains"]["target_semantic"],"structures":values["domains"]["structures"],
            "anchor":values["anchor"],"sequence":values["sequence"],"perfect":int(mask.mask.sum()),"candidate":ceiling,
            "part_level_side":int(joint.sum()),"joint_qualified":int(qualified.sum()),"by_part":by_part,
            "stable_l5":values["L5_first_correct"],"shift":values["target_shift"]["shift"],
            "fragmented":fragment["fragmented"],"merged":sum(len(x)>1 for x in groups.values()),
            "cluster_center_error_mm":float(np.median(centroids)) if centroids else None}


def evaluate_case(root,out,cfg,row,sid,*,detectors=("MA0",*ARMS,"MA4"),pipelines=("E0","E1","E2"),
                  lumbar_geometry=False):
    target=out/"evaluation"/f"{sid}.json"
    if target.with_suffix(".sha256").exists():
        return
    rays=npz(out/"supervision"/sid/"rays.npz")
    geom=Geometry(root,sid,row,rays)
    d=Path(row["cloud_archive"])
    base_raw=read_cloud(d/"A_raw.npz")
    base_cloud=read_cloud(d/"A_fused.npz")
    base_xyz=base_cloud["xyz_mm"]
    baseline=cKDTree(base_xyz)
    result={"cohort":row["cohort"],"reconstruction":{},"e2e":{}}
    for arm in detectors:
        path=d if arm=="MA0" else out/"reconstruction"/arm/sid
        pred=npz(path/"columns.npz")
        receipt_=sealed(path/"actor.json")
        for name in ("A_raw.npz","A_fused.npz","columns.npz"):
            check(path/name,receipt_["files"][name])
        raw=base_raw if arm=="MA0" else read_cloud(path/"A_raw.npz")
        fused=base_cloud if arm=="MA0" else read_cloud(path/"A_fused.npz")
        physical=geom.geometry(fused["xyz_mm"],baseline)
        if lumbar_geometry:
            lumbar=geom.fixed["xyz"][geom.fixed["part"]<3]
            distances=cKDTree(fused["xyz_mm"]).query(lumbar)[0]
            previous=baseline.query(lumbar)[0]<=2
            present=distances<=2
            physical["lumbar_echo"]={"count":len(lumbar),"within_2":int(present.sum()),
                                     "previously":int(previous.sum()),"lost":int((previous&~present).sum()),
                                     "recovered":int((present&~previous).sum())}
        result["reconstruction"][arm]={"2d":columns(rays,pred,cfg,raw,receipt_["threshold"]),
            "3d":physical,"raw":len(raw["xyz_mm"]),"fused":len(fused["xyz_mm"])}
    if row["cohort"]=="D28":
        stage=next(p.name for p in (root/BASE/"actor").glob("fold-*") if (p/f"{sid}.json").exists())
    else:
        stage=row["cohort"]
    archived=sealed(root/BASE/"evaluation"/f"{stage}.json")[sid]["arms"]["V164-P2"]["A1"]
    result["archived_E0"]={k:archived[k] for k in ("correct","assigned")}
    original=None
    layers={}
    for arm in pipelines:
        card=sealed(out/"pipeline"/arm/sid/"actor.json")
        p=out/"pipeline"/arm/sid/"prediction.npz"
        check(p,card["sha256"])
        pred=npz(p)
        path=Path(card["reconstruction_dir"])
        raw,fused=(read_cloud(path/f"A_{k}.npz") for k in ("raw","fused"))
        np.testing.assert_array_equal(fused["xyz_mm"],pred["xyz_mm"])
        ref,receipt_=geom.native(raw,fused,pred)
        native=native_score(pred,card["numbering"],ref,card["inventory"])
        matched,part_level,correct,index=geom.fixed_result(pred)
        if original is None:
            original=(matched,correct)
        shared=matched&original[0]
        common_correct=original[1]&shared
        stats={"support":len(matched),"reconstructed":int(matched.sum()),"part_level":int(part_level.sum()),
               "full_identity":int(correct.sum()),"shared":int(shared.sum()),
               "shared_preserved":int((common_correct&correct).sum()),"shared_damaged":int((common_correct&~correct).sum()),
               "shared_gained":int((shared&correct&~original[1]).sum()),
               "all_baseline_correct_lost":int((original[1]&~correct).sum()),
               "all_baseline_correct":int(original[1].sum()),"all_gained":int((correct&~original[1]).sum())}
        owners=qualified_owners(pred,card["nodes"],ref)
        relations=[]
        for (i,j),probs in zip(card["edges"],card["probabilities"]["learned"],strict=True):
            if i in owners and j in owners:
                relations.append(int(np.argmax(probs)-4==owners[j]-owners[i]))
        outrow={"native":native,"transfer":receipt_,"fixed":stats,"relations":{"qualified":len(relations),"correct":sum(relations)},
                "reconstruction":card["reconstruction"],"selected_candidate":card["selected_id"]}
        official=card["official_numbering"]
        if official is not None:
            compared={**pred,**{k.removeprefix("R2_"):v for k,v in pred.items() if k.startswith("R2_")}}
            outrow["official_native"]=native_score(compared,official,ref,[])["numbering"]
            _,_,ok,_=geom.fixed_result(compared)
            outrow["official_fixed_correct"]=int(ok.sum())
        if lumbar_geometry:
            lumbar=geom.fixed["part"]<3
            stats.update(lumbar_support=int(lumbar.sum()),lumbar_correct=int((lumbar&correct).sum()),
                         lumbar_shared_preserved=int((lumbar&common_correct&correct).sum()),
                         lumbar_shared_damaged=int((lumbar&common_correct&~correct).sum()),
                         lumbar_shared_gained=int((lumbar&shared&correct&~original[1]).sum()))
        result["e2e"][arm]=outrow
        layers.update({f"{arm}_reference_part":ref["part"],f"{arm}_reference_level":ref["owner"],
                       f"{arm}_reference_side":ref["side"],f"{arm}_fixed_index":index,
                       f"{arm}_fixed_correct":correct,f"{arm}_vertex_index":pred["vertex_index"]})
    result["reference_sha256"]=emit(out/"evaluation"/f"{sid}.npz",**geom.fixed,**layers)
    receipt(target,result)
    print("Evaluated",sid,[(k,v["fixed"]["full_identity"]) for k,v in result["e2e"].items()],flush=True)


def run(root,out,shard,workers):
    dataset=sealed(out/"dataset.json")
    cfg=read_json(SPEC)
    check(SPEC,dataset["protocol_sha256"])
    for part in range(workers):
        sealed(out/"pipeline"/f"shard-{part}.json")
    for sid in sorted(dataset["cases"])[shard::workers]:
        evaluate_case(root,out,cfg,dataset["cases"][sid],sid)
