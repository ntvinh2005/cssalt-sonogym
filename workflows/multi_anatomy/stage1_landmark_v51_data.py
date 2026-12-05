"""Version semantic supervision and review the observed anatomical complement."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json, validate_seal, write_json, write_seal
from .stage1_landmark_v5_data import BONE_CODES, sample_semantic
from .stage1_landmark_v5_evaluate import clusters
from .stage1_multilane_actor import public_frames
from .stage1_multilane_clouds import read_cloud, voxel_indices
from .stage1_multilane_evaluate import SPACING

CONFIG=Path("experiments/multi_anatomy/stage1_model_b_v5_1/supervision.json")
NAMES=("TP","SAP","SP","Sacrum","Other")


def native_inputs(v1,a,metrics):
    by_name={Path(path).name:Path(path) for path in a["assets"]}
    ct,sim=map(nib.load,(by_name["ct.nii.gz"],by_name["combined_label_map.nii.gz"]))
    sem=nib.load(v1/"ct_semantic"/f"{a['case']}.nii.gz")
    volume=np.asarray(sim.dataobj,dtype=np.uint8)
    labels=np.asarray(sem.dataobj,dtype=np.uint8)
    exterior=np.isin(volume,BONE_CODES)
    exterior &= ~binary_erosion(exterior)
    rotation=np.asarray(metrics["native_to_base_rotation"])
    offset=np.asarray(metrics["native_to_base_translation_mm"])
    return ct,sim,sem,volume,labels,exterior,rotation,offset


def projected_owner(points,rotation,offset,sim,volume,sem,labels,exterior):
    owner=np.floor((points-offset)@rotation/SPACING).astype(int)
    valid=((owner>=0)&(owner<volume.shape)).all(1)
    safe=np.clip(owner,0,np.array(volume.shape)-1)
    level=np.where(valid,volume[tuple(safe.T)],0)
    subregion=sample_semantic(safe,sim.affine,labels,np.linalg.inv(sem.affine))
    return owner,level,subregion,valid & exterior[tuple(safe.T)]


def native_by_part(native_subregion,level):
    out=np.full(len(level),-1,np.int8)
    lumbar=np.isin(level,range(27,32))
    for code,part in ((5,0),(6,1),(4,2),(1,4),(2,4),(3,4),(7,4)):
        out[lumbar&(native_subregion==code)]=part
    out[level==25]=3
    return out


def side_code(ijk,level,affine,a):
    p=nib.affines.apply_affine(affine,ijk)
    side=np.full(len(level),-1,np.int8)
    for i in range(27,32):
        x=a["observed_mask_geometry"][f"L{32-i}"]["ras_center_mm"][0]
        keep=level==i
        side[keep]=np.where(p[keep,0]>x+2,1,np.where(p[keep,0]<x-2,0,-1))
    return side


def label_variant(path,owner_native,owner_level,owner_exterior,cfg,kind):
    ix=path[f"{kind}_r2_index"]
    coarse=np.full(len(ix),-1,np.int8)
    native=np.full(len(ix),0,np.uint8)
    known=ix>=0
    rows=ix[known]
    native[known]=owner_native[rows]
    level=path[f"{kind}_level"]
    quality=path[f"{kind}_quality"]
    eligible=known & owner_exterior[ix.clip(0)] & (level==owner_level[ix.clip(0)])
    eligible &= (path[f"{kind}_surface_distance_mm"]<=2.5) & (quality!=4)
    coarse[eligible&np.isin(level,cfg["lumbar_processed_codes"])]=1
    coarse[eligible&(level==cfg["sacrum_processed_code"])]=0
    labels=path[f"{kind}_label"].copy()
    return {"original":np.where(labels==4,-1,labels),"proposal":labels,"native":native,"coarse":coarse,
            "level":level,"quality":quality,"r2_index":ix,"owner_ijk":path[f"{kind}_owner_ijk"],"side":path[f"{kind}_side"]}


def assign_regions(xyz,labels,level,side):
    regions=np.full(len(xyz),-1,np.int32)
    n=0
    for identity in np.unique(np.column_stack((labels,level,side))[labels>=0],axis=0):
        i=np.flatnonzero((labels==identity[0])&(level==identity[1])&(side==identity[2]))
        for group in clusters(xyz,i,4,1):
            regions[group]=n
            n+=1
    return regions


def posterior_footprint(case,raster,sim,sem,volume,labels,rotation,offset):
    counts=np.zeros((2,2),np.int64)
    frames=np.zeros((2,2),np.int64)
    with np.load(raster/"privileged/raw_labels.npz",allow_pickle=False) as data:
        planes=data["raw_labels"]
    for meta,image,observation in public_frames(raster/"public"):
        if "lane_id" not in meta:
            continue
        native=planes[meta["frame_sequence"]]
        row,col=np.where(np.isin(native,[27,28]))
        if not len(row):
            continue
        xyz=observation.interface_points_mm(col,row)
        owner=np.floor((xyz-offset)@rotation/SPACING).astype(int)
        inside=((owner>=0)&(owner<volume.shape)).all(1)
        mask=np.clip(owner,0,np.array(volume.shape)-1)
        part=sample_semantic(mask,sim.affine,labels,np.linalg.inv(sem.affine))
        level=native[row,col]
        side=side_code(mask,level,sim.affine,case)
        for l in range(2):
            for c in range(2):
                take=inside&(volume[tuple(mask.T)]==level)&(level==28-l)&(side==1)&(part==5+c)
                counts[l,c]+=take.sum()
                frames[l,c]+=take.any()
    return counts,frames


def audit_plane_footprint(source,v5,prior,out):
    inventory=read_json(v5/"inventory.json")
    deps=read_json(source/"model_a_dependencies.json")
    result={}
    for sid,entry in inventory["sessions"].items():
        case=entry["anatomy"]
        anatomy={**inventory["anatomies"][case],"case":case}
        metrics=read_json(prior/"matched/clouds"/sid/"evaluator/metrics.json")
        _,sim,sem,volume,labels,exterior,rotation,offset=native_inputs(source,anatomy,metrics)
        raster=Path(deps["sessions"][sid]["inference_public"]).parent
        with np.load(raster/"privileged/raw_labels.npz",allow_pickle=False) as data:
            planes=data["raw_labels"]
        pixels=np.zeros(5,int)
        frames=np.zeros(5,int)
        unique=np.zeros(volume.shape,bool)
        for meta,_,obs in public_frames(raster/"public"):
            if "lane_id" not in meta:continue
            raw=planes[meta["frame_sequence"]]
            r,c=np.where(np.isin(raw,[25,*range(27,32)]))
            xyz=obs.interface_points_mm(c,r)
            owner,level,sub,ok=projected_owner(xyz,rotation,offset,sim,volume,sem,labels,exterior)
            part=native_by_part(sub,level)
            take=ok&(level==raw[r,c])&(part>=0)
            counted=np.bincount(part[take],minlength=5)
            pixels+=counted
            frames+=counted>0
            unique[tuple(owner[take].T)]=True
        indices=np.argwhere(unique)
        identity=native_by_part(sample_semantic(indices,sim.affine,labels,np.linalg.inv(sem.affine)),volume[tuple(indices.T)])
        result[sid]={"plane_exterior_pixels":pixels.tolist(),"frames":frames.tolist(),
                     "unique_sampled_exterior_owners":np.bincount(identity[identity>=0],minlength=5).tolist()}
    path=out/"plane_footprint.json"
    write_json(path,{"classes":list(NAMES),"sessions":result})
    write_seal(path)


def sample_panel(ct,seg,sim,ctdata,semdata,cloud,ultrasound,candidate,axes):
    i=candidate["index"]
    ras=nib.affines.apply_affine(sim.affine,candidate["ijk"])
    center=np.rint(nib.affines.apply_affine(np.linalg.inv(ct.affine),ras)).astype(int)
    for axis in range(3):
        axes[axis].set_axis_off()
        if np.any(center<0) or np.any(center>=ct.shape):
            continue
        other=[k for k in range(3) if k!=axis]
        ranges=[np.arange(max(0,center[k]-25),min(ct.shape[k],center[k]+26)) for k in other]
        grid=np.meshgrid(*ranges,indexing="ij")
        inds=np.empty((grid[0].size,3),int)
        inds[:,axis]=center[axis]
        for k,v in zip(other,grid): inds[:,k]=v.ravel()
        native=ctdata[tuple(inds.T)].reshape(grid[0].shape)
        label=sample_semantic(inds,ct.affine,semdata,np.linalg.inv(seg.affine)).reshape(native.shape)
        at=[center[k]-g[0] for k,g in zip(other,ranges)]
        axes[axis].imshow(native.T,cmap="gray",origin="lower",vmin=-120,vmax=950)
        palette=ListedColormap(["#000000","#b5bfcd","#cfa570","#83dbeb","#57b64d","#2a76cb","#f98f2c","#d178c5"])
        axes[axis].imshow(np.ma.masked_equal(label.T,0),cmap=palette,vmin=0,vmax=7,origin="lower",alpha=.26)
        axes[axis].scatter(*at,c="white",marker="+",s=62)
    axes[0].set_title(f"{candidate['id']} · native {candidate['native']} · level {candidate['level']}",fontsize=8)
    f=int(cloud["frame"][i])
    axes[3].imshow(ultrasound[f].squeeze(),cmap="gray",origin="upper")
    axes[3].scatter(cloud["pixel_col"][i],cloud["pixel_row"][i],c="#f4d95d",marker="+",s=70)
    axes[3].set_title(f"Echo frame {f} · measured vertex {i}",fontsize=8)
    axes[3].set_axis_off()
    d=cloud["xyz_mm"]-cloud["xyz_mm"][i]
    near=np.linalg.norm(d,axis=1)<18
    patch=np.isin(np.flatnonzero(near),candidate["patch_indices"])
    axes[4].scatter(d[near,1],-d[near,0],c=np.where(patch,"#b477ea","#8895a0"),s=4)
    axes[4].scatter(0,0,c="black",marker="+")
    axes[4].set_title("Measured patch",fontsize=8)
    axes[4].set_aspect("equal")
    axes[4].set_axis_off()


def candidates_for_review(y,cloud,session,cfg,rng):
    xyz=cloud["xyz_mm"]
    tree=cKDTree(xyz)
    proposals=[]
    # Broad sparse subregions each receive a random spot. Lamina receives three spatially separate spots.
    for native in cfg["other_native_codes"]:
        for i in range(3 if native==3 else 1):
            pool=np.flatnonzero((y["native"]==native)&(y["proposal"]==4)&(y["coarse"]==1))
            if i:
                previous=np.array([x["index"] for x in proposals if x["native"]==native])
                pool=pool[np.min(np.linalg.norm(xyz[pool,None]-xyz[previous],axis=2),axis=1)>=cfg["review_spacing_mm"]]
                if len(pool)==0:break
            if len(pool)==0:break
            # Seeded sampling favors usable review patches while preserving more than one option.
            sample=rng.choice(pool,size=min(len(pool),32),replace=False)
            patches=[]
            for point in sample:
                near=np.array(tree.query_ball_point(xyz[point],cfg["reviewed_patch_radius_mm"]),int)
                match=(y["native"][near]==native)&(y["level"][near]==y["level"][point])&(
                       y["side"][near]==y["side"][point])&(y["proposal"][near]==4)&(y["coarse"][near]==1)
                patches.append(near[match])
            choice=0 if i==0 else max(range(len(sample)),key=lambda q:len(patches[q]))
            point=int(sample[choice])
            proposals.append({"id":f"{session}-{native}-{i}","index":point,"ijk":y["owner_ijk"][point].tolist(),
                              "native":native,"level":int(y["level"][point]),"side":int(y["side"][point]),
                              "patch_indices":patches[choice].tolist(),"sample":"random" if i==0 else "larger distinct patch"})
    boundary=np.flatnonzero(np.isin(y["native"],cfg["other_native_codes"])&(y["quality"]==3)&(y["coarse"]==1))
    if len(boundary):
        point=int(rng.choice(boundary))
        proposals.append({"id":f"{session}-boundary","index":point,"ijk":y["owner_ijk"][point].tolist(),
                          "native":int(y["native"][point]),"level":int(y["level"][point]),"side":int(y["side"][point]),
                          "patch_indices":[],"sample":"random boundary, exclude"})
    return proposals


def prepare(source,v5,prior,out):
    cfg=read_json(CONFIG)
    validate_seal(v5/"inventory.json")
    validate_seal(source/"model_a_dependencies.json")
    inv=read_json(v5/"inventory.json")
    deps=read_json(source/"model_a_dependencies.json")
    if inv["model_a_dependencies_sha256"]!=file_sha256(source/"model_a_dependencies.json") or deps["model_b_partition"]!=inv["partition"]:
        raise ValueError("Nested Model A partition changed")
    (out/"labels_pending").mkdir(parents=True,exist_ok=True)
    quals={}
    stage={}
    rng=np.random.default_rng(cfg["review_seed"])
    for sid,e in inv["sessions"].items():
        entry=deps["sessions"][sid]
        case=e["anatomy"]
        expected=set(inv["partition"]["training"])-{case}
        if any(set(x)!=expected for x in entry["fitting_selection_and_calibration"].values()):
            raise ValueError("Nested Model A ancestry changed")
        anatomy={**inv["anatomies"][case],"case":case}
        v5file=v5/"labels"/f"{sid}.npz"
        actor=source/"actor"/sid
        if file_sha256(v5file)!=e["labels_sha256"] or file_sha256(actor/"A_fused.npz")!=e["cloud_sha256"]:
            raise ValueError(f"{sid}: historical asset changed")
        base=prior/"matched/clouds"/sid/"evaluator"
        raster=Path(entry["inference_public"]).parent
        c,sim,seg,vol,sub,ext,rot,offset=native_inputs(source,anatomy,read_json(base/"metrics.json"))
        r2,r1=map(read_cloud,(base/"R2_raw.npz",base/"R1_raw.npz"))
        coords,level,part,exterior=projected_owner(r2["xyz_mm"],rot,offset,sim,vol,seg,sub,ext)
        valid=exterior & (level==r2["level"])
        raw,fused=map(read_cloud,(actor/"A_raw.npz",actor/"A_fused.npz"))
        with np.load(v5file,allow_pickle=False) as z:
            arrays={k:label_variant(z,part,level,valid,cfg,k) for k,cloud in (("raw",raw),("fused",fused))}
            arrays["fused"]["reviewed_part"]=z["fused_reviewed_part"]
            arrays["fused"]["reviewed_side"]=z["fused_reviewed_side"]
        pending=out/"labels_pending"/f"{sid}.npz"
        np.savez_compressed(pending,**{f"{k}_{key}":value for k,m in arrays.items() for key,value in m.items()})
        y=arrays["fused"]
        prov=candidates_for_review(y,fused,sid,cfg,rng)
        quals[sid]=prov
        pub=raster/"public/ultrasound.npz"
        if file_sha256(pub)!=read_json(actor/"actor.json")["public_ultrasound_sha256"]:
            raise ValueError("Warning: archive image hash differs")
        with np.load(pub,allow_pickle=False) as z:
            image=z["ultrasound"]
        fig,axes=plt.subplots(len(prov),5,figsize=(11.5,1.8*len(prov)),squeeze=False,layout="constrained")
        ct_data=np.asarray(c.dataobj)
        for row,sample in zip(axes,prov):
            sample_panel(c,seg,sim,ct_data,sub,fused,image,sample,row)
        fig.suptitle(f"{sid} · sagittal / coronal / axial · archive B-mode · measured neighborhood")
        fig.savefig(out/f"{sid}_Other_review.png",dpi=105)
        plt.close(fig)

        geometry={}
        owners=np.argwhere(ext&np.isin(vol,[25,*range(27,32)]))
        all_part=native_by_part(sample_semantic(owners,sim.affine,sub,np.linalg.inv(seg.affine)),vol[tuple(owners.T)])
        geometry["full_CT_exterior_voxel_owners"]=np.bincount(all_part+1,minlength=6).tolist()
        for name,points in (("R1",r1),("R2",r2)):
            k,j,l,valid=projected_owner(points["xyz_mm"],rot,offset,sim,vol,seg,sub,ext)
            ipl=native_by_part(l,j)
            ipl[~(valid&(j==points["level"]))]=-1
            geometry[name]={"rays":np.bincount(ipl+1,minlength=6).tolist(),
                            "S1_rays":int(np.sum(points["level"]==26))}
        if sid=="s1365":
            counts,frames=posterior_footprint(anatomy,raster,sim,seg,vol,sub,rot,offset)
            right={}
            for l in range(2):
                for t in range(2):
                    level_id=28-l
                    subcode=5+t
                    label=f"L{4+l}_{('TP','SAP')[t]}_R"
                    stages={}
                    for k,cloud in (("R1",r1),("R2",r2)):
                        i,lv,pr,ok=projected_owner(cloud["xyz_mm"],rot,offset,sim,vol,seg,sub,ext)
                        m=ok&(lv==level_id)&(pr==subcode)&(side_code(i,lv,sim.affine,anatomy)==1)
                        stages[k]=int(m.sum())
                        if k=="R2":
                            rows=np.flatnonzero(m)
                            for name,v in arrays.items():
                                raw_matches=np.isin(v["r2_index"],rows)
                                stages[name]=int(raw_matches.sum())
                                stages[name+"_admitted"]=int((raw_matches&(v["original"]==t)).sum())
                    right[label]={"plane_pixels":int(counts[l,t]),"plane_frames":int(frames[l,t]),**stages}
            geometry["right_Calibration_L4_L5"]=right
        stage[sid]={"geometry":geometry,"role":e["role"],"anatomy":case,"cloud_sha":e["cloud_sha256"],
                    "original_labels_sha256":e["labels_sha256"],"pending_sha256":file_sha256(pending)}
        print(sid,"review",[(q["id"],len(q["patch_indices"])) for q in prov],"coarse",np.bincount(y["coarse"]+1).tolist(),flush=True)
    write_json(out/"pending.json",{"v5_inventory_sha256":file_sha256(v5/"inventory.json"),"sessions":stage,
                                   "candidates":quals,"config_sha256":file_sha256(CONFIG)})
    write_seal(out/"pending.json")


def finalize(source,v5,out,review_path):
    validate_seal(out/"pending.json")
    pending=read_json(out/"pending.json")
    review=read_json(review_path)
    cfg=read_json(CONFIG)
    if review["pending_sha256"]!=file_sha256(out/"pending.json"):
        raise ValueError("Review does not match pending dataset")
    if pending["config_sha256"]!=file_sha256(CONFIG) or pending["v5_inventory_sha256"]!=file_sha256(v5/"inventory.json"):
        raise ValueError("Frozen input changed")
    inventory=read_json(v5/"inventory.json")
    rows=[]
    ledger=[]
    vertex_changes=[]
    statuses={}
    outlabels=out/"labels"
    outlabels.mkdir(exist_ok=True)
    for sid,info in pending["sessions"].items():
        s=out/"labels_pending"/f"{sid}.npz"
        if file_sha256(s)!=info["pending_sha256"]:
            raise ValueError("Changed pending label array")
        with np.load(s,allow_pickle=False) as z:
            values={k:z[k] for k in z.files}
        actor=source/"actor"/sid
        cloud={k:read_cloud(actor/f"A_{k}.npz") for k in ("raw","fused")}
        original=values["fused_original"]
        revised=original.copy()
        other_source=np.full(len(revised),-1,np.int32)
        for r,p in enumerate(pending["candidates"][sid]):
            state,reason=review["decisions"].get(p["id"],["unresolved","No accepted point-level review"])
            accepted=state=="accepted" and bool(p["patch_indices"])
            if state=="accepted" and not len(p["patch_indices"]):raise ValueError("Cannot accept ambiguous boundary")
            ix=np.asarray(p["patch_indices"],int) if accepted else np.empty(0,int)
            if accepted and np.any((original[ix]>=0)|(values["fused_proposal"][ix]!=4)):
                raise ValueError("Reviewed Other patch violates the masked vocabulary")
            revised[ix]=4
            other_source[ix]=r
            ledger.append({"session":sid,"candidate":p["id"],"source_native":p["native"],"decision":state,
                           "reason":reason,"vertices":ix.tolist(),"candidate_count":len(p["patch_indices"])})
        # Raw labels remain separate and require their own qualified observations in the accepted fused voxel.
        fuse_cloud=cloud["fused"]
        reviewed=voxel_indices(fuse_cloud["xyz_mm"][revised==4],1.5)
        lookup={tuple(k):int(c) for k,c in zip(reviewed,values["fused_native"][revised==4])}
        raw_revised=values["raw_original"].copy()
        valid=(values["raw_proposal"]==4)&(values["raw_coarse"]==1)
        for j,k in zip(np.flatnonzero(valid),voxel_indices(cloud["raw"]["xyz_mm"][valid],1.5)):
            if lookup.get(tuple(k))==values["raw_native"][j]:
                raw_revised[j]=4
        values.update(fused_revised=revised,raw_revised=raw_revised,fused_review_source=other_source)
        for kind in ("raw","fused"):
            old=values[kind+"_original"]
            new=values[kind+"_revised"]
            reason="reviewed lamina patch" if kind=="fused" else "qualified same native subtype in reviewed fused voxel"
            for i in np.flatnonzero(old!=new):
                vertex_changes.append((sid,kind,int(i),int(old[i]),int(new[i]),int(values[kind+"_native"][i]),
                                       int(values[kind+"_level"][i]),int(values[kind+"_r2_index"][i]),reason))
        for kind in ("raw","fused"):
            y=values[kind+"_revised"]
            values[kind+"_fine"]=np.where(y==3,-1,np.where(y==4,3,y)).astype(np.int8)
        regions=assign_regions(fuse_cloud["xyz_mm"],revised,values["fused_level"],values["fused_side"])
        values["fused_region"]=regions
        path=outlabels/f"{sid}.npz"
        np.savez_compressed(path,**values)
        status={"anatomy":info["anatomy"],"role":info["role"],"labels_sha256":file_sha256(path),
                "cloud_sha256":info["cloud_sha"],"observability":info["geometry"],"counts":{}}
        for kind in ("raw","fused"):
            y=values[kind+"_revised"]
            for i,n in enumerate(NAMES):
                take=y==i
                record={"points":int(take.sum()),"raw_total":len(y),
                        "frames":len(np.unique(cloud[kind]["frame"][take])),
                        "lanes":len(np.unique(cloud[kind]["lane"][take])),
                        "verified_instances":len(np.unique(values[kind+"_level"][take])),
                        "anatomy":info["anatomy"],"session":sid,"role":info["role"],"class":n,"representation":kind}
                if kind=="fused":
                    sizes=np.unique(regions[take],return_counts=True)[1]
                    record.update(region_count=len(sizes),region_sizes=sizes.tolist())
                    status["counts"][n]={k:record[k] for k in ("points","frames","lanes","verified_instances","region_count","region_sizes")}
                rows.append({k:v for k,v in record.items() if k!="region_sizes"})
        status["coarse_counts"]={str(k):int(np.sum(values["fused_coarse"]==k)) for k in (-1,0,1)}
        status["unknown_fused"]=int((revised<0).sum())
        status["fused_points"]=len(revised)
        statuses[sid]=status
    ready={}
    region_ratio={}
    for name in NAMES:
        by_role={}
        sizes=[]
        for role in inventory["partition"]:
            subset=[s for s in statuses.values() if s["role"]==role]
            support=sorted({s["anatomy"] for s in subset if s["counts"][name]["points"]>=cfg["minimum_points_per_anatomy"] and
                            s["counts"][name]["frames"]>=cfg["minimum_frames_per_anatomy"]})
            by_role[role]={"points":sum(s["counts"][name]["points"] for s in subset),"qualified_anatomies":support,
                           "regions":sum(s["counts"][name]["region_count"] for s in subset)}
            if role=="training":sizes.extend(v for s in subset for v in s["counts"][name]["region_sizes"])
        f=len(by_role["training"]["qualified_anatomies"])
        c=len(by_role["calibration"]["qualified_anatomies"])
        status="READY FOR PILOT" if f>=cfg["minimum_fitting_anatomies"] and c>=cfg["minimum_calibration_anatomies"] else (
            "LABEL QUALITY BLOCKED" if name=="Other" else "UNDERREPRESENTED" if f<4 else "CALIBRATION BLOCKED")
        ready[name]={"status":status,"roles":by_role}
        if sizes:
            q=np.quantile(sizes,[.1,.5,.9]).tolist()
            region_ratio[name]={"sizes_p10_p50_p90":q,"ratio_p90_p10":q[-1]/q[0]}
    path=out/"dataset.json"
    write_json(path,{"partition":inventory["partition"],"sessions":statuses,"readiness":ready,
                     "region_imbalance":region_ratio,"review_sha256":file_sha256(review_path)})
    write_seal(path)
    write_json(out/"label_change_ledger.json",ledger)
    with (out/"label_change_by_vertex.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("session","representation","original_index","original_class","revised_class","native_subregion",
                         "processed_level","r2_index","change_reason"))
        writer.writerows(vertex_changes)
    col=sorted(set().union(*(r.keys() for r in rows)))
    with (out/"distribution.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=col);writer.writeheader();writer.writerows(rows)
    print(ready,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v5","prior","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--review",type=Path)
    a=p.parse_args()
    if a.review:
        finalize(a.source,a.v5,a.out,a.review)
    else:
        prepare(a.source,a.v5,a.prior,a.out)
