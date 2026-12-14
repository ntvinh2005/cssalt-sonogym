"""Bounded measured-point grouping and boundary-conditioned level repair."""

from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v17_actor import context,infer
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v24_decoder import spatial_components
from .stage1_landmark_v27 import PROTOCOL as V27
from .stage1_landmark_v27_solver import admissible,precedence
from .stage1_landmark_v31_side import frame_controls
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v32_inventory import anchor_info,candidate_anchor,level_record,repaired_pool_key


def routing(p,side,lanes,cfg,readmit):
    """Resolve only hypotheses witnessed by coherent frozen G0 seeds."""
    xyz=p["xyz_mm"]; semantic=p["semantic"]; member=p["membership"]; e=p["embedding"]
    prob=p["probability"]
    options=np.argsort(-prob,axis=1,kind="stable")[:,:2]
    two=options[:,1]
    margin=prob[np.arange(len(prob)),options[:,0]]-prob[np.arange(len(prob)),two]
    tp_sap=(options<2).all(1)&(margin<=cfg["semantic_top_probability_margin"])&(member>=0)
    omitted=(member<0)&(prob[:,3]<cfg["sacrum_probability_max_for_reassignment"])
    candidate=np.flatnonzero(tp_sap|(omitted&readmit))
    seeds=np.flatnonzero((member>=0)&(prob.max(1)>=.75))
    target={}
    if len(seeds)>=8 and len(candidate):
        ds,nn=cKDTree(xyz[seeds]).query(xyz[candidate],k=8,distance_upper_bound=cfg["support_mm"])
        for i,dist,n in zip(candidate,ds,nn,strict=True):
            idx=seeds[n[np.isfinite(dist)]]
            if not len(idx):
                continue
            route=options[i][options[i]<3]
            if tp_sap[i]:
                route=route[route!=semantic[i]]
            observed=idx[np.isin(semantic[idx],route)&((side[idx]==side[i])|(side[i]<0))]
            if not len(observed):
                continue
            # Embedding is assessed only between frozen vectors on nearby measured geometry.
            norm=np.linalg.norm(e[observed]-e[i],axis=1)
            local=observed[norm<=.35]
            count=Counter(map(int,member[local]))
            if not count:
                continue
            (cid,size),*other=count.most_common()
            if size<4 or size/max(1,len(idx))<cfg["semantic_cluster_consensus"] or (other and other[0][1]>=size-1):
                continue
            witnesses=local[member[local]==cid]
            part=int(semantic[witnesses[0]])
            floor=cfg["readmission_part_floor"]
            if prob[i,part]<floor or (semantic[i]==3 and not (lanes[i]>=2 and size>=6)):
                continue
            target.setdefault(cid,[]).append((int(i),part,float(prob[i,part]),size))
    newpart=semantic.copy(); newmember=member.copy()
    changed=[]
    for cid,entries in sorted(target.items(),key=lambda kv:(-len(kv[1]),kv[0]))[:cfg["repair_regions"]]:
        limit=max(1,min(100,int(.15*np.count_nonzero(member==cid))))
        for i,part,_,_ in sorted(entries,key=lambda item:(-item[3],-item[2],item[0]))[:limit]:
            newpart[i],newmember[i]=part,cid
            changed.append({"vertex":i,"from_part":int(semantic[i]),"to_part":part,"from_cluster":int(member[i]),
                            "to_cluster":cid,"readmitted":bool(member[i]<0)})
    return newpart,newmember,changed


def partition(p, member, side, level, lanes, cfg):
    """Split an embedding-mode mixture even when its physical support is connected."""
    x=p["xyz_mm"]; e=p["embedding"]; after=member.copy()
    size_floor=cfg["repair_minimum_points"]
    groups={int(i):np.flatnonzero(member==i) for i in np.unique(member[member>=0])}
    proposals=[]
    for cid,ix in groups.items():
        if len(ix)<2*size_floor:
            continue
        if np.ptp(np.quantile(x[ix,0],[.1,.9]))<10.:
            continue
        zz=(x[ix,0]-np.median(x[ix,0]))/8.
        ee=(e[ix]-np.median(e[ix],axis=0))/.30
        feat=np.column_stack([zz,ee])
        lo,hi=np.quantile(zz,[.15,.85]);centers=feat[[abs(zz-lo).argmin(),abs(zz-hi).argmin()]]
        for _ in range(6):
            label=np.argmin(np.linalg.norm(feat[:,None]-centers[None],axis=2),axis=1)
            if not np.isin([0,1],label).all():
                break
            centers=np.vstack([np.median(feat[label==k],axis=0) for k in (0,1)])
        a,b=(ix[label==k] for k in (0,1))
        if min(len(a),len(b))<max(size_floor,.25*len(ix)):
            continue
        if any(np.mean(lanes[v]>=2)<.20 for v in (a,b)):
            continue
        shift=abs(np.median(x[a,0])-np.median(x[b,0]))
        ea,eb=(np.median(e[v],axis=0) for v in (a,b))
        mode=float(np.linalg.norm(ea-eb))
        within=max(np.median(np.linalg.norm(e[v]-c,axis=1)) for v,c in ((a,ea),(b,eb)))
        opposite=any(np.mean(side[a]==k)>.8 and np.mean(side[b]==1-k)>.8 for k in (0,1))
        connected=len(np.unique(spatial_components(x[ix],cfg["support_mm"])))==1
        if shift>=9. and ((mode>=.25 and mode>1.5*within) or opposite):
            proposals.append((shift*mode,cid,b,connected,mode,shift))
    events=[]
    reserved=set()
    next_id=max(groups,default=-1)+1
    for _,cid,vertices,connected,mode,shift in sorted(proposals,key=lambda r:(-r[0],r[1]))[:cfg["repair_regions"]]:
        after[vertices]=next_id
        reserved.add(cid)
        events.append({"operation":"split","before":cid,"after":next_id,"count":len(vertices),
                       "was_connected":connected,"mode_distance":mode,"longitudinal_mm":shift})
        next_id+=1
    # A merge additionally requires the existing actor to assign both groups the same level.
    for a,ix in groups.items():
        if len(events)>=cfg["repair_regions"]:
            break
        part=int(p["semantic"][ix[0]])
        s=int(np.median(side[ix]))
        if a in reserved or s<0 or len(ix)<size_floor or level[ix[0]]<=0:
            continue
        e0=np.median(e[ix],axis=0)
        for b,jx in groups.items():
            if b<=a or b in reserved or len(jx)<size_floor or part!=p["semantic"][jx[0]] or level[ix[0]]!=level[jx[0]]:
                continue
            if not np.all(side[np.r_[ix,jx]]==s) or abs(np.median(x[ix,0])-np.median(x[jx,0]))>3.:
                continue
            if np.linalg.norm(e0-np.median(e[jx],axis=0))>.10 or (cKDTree(x[ix]).query(x[jx])[0]<2.5).sum()<8:
                continue
            after[jx]=a
            events.append({"operation":"merge","before":b,"after":a,"count":len(jx)})
            reserved.update((a,b))
            break
    return after,events


def local_levels(card, level, member, cfg):
    """Search a connected neighborhood with its boundary labels held fixed."""
    base={int(i):int(level[np.flatnonzero(member==i)[0]]) for i in np.unique(member[member>=0])}
    nodes={r["id"]:r for r in card["nodes"]}
    fixed={i:v for i,v in base.items() if i not in nodes and v>0}
    base={i:v for i,v in base.items() if i in nodes and v>0}
    if not base:
        return []
    edges={tuple(e):np.maximum(np.asarray(p),.015) for e,p in
           zip(card["edges"],card["probabilities"]["learned"],strict=True) if set(e)<=base.keys()}
    order=precedence(nodes,card.get("spacing",28.),read_json(V27))
    incident={i:{e:p for e,p in edges.items() if i in e} for i in base}
    utility=lambda z,es:sum(float(np.log(p[z[j]-z[i]+4])) for (i,j),p in es.items())
    discord={i:-sum(np.log(p[base[j]-base[k]+4]/p.max()) for (k,j),p in es.items()) for i,es in incident.items()}
    regional=[]; seen=set()
    for i in sorted(discord,key=lambda j:(-discord[j],j)):
        if len(regional)>=cfg["repair_regions"] or discord[i]<=.35 or i in seen:
            continue
        ranked=sorted({j for e in incident[i] for j in e if j!=i},
                      key=lambda j:(-discord[j],abs(nodes[j]["s_common"]-nodes[i]["s_common"]),j))
        region=[i]+[j for j in ranked[:2] if j not in seen]
        seen.update(region)
        local={e:p for e,p in edges.items() if set(region)&set(e)}
        initial=utility(base,local)
        states=[]
        for combination in product(*(range(max(1,base[j]-1),min(5,base[j]+1)+1) for j in region)):
            z={**base,**dict(zip(region,combination,strict=True))}
            affected={j:v for j,v in z.items() if base[j]!=v}
            gain=utility(z,local)-initial
            if affected and admissible(z,order) and gain>.22*len(affected):
                states.append((gain,affected))
        regional.append(sorted(states,key=lambda r:(-r[0],len(r[1]),tuple(r[1].items())))[:cfg["per_region_alternatives"]])
    options=[(score,changes) for region in regional for score,changes in region]
    composed=[]
    for picks in product(*[[(0,{})]+r[:1] for r in regional]):
        z={**base,**{j:v for _,d in picks for j,v in d.items()}}
        changes={j:v for j,v in z.items() if v!=base[j]}
        gain=utility(z,edges)-utility(base,edges)
        if len([d for _,d in picks if d])>=2 and admissible(z,order) and gain>.22*len(changes):
            composed.append((gain,changes))
    options.extend(sorted(composed,key=lambda r:-r[0])[:cfg["composition_cap"]])
    return [({**fixed,**base,**changes},changes,score) for score,changes in options]


def write_repair(out,fold,sid,cohort,mode,p,side,card,ref,events,source):
    levels=[p["level"]]; records=[{"id":"emitted","eligible":False,"rank":None,"anchor":anchor_info(card["numbering"]["anchor"])}]
    from .stage1_landmark_v164_actor import point_signature
    for x in card["inventory"]:
        values,record=level_record(p,x["completed"],
                    {"id":str(x["identity"]),"eligible":False,"rank":x["rank"],"anchor":candidate_anchor(x,card["anchors"]),
                     "evidence":x.get("evidence"),"source":x.get("provenance")})
        if point_signature(p["vertex_index"],values)!=x["point_sha256"]:
            raise ValueError("Repair graph candidate fingerprint mismatch")
        levels.append(values);records.append(record)
    for k,(z,changes,score) in enumerate(local_levels(card,p["level"],p["membership"],source["protocol"])):
        values,record=level_record(p,z,{"id":f"local-{k}","eligible":False,"rank":None,"anchor":None,
                           "changes":changes,"edge_log_gain":score})
        if not np.array_equal(values[~np.isin(p["membership"],list(changes))],
                              p["level"][~np.isin(p["membership"],list(changes))]):
            raise ValueError("Local search modified boundary assignments")
        levels.append(values);records.append(record)
    dest=repaired_pool_key(fold,sid,mode,out)
    sig=emit(dest,xyz_mm=p["xyz_mm"],vertex=p["vertex_index"],part=p["semantic"],
             membership=p["membership"],side=side,levels=np.stack(levels))
    receipt(dest.with_suffix(".json"),{"sha256":sig,"mode":mode,"fold":fold,"cohort":cohort,"ref":ref,
              "records":records,"source":source,"diagnostics":events})


def repair_one(root,out,v17,plan,fold,sid,cfg,phase):
    v31=out.parent/"sonogym-v31"
    stamp_file=v31/"actors"/phase/fold/sid/"B0-12.json"
    stamp=sealed(stamp_file)
    source=Path(stamp["actor_source"])
    check(source/"actor.json",stamp["actor_sha256"])
    original=sealed(source/"actor.json")
    check(source/"prediction.npz",original["sha256"])
    p=npz(source/"prediction.npz")
    check(stamp_file.with_suffix(".npz"),stamp["arrays"])
    side=npz(stamp_file.with_suffix(".npz"))["S1"]
    cloud=Path(original["reconstruction_dir"])
    raw,fused,mapping=measured(cloud)
    np.testing.assert_array_equal(p["xyz_mm"],fused["xyz_mm"])
    from .stage1_landmark_v31_data import load
    obs,_=load(v31,phase,fold,sid)
    np.testing.assert_array_equal(obs["xyz"],p["xyz_mm"])
    lanes=obs["lanes"]
    prior=sealed(out.parent/"sonogym-v29"/"priors"/f"{fold}.json")
    cohort=plan["cases"][sid]["cohort"]
    stage=fold if fold!="final" else cohort
    ref=sealed(v17/"fitting"/f"{fold}.json")["selected"]
    use=out if phase=="held" else out/"inner-repair"
    write_repair(use,fold,sid,cohort,"Local-E3",p,side,{**original,"inventory":[]},ref,[],
                 {"source":str(source),"hash":stamp["actor_sha256"],"protocol":cfg})
    from hashlib import sha256
    reused={}
    for mode in ("B1","B2","B3"):
        semantic,member,events=routing(p,side,lanes,cfg,mode!="B1")
        trial={**p,"semantic":semantic,"membership":member}
        if mode=="B3":
            member,split=partition(trial,member,side,p["level"],lanes,cfg)
            trial["membership"]=member
            events+=split
        changes=not np.array_equal(trial["membership"],p["membership"]) or not np.array_equal(trial["semantic"],p["semantic"])
        fingerprint=sha256(semantic.tobytes()+trial["membership"].tobytes()).hexdigest()
        if fingerprint in reused:
            dest,card,trial,revised,digest=reused[fingerprint]
        elif changes:
            dest=use/"refined-actors"/fold/sid/mode
            infer(dest,sid,cohort,fold,trial,cloud,original["model_b"],context(root,stage),
                  adaptation={"method":mode,"settings":cfg,"source_sha256":stamp["actor_sha256"]})
            card=sealed(dest/"actor.json")
            check(dest/"prediction.npz",card["sha256"])
            trial=npz(dest/"prediction.npz")
            remapped,_,_,_=frame_controls(trial,raw,card["nodes"],card["anchors"],prior)
            revised=np.where((semantic==p["semantic"])&(side>=0),side,remapped["S1"])
            digest=file_sha256(dest/"actor.json")
        else:
            dest,card,revised,digest=source,original,side,stamp["actor_sha256"]
        reused[fingerprint]=(dest,card,trial,revised,digest)
        write_repair(use,fold,sid,cohort,mode,trial,revised,card,ref,events,
                     {"source":str(dest),"hash":digest,"protocol":cfg})
    print("repair",phase,fold,sid,flush=True)


def repair_case(root,out,v17,plan,fold,sid,cfg):
    locked=sealed(out/"round1_lock.json")
    if locked["protocol"]!=file_sha256(Path("experiments/multi_anatomy/stage1_model_b_v32/protocol.json")):
        raise ValueError("Repair executed against a different locked protocol")
    repair_one(root,out,v17,plan,fold,sid,cfg,"held")
