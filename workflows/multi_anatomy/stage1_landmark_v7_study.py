"""Freeze sacrum-anchored counting on development data and evaluate measured identities."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_evaluate import clusters
from .stage1_landmark_v5_model import CONFIG as V5_CONFIG, locations_for_robustness
from .stage1_landmark_v51_experiment import forward, frozen
from .stage1_landmark_v51_train import CONFIG as V51_CONFIG
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_evaluate import TARGETS
from .stage1_landmark_v6_grouping import match_instances
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v61_audit import axis_receipt, probabilities
from .stage1_landmark_v61_study import raw_sources
from .stage1_landmark_v7 import CLASSES, count, extract, identity, key_for, region, sacrum

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v7/protocol.json")
ALGORITHM = Path(__file__).with_name("stage1_landmark_v7.py")
REFERENCE = Path("docs/research/MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md")
REFERENCE_SHA = "fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71"


def json_value(x):
    if isinstance(x, dict):
        return {str(k):json_value(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [json_value(v) for v in x]
    if isinstance(x,np.generic):
        return x.item()
    return x.tolist() if isinstance(x,np.ndarray) else x


def checkpoints(source, v51, v6, v62, cfg):
    check(REFERENCE, REFERENCE_SHA)
    d = sealed(v6/"dataset.json")
    check(source/"model_a_dependencies.json",d["model_a_dependencies_sha256"])
    assert d["partition"] == cfg["roles"]
    orient = axis_receipt(v6.parent,d["sessions"])
    assert orient["basis"] == cfg["orientation"]
    sem = sealed(v51/"prediction_seal.json")
    prior_audit = sealed(v62/"audit.json")
    prior_cal = sealed(v62/"calibration.json")
    check(v62/"audit.json",prior_cal["audit_sha256"])
    check(v6/"dataset.json",prior_cal["frozen_v6_dataset_sha256"])
    metadata = {}
    for name in (cfg["checkpoint"],cfg["comparison"]):
        folder = v51/"models"/name
        f = sealed(folder/"frozen.json")
        check(folder/"checkpoint.pt",d["semantic_checkpoints"][name])
        assert set(f["roles"]["fitting"])==set(cfg["roles"]["training"])
        assert f["roles"]["calibration"]==cfg["roles"]["calibration"]
        metadata[name]=f
    return d,orient,sem,prior_audit,metadata


def predict(v51, name, xyz, models):
    import torch
    torch.set_num_threads(2)
    if name not in models:
        models[name]=frozen(v51/"models"/name,v51,"cpu")
    model,meta=models[name]
    a,_=forward(model,meta["arm"],xyz,read_json(V51_CONFIG),read_json(V5_CONFIG),"cpu")
    return a["probability"]


def soft(v51, seal, name, sid, record, models):
    if sid in seal["arms"][name]["sessions"]:
        return probabilities(v51,seal,name,sid)
    return predict(v51,name,record["xyz"],models)


def measured_frame(record, cfg):
    origin=record["xyz"].mean(0,dtype=float)
    basis=np.array(cfg["orientation"])
    return (record["xyz"]-origin)@basis.T,origin


def prepare(record, probability, cfg):
    x,origin=measured_frame(record,cfg)
    return x,origin,extract(x,probability,cfg),sacrum(x,probability,cfg)


def reference_anchor(x, record, cfg):
    p=np.zeros((len(x),4))
    p[record["instance"]==-2,3]=1.
    return sacrum(x,p,cfg)


def fit_prior(fitting, name, probs, audit, cfg):
    obs={}
    for sid,r in fitting.items():
        x,_,_,a=prepare(r,probs[name,sid],cfg)
        b=reference_anchor(x,r,cfg)
        yz={str(32-k):float(np.median(x[(r["owner_level"]==k)&(r["instance"]>=0),0]))
            for k in range(27,32) if ((r["owner_level"]==k)&(r["instance"]>=0)).any()}
        obs[sid]={"predicted":a,"reference":b,"medians":yz}
    steps={}
    for anchor in ("predicted","reference"):
        o=[p for p in obs.values() if p[anchor]["valid"] and len(p["medians"])==5]
        step=[[p["medians"][str(k)]-p[anchor]["s"] for k in range(5,0,-1)] for p in o]
        steps[anchor]=np.median(step,axis=0).tolist() if len(o)>=cfg["minimum_anchor_fit_anatomies"] else []
    offsets={k:v["center_mm"] for k,v in audit["offset_distributions"].items()}
    spread={k:v["balanced_region_mad_mm"] for k,v in audit["offset_distributions"].items()}
    return {"step_mm":steps["predicted"],"reference_step_mm":steps["reference"],
            "fitting_anchor_observations":obs,"offsets":offsets,"spread":spread}


def outputs(n, decision):
    out={"region_id":np.full(n,-1,np.int32)}
    for k in ("part","side","level"):
        out[k]=np.full(n,0 if k=="level" else -1,np.int8)
    for k in ("confidence","level_confidence","side_confidence"):
        out[k]=np.zeros(n,np.float32)
    for i,q in enumerate(decision["regions"]):
        at=q["vertices"]
        out["region_id"][at]=i
        for k in out:
            if k!="region_id":
                out[k][at]=q[k]
    return out


def reference(record):
    inst,lev,sem,sd=(record[k] for k in ("instance","owner_level","semantic","side"))
    lumbar=(inst>=0)&np.isin(lev,np.arange(27,32))
    sac=inst==-2
    level=np.where(lumbar,32-lev,0)
    part=np.where(lumbar&np.isin(sem,[0,1,2,4]),sem,np.where(sac,3,-1))
    side=np.where(lumbar&np.isin(part,[0,1])&np.isin(sd,[0,1]),sd,
                  np.where(lumbar&(part==2),2,-1))
    joint=sac|(lumbar&(part>=0)&(side>=0))
    # OTHER has part evidence on reviewed lamina vertices only. Laterality is ungraded there.
    return level,part,side,lumbar,sac,joint


def hit(mask, correct, assigned):
    all_n=int(mask.sum())
    n=int(np.sum(mask&assigned))
    good=int(np.sum(mask&correct))
    return {"reference":all_n,"assigned":n,"correct":good,
            "all_accuracy":good/all_n if all_n else None,"assigned_accuracy":good/n if n else None}


def plurality(record, ids):
    level,part,side,lum,_,joint=reference(record)
    idx=ids[joint[ids]]
    if not len(idx):
        return None,0
    return Counter((int(level[i]),int(part[i]),int(side[i])) for i in idx).most_common(1)[0]


def region_scores(x,record,decision,cfg):
    level,part,side,_,_,joint=reference(record)
    keys=sorted({(int(level[i]),int(part[i]),int(side[i])) for i in np.flatnonzero(joint)})
    truth=[(key,c) for key in keys for c in clusters(x,np.flatnonzero(joint&(level==key[0])&(part==key[1])&(side==key[2])),
                                                     cfg["region_radius_mm"],cfg["minimum_region_identity_reference"])]
    guess=decision["regions"]
    g=[(q["level"],q["part"],q["side"]) for q in guess]
    agree=np.zeros((len(guess),len(truth)))
    even=np.zeros_like(agree)
    for i,q in enumerate(guess):
        for j,(key,ids) in enumerate(truth):
            overlap=len(np.intersect1d(q["vertices"],ids,assume_unique=True))
            even[i,j]=overlap/len(ids)
            if overlap>=cfg["minimum_region_identity_reference"] and g[i]==key and even[i,j]>=.25:
                agree[i,j]=1+even[i,j]/max(len(truth)+1,1)
    a,b=linear_sum_assignment(-agree)
    good=[(int(i),int(j)) for i,j in zip(a,b) if agree[i,j]>0]
    seen=sum(bool(agree[i].any()) for i in range(len(guess)))
    dominating=[]
    for i,q in enumerate(guess):
        label,n=plurality(record,q["vertices"])
        total=int(joint[q["vertices"]].sum())
        if n and total>=cfg["minimum_region_identity_reference"]:
            dominating.append({"region":i,"reference":identity(label[1],label[0],label[2]),
                               "correct":label==g[i],"reference_fraction":n/total,"evaluable":total,
                               "assigned":bool(q["part"]==3 or q["level"]>0 and q["side"]>=0)})
    correct=sum(d["correct"] for d in dominating)
    assigned=sum(d["assigned"] for d in dominating)
    return {"reference_regions":len(truth),"predicted_regions":len(guess),"matches":good,
            "missed_reference_regions":len(truth)-len(good),
            "duplicate_correct_id_candidates":seen-len(good),
            "dominant_region_total":len(dominating),"dominant_region_correct":correct,
            "dominant_region_wrong":assigned-correct,"dominant_region_unresolved":len(dominating)-assigned,
            "by_region":dominating}


def evaluate(record, arrays, decision, cfg, region_metrics=True):
    l,p,s,lum,sac,joint=reference(record)
    q,pl,ps=(arrays[k] for k in ("part","level","side"))
    side_known=lum&(s>=0)
    side_correct=(ps==s)
    matched=np.where(sac,q==3,(pl==l)&(q==p)&side_correct)
    full=(q==3)|((pl>0)&(q>=0)&(q<3)&(ps>=0))
    m={"semantic":hit(p>=0,p==q,q>=0),"level":hit(lum,pl==l,pl>0),
       "laterality":hit(side_known,side_correct,ps>=0),"joint":hit(joint,matched,full),
       "sacrum":hit(sac,q==3,q==3),"known_lumbar_to_sacrum":int(np.sum(lum&(q==3))),
       "total_points":len(q),"unresolved_points":int(np.sum(~full)),
       "numbered_points":int((pl>0).sum()),"s1_numbered":int(np.sum((record["instance"]==-3)&(pl>0))),
       "unlabelled_numbered":int(np.sum((record["instance"]==-1)&(pl>0)))}
    m["by_identity"]={}
    for ll,pp,ss in sorted({(int(l[i]),int(p[i]),int(s[i])) for i in np.flatnonzero(joint)}):
        a=(l==ll)&(p==pp)&(s==ss)&joint
        m["by_identity"][identity(pp,ll,ss)]=hit(a,matched,full)
    m["targets"]={}
    for key,n,c in TARGETS:
        mask=(record["owner_level"]==n)&(record["semantic"]==c)&(record["side"]==1)&(record["instance"]>=0)
        m["targets"][key]=hit(mask,matched,full)
    m["level_error_counts"]={str(d):int(np.sum(lum&(pl>0)&(np.abs(pl-l)==d))) for d in range(5)}
    m["level_counts"]={str(k):{"total":int(np.sum(lum&(l==k))),"assigned":int((pl==k).sum()),
                               "correct":int(np.sum(lum&(l==k)&(pl==k))),
                               "joint_correct":int(np.sum(joint&(l==k)&matched))} for k in range(1,6)}
    m["correct_joint_levels"]=sum(a["joint_correct"]>=cfg["minimum_region_identity_reference"] for a in m["level_counts"].values())
    m["missing_levels"]=sum(a["total"]>0 and a["correct"]==0 for a in m["level_counts"].values())
    m["extra_levels"]=sum(a["total"]==0 and a["assigned"]>0 for a in m["level_counts"].values())
    m["wrong_level_points"]=int(np.sum(lum&(pl>0)&(pl!=l)))
    m["sequence_summary"]={n:{"observations":len(v["observations"]),"accepted_levels":sorted({t["accepted_level"] for t in v["observations"] if t["accepted_level"]}),
                               "fragment_groups":sum(len(t["regions"])>1 for t in v["observations"]),
                               "skipped":v["missing_at_supported_levels"]} for n,v in decision["sequences"].items()}
    for name,info in m["sequence_summary"].items():
        usable=side_known&(p>=0)&(p<3)
        k=np.array([key_for(int(c),int(b))==name for c,b in zip(p,s)])
        ids=usable&k
        info["reference_levels"]=[j for j in range(5,0,-1) if np.sum(ids&(l==j))>=cfg["minimum_region_identity_reference"]]
        info["correct_levels"]=[j for j in info["reference_levels"] if np.sum(ids&(l==j)&matched)>=cfg["minimum_region_identity_reference"]]
    x,_=measured_frame(record,cfg)
    ref=reference_anchor(x,record,cfg)
    pred=decision["anchor"]
    m["anchor"]={"valid":pred["valid"],"reference_valid":ref["valid"],
                 "transition_supported":decision["transition_supported"],"primary":decision["primary"],
                 "predicted_edge_mm":pred.get("s"),"reference_edge_mm":ref.get("s"),
                 "edge_error_mm":abs(pred["s"]-ref["s"]) if "s" in pred and "s" in ref else None,
                 "sacral_component_precision":float(sac[pred["vertices"]].sum()/max(np.sum(record["instance"][pred["vertices"]]!=-1),1)),
                 "l5_support":decision["L5_support"]}
    if region_metrics:
        # Anonymous IoU is retained separately for comparison with the earlier task.
        anonymous=match_instances(record["instance"],np.where(pl>0,pl-1,-1))
        m["secondary_anonymous_instance"]={k:anonymous[k] for k in ("scores","merge_clusters","split_instances","predicted_instances")}
        m["region_identity"]=region_scores(x,record,decision,cfg)
    return m


def purity(record, regions, cfg):
    rows=[]
    edges=[.60,.80,.90,.95]
    for i,q in enumerate(regions):
        idx=q["vertices"]
        owners=record["owner_level"][idx[record["instance"][idx]>=0]]
        if len(owners)<cfg["minimum_region_identity_reference"]:
            continue
        values,counts=np.unique(owners,return_counts=True)
        purity=max(counts)/len(owners)
        rows.append({"id":i,"part":CLASSES[q["part"]],"known":len(owners),
                     "owners":dict(zip(values.astype(str),counts.tolist())),
                     "mixed":len(counts)>1,"dominant_fraction":purity,"bin":int(np.searchsorted(edges,purity,side="right"))})
    return rows


def apply(x, regions, anchor, prior, cfg, arm, **kw):
    decision=count(x,[q.copy() for q in regions],anchor,prior,cfg,arm,**kw)
    return decision,outputs(len(x),decision)


def calibrate(source,v51,v6,v62,out,cfg):
    manifest,orient,seal,audit,meta=checkpoints(source,v51,v6,v62,cfg)
    _,d=read_samples(source,v6,{"training","calibration"},True)
    fit={s:r for s,r in d.items() if r["row"]["role"]=="training"}
    names=(cfg["checkpoint"],cfg["comparison"])
    models={}
    frozen_probability={(n,s):soft(v51,seal,n,s,r,models) for n in names for s,r in d.items()}
    priors={n:fit_prior(fit,n,frozen_probability,audit,cfg) for n in names}
    curves={}; audits={}
    for name in names:
        curves[name]={}
        audits[name]={}
        for sid,r in d.items():
            x,_,regions,anchor=prepare(r,frozen_probability[name,sid],cfg)
            audits[name][sid]=purity(r,regions,cfg)
            curves[name][sid]={}
            for arm in cfg["arms"]:
                dec,arr=apply(x,regions,anchor,priors[name],cfg,arm)
                curves[name][sid][arm]=evaluate(r,arr,dec,cfg)
            print(name,sid,[(k,v["joint"]["correct"],v["joint"]["reference"],v["anchor"]["transition_supported"])
                           for k,v in curves[name][sid].items()],flush=True)
    def rank(arm):
        m=curves[cfg["checkpoint"]]["s1365"][arm]
        return (m["joint"]["all_accuracy"] or 0.,m["joint"]["assigned_accuracy"] or 0.,m["correct_joint_levels"])
    order=sorted(cfg["arms"],key=rank,reverse=True)
    chosen=order[0]
    selected=curves[cfg["checkpoint"]]["s1365"][chosen]
    gate=cfg["gate"]
    passed=((selected["joint"]["all_accuracy"] or 0.)>=gate["joint_all"] and
            (selected["joint"]["assigned_accuracy"] or 0.)>=gate["joint_assigned"] and
            selected["correct_joint_levels"]>=gate["numbered_levels_with_correct_joint_points"])
    cal_purity=audits[cfg["checkpoint"]]["s1365"]
    severe=[q for q in cal_purity if q["part"]=="SAP" and q["bin"]<=1]
    freeze(out/"calibration.json",json_value({"protocol_sha256":file_sha256(PROTOCOL),"algorithm_sha256":file_sha256(ALGORITHM),"dataset_sha256":file_sha256(v6/"dataset.json"),
           "semantic_sha256":file_sha256(v51/"prediction_seal.json"),"v62_audit_sha256":file_sha256(v62/"audit.json"),
           "model_a_sha256":manifest["model_a_dependencies_sha256"],"orientation":orient,"priors":priors,"checkpoint_metadata":meta,
           "fit_and_calibration":curves,"purity_fit_and_calibration":audits,"ranking":order,
           "calibration_gate_passed":passed,"selected":chosen,
           "C4":{"evaluated":False,"severely_mixed_calibration_sap_proposals":len(severe),
                 "reason":"hold proposal extraction fixed; inspect offline fragmentation and alignment separately"}}))
    print("selected",chosen,"gate",passed,"rank",order,"severe calibration SAP",len(severe),flush=True)


def verify(out,source,v51,v6,v62):
    c=sealed(out/"calibration.json")
    for p,k in ((PROTOCOL,"protocol_sha256"),(ALGORITHM,"algorithm_sha256"),(v6/"dataset.json","dataset_sha256"),
                (v51/"prediction_seal.json","semantic_sha256"),(v62/"audit.json","v62_audit_sha256"),
                (source/"model_a_dependencies.json","model_a_sha256")):
        check(p,c[k])
    return c


def choose_region(regions, part):
    choices=[q for q in regions if q["part"]==part]
    return max(choices,key=lambda q:q["confidence"]*np.sqrt(len(q["vertices"])),default=None)


def robustness(record,v51,name,p,prior,cfg,arm,model,dec):
    x,_,regions,a=prepare(record,p,cfg)
    result={}
    for part in range(3):
        missing=choose_region(regions,part)
        if missing is None:
            continue
        s,m=apply(x,[q for q in regions if q is not missing],a,prior,cfg,arm)
        result[f"remove_{CLASSES[part]}_region"]=(s,m,np.arange(len(x)))
    chosen=next((choose_region(regions,k) for k in (1,0) if choose_region(regions,k) is not None),None)
    if chosen and len(chosen["vertices"])>=2*cfg["region_minimum_vertices"]:
        idx=chosen["vertices"]
        mid=len(idx)//2
        idx=idx[np.argsort(x[idx,1])]
        f=[region(x,p,chosen["part"],g,chosen["parent"]) for g in (idx[:mid],idx[mid:])]
        s,m=apply(x,[q for q in regions if q is not chosen]+f,a,prior,cfg,arm)
        result["fragment_one_region"]=(s,m,np.arange(len(x)))
        near=[q for q in regions if q is not chosen and q["part"]==chosen["part"] and
              9<abs(q["position"][0]-chosen["position"][0])<=40]
        if near:
            q=min(near,key=lambda q:np.linalg.norm(q["position"]-chosen["position"]))
            sprinkle=q["vertices"][:min(max(1,len(idx)//10),len(q["vertices"])//2)]
            merged=region(x,p,chosen["part"],np.r_[idx,sprinkle],chosen["parent"])
            rest=region(x,p,q["part"],q["vertices"][len(sprinkle):],q["parent"])
            s,m=apply(x,[b for b in regions if b is not q and b is not chosen]+[merged,rest],a,prior,cfg,arm)
            result["minor_region_contamination"]=(s,m,np.arange(len(x)))
    views=locations_for_robustness(record["xyz"],record["lane"],cfg["robustness_seed"])
    unilateral=np.flatnonzero(x[:,1]>=np.median(x[:,1]))
    views["unilateral"]=(record["xyz"][unilateral],unilateral)
    if a["valid"]:
        keep=np.ones(len(x),bool)
        idx=a["vertices"]
        keep[idx[x[idx,0]>=a["s"]-10]]=False
        views["incomplete_cranial_sacrum"]=record["xyz"][keep],np.flatnonzero(keep)
    for k in ("unilateral","missing_band","reduced_density","lane_dropout","incomplete_cranial_sacrum"):
        if k not in views:
            continue
        xyz,idx=views[k]
        probability=predict(v51,name,xyz,model)
        sr={**record,"xyz":xyz}
        xx,_,rr,aa=prepare(sr,probability,cfg)
        s,m=apply(xx,rr,aa,prior,cfg,arm)
        result[k]=(s,m,idx)
    return result


def add_observation_sources(source,sid,record,decision):
    raw=raw_sources(source,sid,record)
    n=len(record["xyz"])
    ids=outputs(n,decision)["region_id"]
    valid=raw["map"]>=0
    good=np.flatnonzero(valid)
    assignments=ids[raw["map"][valid]]
    frames,lanes=raw["frame"],raw["lane"]
    for i,q in enumerate(decision["regions"]):
        selected=good[assignments==i]
        q["frames"]=np.unique(frames[selected]).tolist()
        q["lanes"]=np.unique(lanes[selected]).tolist()
    return raw


def infer(source,v51,v6,v62,out,cfg):
    cal=verify(out,source,v51,v6,v62)
    _,d=read_samples(source,v6,{"training","calibration","evaluation"},False)
    seal=sealed(v51/"prediction_seal.json")
    models={}
    original=out/"actor"
    original.mkdir(exist_ok=True)
    written={}
    name=cfg["checkpoint"]
    arm=cal["selected"]
    for sid,r in d.items():
        receipt={}
        for model in (name,cfg["comparison"]):
            p=soft(v51,seal,model,sid,r,models)
            prior=cal["priors"][model]
            x,origin,regions,anchor=prepare(r,p,cfg)
            pool={}
            note={}
            for method in cfg["arms"]:
                dec,arr=apply(x,regions,anchor,prior,cfg,method)
                if model==name and method==arm:
                    add_observation_sources(source,sid,r,dec)
                note[method]=dec
                pool.update({f"{method}__{key}":value for key,value in arr.items()})
            pfile=original/f"{sid}_{model}.npz"
            jf=original/f"{sid}_{model}.json"
            np.savez_compressed(pfile,xyz_mm=r["xyz"],semantic_probability=p,lane=r["lane"],
                                vertex_index=np.arange(len(x)),**pool)
            freeze(jf,json_value({"session":sid,"model":model,"cloud_sha256":r["row"]["cloud_sha256"],
                                 "origin_mm":origin,"public_axes":cfg["orientation"],"arms":note}))
            receipt[model]={"npz_sha256":file_sha256(pfile),"json_sha256":file_sha256(jf)}
            if r["row"]["role"]=="evaluation" and model==name:
                perturbed=robustness(r,v51,model,p,prior,cfg,arm,models,note[arm])
                arrays={};notes={}
                for k,(v,values,idx) in perturbed.items():
                    arrays[k+"__index"]=idx
                    arrays.update({k+"__"+field:value for field,value in values.items()})
                    notes[k]=v
                pf=original/f"{sid}_robustness.npz"
                nf=original/f"{sid}_robustness.json"
                np.savez_compressed(pf,**arrays)
                freeze(nf,json_value(notes))
                receipt["robustness"]={"npz_sha256":file_sha256(pf),"json_sha256":file_sha256(nf)}
        written[sid]=receipt
        print("sealed actor maps",sid,flush=True)
    freeze(out/"predictions.json",{"calibration_sha256":file_sha256(out/"calibration.json"),"sessions":written})


def dominant(values,ignore=-1):
    eligible=values[values!=ignore]
    if len(eligible)<6:
        return ignore
    items=Counter(eligible.tolist()).most_common()
    return int(items[0][0]) if items[0][1]>=.80*len(eligible) else ignore


def oracles(record,x,p,regions,a,prior,cfg,arm,baseline):
    ref_l,ref_p,ref_s,_,sac,joint=reference(record)
    oracle_sides=[]
    for q,act in zip(regions,baseline["regions"]):
        idx=q["vertices"]
        k=dominant(ref_s[idx[ref_p[idx]==q["part"]]])
        oracle_sides.append((k,1.,None) if k>=0 else (act["side"],act["side_confidence"],act["signed_mm"]))
    o={}
    ra=reference_anchor(x,record,cfg)
    o["reference_sacral_edge"]=apply(x,regions,ra,{**prior,"step_mm":prior["reference_step_mm"]},cfg,arm)
    o["reference_laterality"]=apply(x,regions,a,prior,cfg,arm,side_override=oracle_sides)
    known_part=(ref_p>=0)&(ref_p<p.shape[1])
    true_soft=np.full_like(p,1/p.shape[1])
    true_soft[known_part]=0.
    true_soft[np.flatnonzero(known_part),ref_p[known_part]]=1.
    ref_regions=[]
    for part in range(p.shape[1]):
        keys={(int(l),int(s)) for l,s in zip(ref_l[ref_p==part],ref_s[ref_p==part])}
        for l,s in sorted(keys):
            subjects=np.flatnonzero((ref_p==part)&(ref_l==l)&(ref_s==s))
            for ids in clusters(x,subjects,cfg["region_radius_mm"],cfg["region_minimum_vertices"]):
                ref_regions.append(region(x,true_soft,part,ids,len(ref_regions)))
    o["reference_semantic_regions"]=apply(x,ref_regions,a,prior,cfg,arm)
    def reference_fragments(groups,ids):
        buckets={}
        for i in ids:
            k=dominant(np.where(record["instance"][regions[i]["vertices"]]>=0,ref_l[regions[i]["vertices"]],-1))
            key=k if k>0 else -(i+1)
            buckets.setdefault(key,[]).append(i)
        return sorted(buckets.values(),key=lambda g:np.median([regions[i]["position"][0] for i in g]))
    o["reference_fragment_consolidation"]=apply(x,regions,a,prior,cfg,arm,fragment_override=reference_fragments)
    trim={**baseline,"regions":[q.copy() for q in baseline["regions"]]}
    for q in trim["regions"]:
        at=q["vertices"]
        ll=dominant(np.where(record["instance"][at]>=0,ref_l[at],-1))
        if q["part"]!=3 and ll>0 and baseline["transition_supported"]:
            q.update(level=ll,level_confidence=1.,identity=identity(q["part"],ll,q["side"]))
    o["reference_sequence_alignment"]=trim,outputs(len(x),trim)
    return {k:evaluate(record,m,d,cfg) for k,(d,m) in o.items()}


def restore(dec):
    dec["anchor"]["vertices"]=np.asarray(dec["anchor"]["vertices"],dtype=int)
    for q in dec["regions"]:
        for field in ("vertices","position","lower","upper"):
            q[field]=np.asarray(q[field])
    return dec


def score(source,v51,v6,v62,out,cfg):
    cal=verify(out,source,v51,v6,v62)
    seal=sealed(out/"predictions.json")
    check(out/"calibration.json",seal["calibration_sha256"])
    _,d=read_samples(source,v6,{"training","calibration","evaluation"},True)
    chosen=cal["selected"]
    all_results={}
    for sid,r in d.items():
        result={}
        for model in (cfg["checkpoint"],cfg["comparison"]):
            mark=seal["sessions"][sid][model]
            pfile=out/"actor"/f"{sid}_{model}.npz"
            jf=pfile.with_suffix(".json")
            check(pfile,mark["npz_sha256"])
            check(jf,mark["json_sha256"])
            note=sealed(jf)
            assert note["cloud_sha256"]==r["row"]["cloud_sha256"]
            result[model]={}
            with np.load(pfile,allow_pickle=False) as a:
                np.testing.assert_array_equal(a["xyz_mm"],r["xyz"])
                p=a["semantic_probability"]
                for arm,dec in note["arms"].items():
                    arr={k.split("__")[1]:a[k] for k in a.files if k.startswith(arm+"__")}
                    result[model][arm]=evaluate(r,arr,restore(dec),cfg)
                    if r["row"]["role"]=="calibration":
                        assert result[model][arm]["joint"]==cal["fit_and_calibration"][model][sid][arm]["joint"]
                if model==cfg["checkpoint"]:
                    x,_,regions,anchor=prepare(r,p,cfg)
                    result["oracles"]=oracles(r,x,p,regions,anchor,cal["priors"][model],cfg,chosen,note["arms"][chosen])
        if "robustness" in seal["sessions"][sid]:
            mark=seal["sessions"][sid]["robustness"]
            pf=out/"actor"/f"{sid}_robustness.npz"
            nf=pf.with_suffix(".json")
            check(pf,mark["npz_sha256"]); check(nf,mark["json_sha256"])
            result["robustness"]={}
            notes=sealed(nf)
            with np.load(pf,allow_pickle=False) as a, np.load(out/"actor"/f"{sid}_{cfg['checkpoint']}.npz",allow_pickle=False) as base:
                for k,dec in notes.items():
                    idx=a[k+"__index"]
                    rr={key:(v[idx] if key!="row" else v) for key,v in r.items()}
                    arr={n.split("__")[1]:a[n] for n in a.files if n.startswith(k+"__") and not n.endswith("__index")}
                    v=evaluate(rr,arr,restore(dec),cfg,False)
                    before=base[chosen+"__level"][idx]
                    after=arr["level"]
                    keep=before>0
                    v["retained_original_numbered"]=int(keep.sum())
                    v["changed_numbers"]=int(np.sum(keep&(after>0)&(after!=before)))
                    v["lost_numbering"]=int(np.sum(keep&(after==0)))
                    result["robustness"][k]=v
        result["role"]=r["row"]["role"]
        result["anatomy"]=r["row"]["anatomy"]
        print(sid,result[cfg["checkpoint"]][chosen]["joint"],flush=True)
        all_results[sid]=result
    freeze(out/"evaluation.json",json_value({"calibration_sha256":file_sha256(out/"calibration.json"),
           "prediction_sha256":file_sha256(out/"predictions.json"),"selected":chosen,"sessions":all_results}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","v51","v6","v62","out"):
        parser.add_argument(name,type=Path)
    parser.add_argument("stage",choices=("calibrate","infer","score"))
    a=parser.parse_args()
    globals()[a.stage](a.source,a.v51,a.v6,a.v62,a.out,read_json(PROTOCOL))
