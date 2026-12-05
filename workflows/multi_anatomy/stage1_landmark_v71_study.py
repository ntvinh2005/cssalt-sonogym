"""Freeze V7.1 on fitting and calibration data before evaluating the retrospective sessions."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_evaluate import TARGETS
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v5_model import locations_for_robustness
from .stage1_landmark_v7 import CLASSES, count, extract, identity, region, sacrum
from .stage1_landmark_v7_study import (
    PROTOCOL as V7, checkpoints, dominant, evaluate, hit, json_value, measured_frame, outputs,
    predict, reference, reference_anchor, restore,
)
from .stage1_landmark_v71 import (
    consensus_anchor, estimate_sides, numberings, relative_decode, relative_fit, robust_anchor,
    sequences, split_regions,
)

PROTOCOL=Path("experiments/multi_anatomy/stage1_model_b_v7_1/protocol.json")
METHOD=Path(__file__).with_name("stage1_landmark_v71.py")
ACTOR_FILES=(PROTOCOL,METHOD,Path(__file__).with_name("stage1_landmark_v7.py"),Path(__file__))


def inputs(old,seal,sid,r):
    folder=old/"actor"
    probability={}
    for key in ("R2-61","E1-61"):
        p=folder/f"{sid}_{key}.npz"
        receipt=seal["sessions"][sid][key]
        check(p,receipt["npz_sha256"])
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(r["xyz"],z["xyz_mm"])
            probability[key]=z["semantic_probability"]
    return probability


def observed(x,p,cfg,v7):
    r,e=p["R2-61"],p["E1-61"]
    a,b=robust_anchor(x,r,cfg,v7),robust_anchor(x,e,cfg,v7)
    original=sacrum(x,r,v7)
    return extract(x,r,v7),{"historic":original,"R2":a,"E1":b,"consensus":consensus_anchor(a,b,cfg)}


def reference_centers(x,r):
    l,_,_,lum,_,_=reference(r)
    return np.asarray([np.median(x[lum&(l==k),0]) for k in range(5,0,-1)])


def fit(observations,old,cfg,v7):
    shifts=[]; spacings=[]
    for r,x,rg,a in observations:
        med=reference_centers(x,r)
        spacings.append(float(np.median(np.diff(med))))
        shifts.append({k:(med-a[k]["s"]).tolist() for k in a if a[k]["valid"]})
    stats={}
    template={}
    for name in ("historic","R2","E1","consensus","reference"):
        values=[v[name] for v in shifts if name in v]
        if len(values)<v7["minimum_anchor_fit_anatomies"]:
            stats[name]={}
            template[name]=[]
            continue
        q=np.asarray(values)
        template[name]=np.median(q,axis=0).tolist()
        u=float(np.median(q[:,0])); mad=float(np.median(abs(q[:,0]-u)))
        stats[name]={"mean":u,"scale":max(7.,1.4826*mad),"fitting_distances_mm":q[:,0].tolist()}
    historical=old["priors"]["R2-61"]
    return {"spacing":float(np.median(spacings)),"start":stats,"template":template,
            "offsets":historical["offsets"],"spread":historical["spread"],
            "historical":historical,"training_spacing_mm":spacings}


def anchors_for_arms(arm):
    return ("E1" if arm.endswith("-E1") else "consensus" if arm.endswith("-consensus") else
            "R2" if arm.startswith(("B2","B4")) else "historic")


def legacy_decode(x,rr,a,fit,cfg,v7,arm,anchor_name):
    comparator={**fit["historical"]}
    if arm.startswith("B2"):
        comparator["step_mm"]=fit["template"][anchor_name]
    width="historical" if arm.startswith(("B0","B2")) else "soft" if arm=="B1-soft" else "whole"
    out=count(x,[q.copy() for q in rr],a,comparator,v7,"C3",width_mode=width)
    for i,q in enumerate(out["regions"]):
        q.setdefault("source_region",i)
    legacy_slots=[k for k in out["supported_levels"] if k>0]
    for q in out["regions"]:
        q["relative"]=1+legacy_slots.index(q["level"]) if q["level"] in legacy_slots else 0
        q.setdefault("relative_confidence",float(q["level_confidence"]))
    s=a.get("s",0.)
    out["relative_positions_mm"]=[out["prior_positions_mm"][5-k]+s for k in legacy_slots]
    if arm.startswith("B2"):
        # The old decoder's candidate levels and associations stay fixed.
        _,sd=estimate_sides(rr,a,v7)
        seq=sequences(x,rr,sd,fit,cfg,v7,"hard")
        nums,trans,why=numberings(np.array(out["relative_positions_mm"]),seq,a,fit["start"][anchor_name],fit["spacing"],cfg)
        out.update(transition_supported=bool(trans and out["transition_supported"] and 5 in legacy_slots),
                   transition_reason=why,numbering_hypotheses=nums)
        if not out["transition_supported"]:
            for q in out["regions"]:
                if q["level"]:
                    q.update(level=0,level_confidence=0.,identity=identity(q["part"],0,q["side"]),status=why)
            out["supported_levels"]=[]
            for seq_info in out["sequences"].values():
                for row in seq_info["observations"]:
                    row["accepted_level"]=0
                seq_info["missing_at_supported_levels"]=[]
    out.setdefault("transition_reason","historical V7 transition rule")
    out.setdefault("numbering_hypotheses",[])
    out.setdefault("alignment_alternatives",[])
    return out


def decode(x,p,rr,anchors,fit,cfg,v7,arm):
    name=anchors_for_arms(arm)
    a=anchors[name]
    if arm in ("B0","B1-soft","B1-whole") or arm.startswith("B2"):
        return legacy_decode(x,rr,a,fit,cfg,v7,arm,name)
    width="hard" if arm=="B3" else "soft"
    d,seq=relative_decode(x,rr,a,fit,fit["start"][name],cfg,v7,width=width)
    if arm=="B1" or arm.startswith("B4"):
        proposed=split_regions(x,p,rr,np.array(d["relative_positions_mm"]),seq,fit,cfg)
        if arm=="B1":
            d=legacy_decode(x,proposed,a,fit,cfg,v7,arm,name)
        elif any(q.get("subdivided") for q in proposed):
            d,_=relative_decode(x,proposed,a,fit,fit["start"][name],cfg,v7)
        if arm=="B4-fixed-TP":
            side_rows=sequences(x,proposed,estimate_sides(proposed,a,v7)[1],fit,cfg,v7,"soft")
            chosen=max(("TP_R","TP_L"),key=lambda k:sum(o["weight"] for o in side_rows[k]))
            if side_rows[chosen]:
                d,_=relative_decode(x,proposed,a,fit,fit["start"][name],cfg,v7,force_primary=chosen)
        for i,q in enumerate(d["regions"]):
            q.setdefault("source_region",i)
    else:
        for i,q in enumerate(d["regions"]):
            q["source_region"]=i
    return d


def relative_arrays(arr,d):
    a=np.zeros(len(arr["part"]),np.int16)
    for q in d["regions"]:
        a[q["vertices"]]=q.get("relative",0)
    return a


def quality(r,d,arr,v7,full=True):
    m=evaluate(r,arr,d,v7,full)
    l,p,s,lum,sac,joint=reference(r)
    q,lv,sd=(arr[k] for k in ("part","level","side"))
    exact=(l==lv)&(p==q)&(s==sd)
    named=(lv>0)&np.isin(q,[0,1,2])&(sd>=0)
    m["lumbar_joint"]=hit(lum&joint,exact,named)
    m["part_joint"]={CLASSES[k]:hit(lum&joint&(p==k),exact,named) for k in (0,1,2)}
    m["target_decomposition"]={}
    for key,n,k in TARGETS:
        mask=(r["owner_level"]==n)&(p==k)&(s==1)&lum
        m["target_decomposition"][key]={"reference":int(mask.sum()),"part":int((mask&(p==q)).sum()),
          "side":int((mask&(s==sd)).sum()),"level":int((mask&(l==lv)).sum()),
          "correct":int((mask&exact).sum()),"wrong":int((mask&named&~exact).sum()),"unassigned":int((mask&~named).sum())}
    m["right_sap_all_lumbar_joint_unassigned"]=int((lum&joint&(p==1)&(s==1)&(q==1)&(sd==1)&(lv==0)).sum())
    counts=Counter(l[lum&(lv==5)].tolist())
    m["l5_level_histogram"]=dict(counts)
    m["starting_validated"]=bool(d["transition_supported"] and counts[5]>=6 and counts[5]>=.80*sum(counts.values()))
    m["transition_reason"]=d.get("transition_reason")
    m["wrong_level_fraction"]=m["wrong_level_points"]/max(1,int((lum&(lv>0)).sum()))
    # Use an unambiguous measured region majority only for the offline relative audit.
    ordered=[]
    for a in d["regions"]:
        ids=a["vertices"]; k=dominant(np.where(lum[ids],l[ids],-1))
        if a.get("relative",0)>0 and k>0:
            ordered.append((a["relative"],k,a.get("sequence")))
    n=good=cross=cross_good=non_independent=0
    for (u,k,src),(v,j,dst) in combinations(ordered,2):
        if k!=j:
            n+=1
            good+=(u-v)*(k-j)<0
        elif src and dst and src!=dst:
            cross+=1
            cross_good+=u==v
        else:
            non_independent+=1
    m["relative"]={"positions":len(d["relative_positions_mm"]),"evaluable_observations":len(ordered),
                   "ordering_correct":good,"ordering_pairs":n,"cross_same":cross_good,"cross_pairs":cross,
                   "excluded_same_sequence_pairs":non_independent}
    m["subdivision"]={key:list(val) for key,val in subdivision(r,d).items()} if full else {}
    return m


def subdivision(r,d):
    l,p,s,lum,sa,j=reference(r)
    result=defaultdict(list)
    for i,q in enumerate(d["regions"]):
        if q.get("subdivided"):
            a=q["vertices"]
            h=Counter(l[a][lum[a]].tolist())
            result[str(q["source_region"])].append({"child":i,"n":len(a),"known":sum(h.values()),
              "owners":dict(h),"majority":(h.most_common()[0][0] if h else None)})
    return result


def diagnostics_anchor(x,r,anchors,p,v7):
    ref=reference_anchor(x,r,v7)
    _,_,_,lum,sac,_=reference(r)
    result={}
    for name,a in anchors.items():
        idx=np.asarray(a["vertices"],dtype=int)
        edge=a.get("s"); target=ref.get("s")
        e=None if edge is None or target is None else float(edge-target)
        excluded=np.asarray(a.get("excluded",[]),dtype=int)
        tail=idx[x[idx,0]>target] if target is not None else idx[:0]
        result[name]={"edge":edge,"reference_edge":target,"error_mm":e,"valid":a["valid"],
            "count":len(idx),"known_lumbar":int(lum[idx].sum()),"known_sacrum":int(sac[idx].sum()),
            "excluded_known_lumbar":int(lum[excluded].sum()),"excluded_known_sacrum":int(sac[excluded].sum()),
            "tail_counts":{str(k):int((r["instance"][tail]==k).sum()) for k in (-3,-2,-1)},
            "tail_known_lumbar":int(lum[tail].sum()),
            "profile":a.get("profiles",[]),"footprint_min_max_mm":[float(x[:,0].min()),float(x[:,0].max())]}
    return result


def reference_numbering(x,r,d,cfg,fit):
    centers=np.asarray(d["relative_positions_mm"])
    true=reference_centers(x,r)
    closest=int(np.argmin(abs(centers-true[0]))) if len(centers) else -1
    if closest<0 or abs(centers[closest]-true[0])>cfg["sequence_tolerance_mm"]:
        return d
    levels={closest:5}
    for k in range(closest+1,len(centers)):
        jumps=max(1,int(np.rint((centers[k]-centers[k-1])/fit["spacing"])))
        levels[k]=max(0,levels[k-1]-jumps)
    for q in d["regions"]:
        k=q.get("relative",0)-1
        n=levels.get(k,0)
        if q["part"]!=3:
            q.update(level=n,identity=identity(q["part"],n,q["side"]))
    d["transition_supported"]=True
    return d


def oracles(x,p,r,rr,anchors,prior,cfg,v7):
    edge=reference_anchor(x,r,v7)
    orig,_=relative_decode(x,rr,anchors["R2"],prior,prior["start"]["R2"],cfg,v7)
    yield "reference_edge_fixed_first_distance",relative_decode(x,rr,edge,prior,prior["start"]["R2"],cfg,v7)[0]
    yield "reference_edge_refitted_first_distance",relative_decode(x,rr,edge,prior,prior["start"]["reference"],cfg,v7)[0]
    yield "verified_L5_start",reference_numbering(x,r,{**orig,"regions":[q.copy() for q in orig["regions"]]},cfg,prior)
    l,p0,s,lum,_,joint=reference(r)
    sd=[]
    for q in orig["regions"]:
        idx=q["vertices"]
        side=dominant(s[idx[p0[idx]==q["part"]]])
        sd.append((side,1.,None) if side>=0 else (q["side"],q["side_confidence"],q["signed_mm"]))
    yield "reference_laterality",relative_decode(x,rr,anchors["R2"],prior,prior["start"]["R2"],cfg,v7,sides_override=sd)[0]
    split=[]
    for q in rr:
        idx=q["vertices"]; owners=np.unique(l[idx][lum[idx]],return_counts=True)
        take=owners[0][owners[1]>=6]
        if q["part"]==1 and len(take)>1:
            means=[np.median(x[idx[l[idx]==k],0]) for k in take]
            group=np.abs(x[idx,0,None]-means).argmin(1)
            for i in range(len(take)):
                ids=idx[group==i]
                if len(ids):
                    split.append(region(x,p,q["part"],ids,q["parent"]))
        else:
            split.append(q)
    yield "reference_SAP_decomposition",relative_decode(x,split,anchors["R2"],prior,prior["start"]["R2"],cfg,v7)[0]
    # Match regions directly to verified relative positions while keeping actor numbering hypotheses.
    trans={**orig,"regions":[q.copy() for q in orig["regions"]]}
    if orig["transition_supported"] and orig["numbering_hypotheses"]:
        med=reference_centers(x,r)
        centers=np.asarray(orig["relative_positions_mm"])
        mapping={j:int(np.argmin(abs(centers-u))) for j,u in enumerate(med) if np.min(abs(centers-u))<=cfg["sequence_tolerance_mm"]}
        levels=orig["numbering_hypotheses"][0]["levels"]
        for q in trans["regions"]:
            ids=q["vertices"]
            k=dominant(np.where(lum[ids],l[ids],-1))
            if q["part"]!=3 and 5-k in mapping and k>0:
                i=mapping[5-k]; v=levels[i]
                q.update(relative=i+1,level=v,identity=identity(q["part"],v,q["side"]))
    yield "reference_relative_association_fixed_numbering",trans


def verify(old,out):
    c=sealed(out/"calibration.json")
    for f in ACTOR_FILES:
        check(f,c["code_sha256"][str(f.name)])
    for k in ("predictions","calibration","evaluation"):
        check(old/f"{k}.json",c["parent_sha256"][k])
    return c


def calibrate(source,v51,v6,v62,old,out,cfg,v7):
    manifest,orient,_,audit,_=checkpoints(source,v51,v6,v62,v7)
    hist=sealed(old/"calibration.json")
    seal=sealed(old/"predictions.json")
    reproduction=sealed(out/"v7_reproduction.json")
    assert len(reproduction["sessions"])==10 and all(q["identical"] for q in reproduction["sessions"].values())
    _,samples=read_samples(source,v6,{"training","calibration"},True)
    rows={}
    for sid,r in samples.items():
        p=inputs(old,seal,sid,r)
        x,_=measured_frame(r,v7)
        rr,a=observed(x,p,cfg,v7)
        rows[sid]=(r,x,rr,a,p)
    f=fit([(r,x,rr,{**a,"reference":reference_anchor(x,r,v7)}) for sid,(r,x,rr,a,p) in rows.items()
           if r["row"]["role"]=="training"],hist,cfg,v7)
    scores={}
    for sid,(r,x,rr,a,p) in rows.items():
        result={}
        for arm in cfg["arms"]:
            d=decode(x,p["R2-61"],rr,a,f,cfg,v7,arm)
            q=outputs(len(x),d)
            result[arm]=quality(r,d,q,v7)
        refs={}
        for k,d in oracles(x,p["R2-61"],r,rr,a,f,cfg,v7):
            refs[k]=quality(r,d,outputs(len(x),d),v7,False)
        result["oracles"]=refs
        result["edges"]=diagnostics_anchor(x,r,a,p,v7)
        result["source_regions"]=len(rr)
        scores[sid]=result
        print(sid,[(k,m["lumbar_joint"]["correct"],m["starting_validated"]) for k,m in result.items()
                   if k in cfg["arms"]],flush=True)
    c=scores["s1365"]
    g=cfg["gate"]
    def gate(q):
        j=q["lumbar_joint"]
        return bool((j["all_accuracy"] or 0)>=g["lumbar_joint_all"] and
                    (j["assigned_accuracy"] or 0)>=g["lumbar_joint_assigned"] and
                    q["correct_joint_levels"]>=g["numbered_levels"] and q["starting_validated"])
    def ranking(k):
        q=c[k]
        return (gate(q),q["lumbar_joint"]["correct"],q["lumbar_joint"]["assigned_accuracy"] or 0.,
                q["level"]["correct"],q["relative"]["ordering_correct"])
    b2=max((k for k in cfg["arms"] if k.startswith("B2")),key=ranking)
    b4=max((k for k in cfg["arms"] if k in ("B4","B4-E1","B4-consensus")),key=ranking)
    pool=["B1",b2,"B3",b4]
    pool.sort(key=ranking,reverse=True)
    chosen=pool[0]
    item={"selected":chosen,"b2":b2,"b4":b4,"ranking":pool,
          "calibration_gate_passed":gate(c[chosen]),"fit":f,"results":scores,
          "code_sha256":{x.name:file_sha256(x) for x in ACTOR_FILES},
          "protocol_sha256":file_sha256(PROTOCOL),"algorithm_sha256":file_sha256(METHOD),
          "model_a_sha256":manifest["model_a_dependencies_sha256"],
          "semantic_sha256":hist["semantic_sha256"],"orientation":orient,
          "parent_sha256":{k:file_sha256(old/f"{k}.json") for k in ("calibration","predictions","evaluation")}}
    freeze(out/"calibration.json",json_value(item))
    print("Selected",chosen,"B2",b2,"B4",b4,"gate",item["calibration_gate_passed"],flush=True)


def reproduce(source,v51,v6,v62,old,out,cfg,v7):
    hist=sealed(old/"calibration.json"); seal=sealed(old/"predictions.json")
    e=sealed(old/"evaluation.json")
    check(old/"calibration.json",seal["calibration_sha256"])
    check(old/"predictions.json",e["prediction_sha256"])
    _,samples=read_samples(source,v6,{"training","calibration","evaluation"},True)
    rows={}; targeted={}; totals=Counter()
    prior=hist["priors"]["R2-61"]
    for sid,r in samples.items():
        p=inputs(old,seal,sid,r)["R2-61"]
        x,_=measured_frame(r,v7)
        a=sacrum(x,p,v7)
        rr=extract(x,p,v7)
        d=count(x,rr,a,prior,v7,"C3")
        q=outputs(len(x),d)
        with np.load(old/"actor"/f"{sid}_R2-61.npz",allow_pickle=False) as original:
            for name,v in q.items():
                np.testing.assert_array_equal(v,original["C3__"+name])
        l,part,side,lum,sac,joint=reference(r)
        m=lum&joint
        ref=reference_anchor(x,r,v7)
        tail=a["vertices"][x[a["vertices"],0]>ref["s"]]
        rows[sid]={"points":len(x),"sacral_points":len(a["vertices"]),"edge":a["s"],"reference":ref["s"],
                   "full_span":a["span_mm"],"cranial_tail":len(tail),"tail_verified_lumbar":int(lum[tail].sum()),
                   "tail_verified_sacrum":int(sac[tail].sum()),"tail_s1":int((r["instance"][tail]==-3).sum()),
                   "tail_unknown":int((r["instance"][tail]==-1).sum()),"primary":d["primary"],
                   "transition":d["transition_supported"],"identical":True}
        if r["row"]["role"]=="evaluation":
            same=m&(q["part"]==part)
            numbered=same&(q["level"]==l)
            excluded=np.zeros(len(x),bool)
            for v in d["regions"]:
                excluded[v["vertices"]]=v["upper"][0]-v["lower"][0]>26
            sap=m&(part==1)&(side==1)&np.isin(l,[4,5])
            totals.update({"total":int(m.sum()),"part_correct":int(same.sum()),
                           "part_and_level_correct":int(numbered.sum()),
                           "joint_correct":int((numbered&(q["side"]==side)).sum()),
                           "part_correct_without_level":int((same&(q["level"]==0)).sum()),
                           "right_sap_excluded_unnumbered":int((sap&same&excluded&(q["side"]==1)&(q["level"]==0)).sum())})
        if sid in ("s1336","s1082_recovery"):
            i=29 if sid=="s1336" else 32
            v=d["regions"][i]; ix=v["vertices"]; ids=ix[m[ix]]
            targeted[sid]={"index":i,"raw":len(ix),"confidence":v["confidence"],
                           "span":v["upper"][0]-v["lower"][0],"counts":dict(Counter(l[ids].tolist())),"level":v["level"]}
    freeze(out/"v7_reproduction.json",json_value({"sessions":rows,"examples":targeted,"retrospective":dict(totals)}))


def perturb(r,x,p,rr,a,f,cfg,v7,arms,source_semantics):
    variants={}
    full=decode(x,p["R2-61"],rr,a,f,cfg,v7,arms[-1])
    for part in (0,1):
        ids=[q["source_region"] for q in full["regions"] if q["part"]==part and q.get("relative",0)>0 and
             any(s["part"]!=part and s["part"]<3 and s.get("relative")==q["relative"] for s in full["regions"])]
        if ids:
            j=max(ids,key=lambda j:len(rr[j]["vertices"]))
            regs=[q for i,q in enumerate(rr) if i!=j]
            variants["remove_"+CLASSES[part]]=(x,p,regs,a,np.arange(len(x)))
    supported=[q for q in full["regions"] if q.get("relative",0)>0 and q["part"]<3 and len(q["vertices"])>=24]
    if supported:
        k=max(supported,key=lambda q:len(q["vertices"]))["source_region"]
        q=rr[k]; ids=q["vertices"]
        sorted_ids=ids[np.argsort(x[ids,1])]
        part=q["part"]
        rest=[v for i,v in enumerate(rr) if i!=k]
        variants["fragment"]=(x,p,rest+[region(x,p["R2-61"],part,g,q["parent"]) for g in np.array_split(sorted_ids,2)],a,np.arange(len(x)))
        other=[j for j,v in enumerate(rr) if j!=k and v["part"]==part and abs(q["position"][0]-v["position"][0])>10]
        if other:
            j=min(other,key=lambda i:np.linalg.norm(q["position"]-rr[i]["position"]))
            v=rr[j]; u=v["vertices"]
            n=min(len(u)//3,len(ids)//10)
            spread=np.argsort(np.abs(x[u,0]-q["position"][0]))
            if n:
                take,leave=u[spread[:n]],u[spread[n:]]
                contaminated=[g for i,g in enumerate(rr) if i not in (k,j)]
                contaminated.extend((region(x,p["R2-61"],part,np.r_[ids,take],q["parent"]),
                                     region(x,p["R2-61"],part,leave,v["parent"])))
                variants["minor_contamination"]=(x,p,contaminated,a,np.arange(len(x)))
    band=locations_for_robustness(r["xyz"],r["lane"],v7["robustness_seed"])["missing_band"]
    cloud={"missing_band":band}
    edge=a["historic"]
    if edge["valid"]:
        take=np.ones(len(x),bool)
        idx=edge["vertices"]
        take[idx[x[idx,0]>=edge["s"]-10]]=False
        cloud["incomplete_cranial_sacrum"]=(r["xyz"][take],np.flatnonzero(take))
    for key,(xyz,idx) in cloud.items():
        q={n:source_semantics(n,xyz) for n in p}
        xx,_=measured_frame({"xyz":xyz},v7)
        regs,aa=observed(xx,q,cfg,v7)
        variants[key]=(xx,q,regs,aa,idx)
    result={}
    for key,(xx,q,rs,aa,idx) in variants.items():
        result[key]={}
        for arm in arms:
            d=decode(xx,q["R2-61"],rs,aa,f,cfg,v7,arm)
            result[key][arm]=(d,idx)
    return result


def infer(source,v51,v6,v62,old,out,cfg,v7):
    cal=verify(old,out)
    parent=sealed(old/"predictions.json")
    _,samples=read_samples(source,v6,{"training","calibration","evaluation"},False)
    models={}
    notes={}
    dst=out/"actor"; dst.mkdir(exist_ok=True)
    for sid,r in samples.items():
        p=inputs(old,parent,sid,r)
        x,o=measured_frame(r,v7)
        rr,aa=observed(x,p,cfg,v7)
        results={}
        arrays={}
        for arm in cfg["arms"]:
            d=decode(x,p["R2-61"],rr,aa,cal["fit"],cfg,v7,arm)
            arr=outputs(len(x),d)
            if arm=="B0":
                with np.load(old/"actor"/f"{sid}_R2-61.npz",allow_pickle=False) as z:
                    for k,q in arr.items():
                        np.testing.assert_array_equal(q,z["C3__"+k])
            arrays.update({arm+"__"+k:q for k,q in arr.items()})
            arrays[arm+"__relative"]=relative_arrays(arr,d)
            results[arm]=d
        j=dst/f"{sid}.json"; f=j.with_suffix(".npz")
        freeze(j,json_value({"arms":results,"anchor_comparisons":aa,"origin_mm":o,
                             "cloud_sha256":r["row"]["cloud_sha256"]}))
        np.savez_compressed(f,xyz_mm=r["xyz"],vertex_index=np.arange(len(x)),**arrays)
        notes[sid]={"json":file_sha256(j),"npz":file_sha256(f)}
        if r["row"]["role"]=="evaluation":
            arms=list(dict.fromkeys((cal["selected"],cal["b4"])))
            pp=perturb(r,x,p,rr,aa,cal["fit"],cfg,v7,arms,
                       lambda n,z:predict(v51,n,z,models))
            nf=dst/f"{sid}_robustness.json"
            freeze(nf,json_value({k:{a:{"decision":d,"indices":i} for a,(d,i) in b.items()} for k,b in pp.items()}))
            notes[sid]["robustness"]=file_sha256(nf)
        print("sealed",sid,r["row"]["role"],flush=True)
    freeze(out/"predictions.json",{"sessions":notes,"calibration_sha256":file_sha256(out/"calibration.json")})


def relative_stability(before,after):
    from scipy.optimize import linear_sum_assignment
    a=np.unique(before[before>0]); b=np.unique(after[after>0])
    table=np.array([[(int(((before==i)&(after==j)).sum())) for j in b] for i in a]).reshape(len(a),len(b))
    i,j=linear_sum_assignment(-table)
    positive=table[i,j]>0
    mapping={b[k]:a[l] for l,k in zip(i[positive],j[positive])}
    labelled=(before>0)&(after>0)
    q=np.array([mapping.get(k,0) for k in after])
    ordered=sum(int(table[u,p]*table[v,t]) for (u,p),(v,t) in combinations(zip(i[positive],j[positive]),2) if (u-v)*(p-t)>0)
    denom=sum(int(table[u,p]*table[v,t]) for (u,p),(v,t) in combinations(zip(i[positive],j[positive]),2))
    return {"retained_original_relative":int((before>0).sum()),"both_relative":int(labelled.sum()),
            "aligned_same_relative":int((labelled&(q==before)).sum()),"order_correct":ordered,"order_pairs":denom}


def score(source,v51,v6,v62,old,out,cfg,v7):
    cal=verify(old,out); seal=sealed(out/"predictions.json")
    check(out/"calibration.json",seal["calibration_sha256"])
    previous=sealed(old/"evaluation.json")
    _,samples=read_samples(source,v6,{"training","calibration","evaluation"},True)
    result={}
    for sid,r in samples.items():
        note=seal["sessions"][sid]
        f=out/"actor"/f"{sid}.npz"; j=f.with_suffix(".json")
        check(f,note["npz"]); check(j,note["json"])
        d=sealed(j)
        assert d["cloud_sha256"]==r["row"]["cloud_sha256"]
        results={}
        with np.load(f,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["xyz_mm"],r["xyz"])
            for arm,dec in d["arms"].items():
                arrays={k.split("__")[1]:z[k] for k in z.files if k.startswith(arm+"__")}
                results[arm]=quality(r,restore(dec),arrays,v7)
                if sid=="s1365":
                    assert results[arm]["lumbar_joint"]==cal["results"][sid][arm]["lumbar_joint"]
            if r["row"]["role"]=="evaluation":
                nf=out/"actor"/f"{sid}_robustness.json";check(nf,note["robustness"])
                pp=sealed(nf); results["robustness"]={}
                for key,rs in pp.items():
                    results["robustness"][key]={}
                    for arm,variant in rs.items():
                        idx=np.asarray(variant["indices"],dtype=int)
                        dec=restore(variant["decision"]); q=outputs(len(idx),dec)
                        rr={k:(v if k=="row" else v[idx]) for k,v in r.items()}
                        m=quality(rr,dec,q,v7,False)
                        before=z[arm+"__level"][idx]; after=q["level"]
                        m.update(retained_numbered=int((before>0).sum()),
                                 changed=int(((before>0)&(after>0)&(before!=after)).sum()),
                                 lost=int(((before>0)&(after==0)).sum()),
                                 relative_stability=relative_stability(z[arm+"__relative"][idx],relative_arrays(q,dec)))
                        results["robustness"][key][arm]=m
                results["B0_robustness_archived"]=previous["sessions"][sid]["robustness"]
        x,_=measured_frame(r,v7)
        for a in d["anchor_comparisons"].values():
            a["vertices"]=np.asarray(a["vertices"],dtype=int)
        results["edges"]=diagnostics_anchor(x,r,d["anchor_comparisons"],None,v7)
        results["role"]=r["row"]["role"];results["anatomy"]=r["row"]["anatomy"]
        print(sid,[(k,v["lumbar_joint"]["correct"]) for k,v in results.items() if k in cfg["arms"]],flush=True)
        result[sid]=results
    freeze(out/"evaluation.json",json_value({"selected":cal["selected"],"b4":cal["b4"],"sessions":result,
                  "calibration_sha256":file_sha256(out/"calibration.json"),"predictions_sha256":file_sha256(out/"predictions.json")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v51","v6","v62","old","out"):
        parser.add_argument(k,type=Path)
    parser.add_argument("stage",choices=("reproduce","calibrate","infer","score","study"))
    a=parser.parse_args()
    inputs_list=(a.source,a.v51,a.v6,a.v62,a.old,a.out,read_json(PROTOCOL),read_json(V7))
    if a.stage=="study":
        for method in (calibrate,infer,score):
            method(*inputs_list)
    else:
        globals()[a.stage](*inputs_list)
