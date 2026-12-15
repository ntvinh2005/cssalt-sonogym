"""Calibrate frozen outputs on validation and score anatomy-level held decisions."""

from collections import Counter
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import pdist

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v34_counting import BONE, GAP, SACRUM, has_coverage
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_c_v35_evaluate import load_benchmark, multiple_surface_owners, paired_surfaces, repair, scored
from .stage1_model_c_v35_score import acoustic_echoes, decode
from .stage1_model_c_v35_tracks import complete_link, count_statistics, structured
from .stage1_model_c_v35_train import ARMS, batches, training_pairs


class Scan:
    def __init__(self, path, row, want, hashes):
        keys = [row[k] for k in ("role", "arm", "case")]
        self.role,self.arm,self.case = keys
        self.path = path/"dataset"/self.case/self.arm
        self.pred = {}
        self.scan = self.truth = None
        if not row.get("valid"):
            return
        p = self.path/"observations.npz"
        card = sealed(p.with_suffix(".json"))
        check(p, card["arrays"])
        self.scan = npz(p)
        hashes.append(dict(case=self.case,domain=self.arm, source="observations", sha256=card["arrays"]))
        for name in want:
            p = path/"models"/name/"predictions"/self.case/self.arm/"native.npz"
            proof = sealed(p.with_suffix(".json"))
            check(p,proof["arrays"])
            if proof["scan"] != card["arrays"]:
                raise ValueError("Predictions do not match measured observations")
            self.pred[name]=npz(p)
            hashes.append(dict(case=self.case,domain=self.arm, source=name, sha256=proof["arrays"]))

    def adjudicate(self, hashes):
        if self.scan is not None and self.truth is None:
            p = self.path/"supervision.npz"
            card = sealed(p.with_suffix(".json"))
            check(p, card["arrays"])
            self.truth = npz(p)
            self.complete = bool(card["summary"]["complete"])
            hashes.append(dict(case=self.case,domain=self.arm,source="evaluator",sha256=card["arrays"]))


def fit_distribution(path, records, c4):
    bank = {}
    actual = np.zeros(3,int)
    for row in records:
        if row["role"] != "fit" or not row.get("qualified"):
            continue
        p = path/"dataset"/row["case"]/row["arm"]
        truth, scan = (npz(p/f"{k}.npz") for k in ("supervision","observations"))
        y, ordinal = truth["event"],truth["ordinal"]
        events = {i:[np.flatnonzero((y==i)&(ordinal==j)) for j in np.unique(ordinal[y==i])]
                  for i in (0,1,2) if np.any(y==i)}
        actual += np.bincount(y[y>=0],minlength=3)
        bank[row["case"]] = SimpleNamespace(events=events, pairs=training_pairs(y,ordinal,scan["position"],c4["candidate_radius_mm"]))
    draws = np.zeros(3,int)
    for units,_ in batches(bank,c4["updates"],c4["seed"],c4["batch_size"]):
        draws += np.bincount([u[2] for u in units],minlength=3)
    return actual, draws


def filtered_prob(p, bias, temperature):
    if temperature == 1. and not np.any(bias):
        return p
    return softmax(np.log(np.maximum(p,1e-10))/temperature + bias,axis=1)


def calibrate(scans, model, method, sampler, temperatures, exclude=None):
    rows = [(s.pred[model]["probability"],s.truth["event"]) for s in scans
            if s.scan is not None and s.case != exclude]
    prior = np.ones(3)/3
    if not rows:
        return np.zeros(3),1.,prior
    pp = np.concatenate([p[y>=0] for p,y in rows])
    labels = np.concatenate([y[y>=0] for _,y in rows])
    prior = (np.bincount(labels,minlength=3)+1)/(len(labels)+3)
    if method=="prior":
        return np.log(prior)-np.log(sampler),1.,prior
    if method=="temperature":
        loss=lambda t: -np.log(np.maximum(filtered_prob(pp,np.zeros(3),t)[np.arange(len(labels)),labels],1.e-10)).mean()
        return np.zeros(3),min(temperatures,key=loss),prior
    return np.zeros(3),1.,prior


def event_proposal(p, threshold):
    event = np.where(p.max(1)>=.5,p.argmax(1),-1)
    return np.where((event==GAP)&(p[:,GAP]<threshold),-1,event)


def track_decoder(scan, event, p, mode, model, c4, cfg):
    if mode=="published":
        n,t,e,a=decode(model,scan,event,p,c4)
        return n,t,e,a,0,False
    if model=="3D-distance":
        d = np.linalg.norm(scan["position"][:,None]-scan["position"][None],axis=-1)
        association=np.exp(-d/12)
        threshold=.45
    else:
        association=p["association"]
        threshold=c4["association_probability"]
    groups = complete_link(scan["position"],event,association,threshold,c4["max_track_extent_mm"])
    good,bad=[],[]
    for g in groups:
        distinct = len(g)>=cfg["track_min_observations"] and np.max(pdist(scan["position"][g]))>=cfg["track_pose_diversity_mm"]
        (good if distinct else bad).append(g)
    relation = p["relation"] if model in ("Geometry","C4-Relative") else None
    n,t,e,a=structured(scan,event,good,c4,relation)
    # Local absolute evidence is allowed even when a global count fails. An
    # unresolved track at or between the observed sacrum and first supported
    # track blocks the local claim. It remains visible in the exported track list.
    local = False
    x = -scan["position"][:,0]
    caudal = x[(event==SACRUM)&scan["valid"]]
    if a and t and t[0]["absolute_ordinal"]==0 and len(caudal):
        hi = t[0]["longitudinal_mm"]
        competing = any(caudal.max() < np.median(x[g]) <= hi + 3 for g in bad)
        if not competing and has_coverage(caudal.max(),hi,x[scan["valid"]],c4["max_coverage_step_mm"]):
            n[t[0]["frames"]]=1
            t[0]["absolute_ordinal"]=1
            t[0]["ordinal_hypotheses"]=[1]
            local = True
    t += [dict(frames=g,relative_track=0,absolute_ordinal=0,ordinal_hypotheses=[],
               longitudinal_mm=float(np.median(x[g])),reason="unsupported track retained without a count") for g in bad]
    return n,t,e,a,len(bad),local


def results(s,event,ordinals,tracks,rejected,anchored,local,edges):
    y, gold = s.truth["event"],s.truth["ordinal"]
    usable = [g for g in tracks if g.get("reason")!="unsupported track retained without a count"]
    active=np.full(len(event),-1,int)
    for k,t in enumerate(usable):
        active[t["frames"]]=k
    seen=set(gold[y==GAP].tolist())
    detected=set(gold[(y==GAP)&(event==GAP)].tolist())
    tracked=set(gold[(y==GAP)&(active>=0)].tolist())
    assigned=set(gold[(y==GAP)&(ordinals>0)].tolist())
    correct=set(gold[(y==GAP)&(ordinals==gold)].tolist())
    z=count_statistics(y,gold,event,ordinals,s.complete,usable)
    verified=len([g for g in usable if any(y[j]==GAP for j in g["frames"]) and
                 len({gold[j] for j in g["frames"] if y[j]==GAP})==1])
    comparable=verified+z["spurious"]+z["merged"]
    return dict(**z,all_tracks=len(tracks),outliers=rejected,observed_physical=len(seen),
                detected_physical=len(detected),retained_physical=len(tracked),lost_physical=len(seen-tracked),
                assigned_physical=len(assigned),correct_physical=len(correct),
                adjudicated_wrong_ordinal=int(((ordinals>0)&(y>=0)&~((y==GAP)&(ordinals==gold))).sum()),
                confirmed_tracks=verified,adjudicated_tracks=comparable,anchor=anchored,local=local,
                over_five_supported=len(usable)>5,over_five_proposed=len(tracks)>5,
                adjacent_edges=sum(bool(v["adjacent"]) for v in edges),
                unsupported_adjacencies=sum(not v["adjacent"] and v["bone_between"] and v["sampled"] for v in edges),
                sampling_holes=sum(not v["sampled"] for v in edges),
                missing_intervening_bone=sum(not v["bone_between"] for v in edges))


def diagnostics(s, p, name, method, parameters):
    y=s.truth["event"]
    use=y>=0
    table=[]
    for k in (0,1,2):
        target=(y==k) & use
        pos=p[:,k]
        for threshold in (.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.95,.98,.99):
            accepted=(pos>=threshold)&use
            table.append(dict(role=s.role,domain=s.arm,case=s.case,model=name,calibration=method,
                              kind="precision_recall",label=k,cut=threshold,count=int(accepted.sum()),
                              true=int((accepted&target).sum()),positives=int(target.sum())))
        for lo in np.arange(0,1,.1):
            ix=use & (pos>=lo) & (pos<(lo+.10000001 if lo>.8 else lo+.1))
            table.append(dict(role=s.role,domain=s.arm,case=s.case,model=name,calibration=method,
                              kind="reliability",label=k,cut=round(float(lo),1),count=int(ix.sum()),
                              true=int((ix&target).sum()),probability_sum=float(pos[ix].sum())))
    return table


def apply_actors(s, pol, c4, cfg):
    classifier, association, calibration, threshold, route = pol["choice"]
    p = filtered_prob(s.pred[classifier]["probability"],np.asarray(pol["bias"]),pol["temperature"])
    event = event_proposal(p,threshold)
    other = s.pred[association] if association!="3D-distance" else {}
    n,t,e,a,drop,local=track_decoder(s.scan,event,other,route,association,c4,cfg)
    return p,event,n,t,e,a,drop,local


def utility(rows):
    positive = sum(v["true_gap_frames"] for v in rows)
    fp = sum(v["false_gap_frames"] for v in rows)
    meas = sum(v["observed_physical"] for v in rows)
    retained = sum(v["retained_physical"] for v in rows)
    precision = positive/max(1,positive+fp)
    recall=retained/max(1,meas)
    # Preserve nontrivial physical coverage before optimizing precision.
    return (precision,recall,sum(v["correct_physical"] for v in rows),-sum(v["spurious"] for v in rows))


def run(root, work, out, cfg, c4):
    from .pre_v36_run import csv_output
    path=work/"sonogym-v35"
    records=sealed(path/"dataset/dataset.json")["records"]
    hashes=[]
    actual,draws=fit_distribution(path,records,c4)
    sampler=draws/draws.sum()
    validation=[Scan(path,r,ARMS,hashes) for r in records if r["role"]=="validation"]
    for s in validation:
        s.adjudicate(hashes)
    direct=[s for s in validation if s.arm=="direct"]
    reference=("C4-Relative","C4-Relative","original",.5,"published")
    grid=[reference]+[(c,a,m,t,"outlier") for (c,a),m,t in product(
        cfg["b_modes"],("original","prior","temperature"),cfg["gap_thresholds"])]
    all_rows=[]
    calrows=[]
    cache={}
    for s in validation:
        if s.scan is None:
            continue
        peers=[q for q in validation if q.arm==s.arm]
        for name,method in product(ARMS,("original","prior","temperature")):
            values=calibrate(peers,name,method,sampler,cfg["temperatures"],s.case)
            cache[s.case,s.arm,name,method]=values
            probs=filtered_prob(s.pred[name]["probability"],*values[:2])
            calrows+=diagnostics(s,probs,name,method,values)
    candidates={}
    for choice in grid:
        tag="/".join(map(str,choice))
        subset=[]
        for s in validation:
            c,a,m,_,_=choice
            bias,temp,_=cache[s.case,s.arm,c,m]
            _,event,n,t,e,anchor,drop,local=apply_actors(s,dict(choice=choice,bias=bias,temperature=temp),c4,cfg)
            row=dict(role=s.role,domain=s.arm,case=s.case,method=tag,status="measured",
                     **results(s,event,n,t,drop,anchor,local,e))
            all_rows.append(row)
            if s.arm=="direct":
                subset.append(row)
        measure=utility(subset)
        if measure[1]>=cfg["event_retention_floor"]:
            candidates[choice]=measure
    # Include a simplicity comparator with the same physical-retention floor.
    selected=max(candidates,key=candidates.get) if candidates else reference
    geometric=[k for k in candidates if k[1]=="3D-distance"]
    simpler=max(geometric,key=candidates.get) if geometric else ("C4-Image","3D-distance","original",.5,"outlier")
    locked={}
    for label,choice in (("published",reference),("validation_selected",selected),("geometry_comparator",simpler)):
        bias,temp,pv=calibrate(direct,choice[0],choice[2],sampler,cfg["temperatures"])
        locked[label]=dict(choice=choice,bias=bias,temperature=temp,qualified_validation_prior=pv,
                           validation_measure=candidates.get(choice))
    receipt(out/"B_policy_lock.json",dict(policies=locked,fit_observations=actual,
              effective_training_draws=draws,selection_domain="direct validation anatomy LOO",
              executed_sweeps="Same policy transfer. Robot LOO descriptive only.", data=file_sha256(path/"dataset/dataset.json")))
    locked=sealed(out/"B_policy_lock.json")["policies"]
    # Delay opening the held inventory and labels until the method is sealed.
    held=[Scan(path,r,ARMS,hashes) for r in records if r["role"]=="held"]
    map_rows=[]
    seals={}
    for s in validation+held:
        with_capture=s.scan is not None
        base,inc,_=load_benchmark(work/"sonogym-v34",s.case)
        incumbent=inc["levels"][0]
        prepared=multiple_surface_owners(base,acoustic_echoes(s.scan)) if with_capture else {}
        for tag,policy in locked.items():
            if with_capture:
                p,e,n,t,edges,anchor,rejected,local=apply_actors(s,policy,c4,cfg)
                claims,links=paired_surfaces(e,s.scan,t,prepared)
            else:
                claims,links={},[]
            res,who=repair(base,incumbent,claims,links,False)
            guarded,_=repair(base,incumbent,claims,links,True)
            from .stage1_landmark_v81_data import emit
            target=out/"actor"/s.case/s.arm/tag
            h=emit(target.with_suffix(".npz"),levels=guarded,unrestricted=res)
            receipt(target.with_suffix(".json"),dict(arrays=h,claim=claims,policy=tag,all_tracks=t if with_capture else [],
                     observed_relations=edges if with_capture else [],whole=who))
            seals[f"{s.case}/{s.arm}/{tag}"]=file_sha256(target.with_suffix(".json"))
            for arm,level in (("unrestricted",res),("safeguarded",guarded)):
                map_rows.append(dict(role=s.role,domain=s.arm,case=s.case,method=tag,emission=arm,
                    claims=len(claims),measured=with_capture,**scored(root,s.case,base,incumbent,level)))
            if not with_capture:
                all_rows.append(dict(role=s.role,domain=s.arm,case=s.case,method=tag,status="missing acquisition"))
                continue
            # C4 observations and both complete maps are sealed before this target is touched.
            s.adjudicate(hashes)
            all_rows.append(dict(role=s.role,domain=s.arm,case=s.case,method=tag,status="measured",
                                  **results(s,e,n,t,rejected,anchor,local,edges)))
            if s.role=="held":
                calrows+=diagnostics(s,p,policy["choice"][0],tag,None)
    receipt(out/"B_actor_seal.json",seals)
    # Probe whether conditional score distributions are stable across the two
    # predeclared validation halves. This cannot establish training label shift.
    shifts=[]
    for arm in ("direct","sweep"):
        ordered=sorted([s for s in validation if s.arm==arm and s.scan is not None], key=lambda s:s.case)
        for name in ARMS:
            for y in (0,1,2):
                hh=[]
                for group in (ordered[::2],ordered[1::2]):
                    v=np.concatenate([q.pred[name]["probability"][q.truth["event"]==y,GAP] for q in group])
                    hist=np.histogram(v,bins=np.linspace(0,1,11))[0]
                    hh.append((len(v),hist/max(1,len(v))))
                shifts.append(dict(domain=arm,model=name,conditional_class=y,half_a=hh[0][0],half_b=hh[1][0],
                    total_variation=float(abs(hh[0][1]-hh[1][1]).sum()/2) if all(k[0] for k in hh) else None))
    checked=[r for r in all_rows if r["method"] in locked]
    fail_fields=("case","role","domain","method","status","missed","duplicates","merged","spurious","outliers",
                 "false_gap_frames","unadjudicated_tracks","over_five_proposed","over_five_supported","anchor",
                 "adjacent_edges","unsupported_adjacencies","sampling_holes","missing_intervening_bone","local")
    failures=[{k:r.get(k) for k in fail_fields} for r in checked]
    for name,data in (("DECODER_FAILURES",failures),("FROZEN_CALIBRATION",calrows),("PHYSICAL_OPERATING_POINTS",all_rows),
                      ("FROZEN_MAP_RESULTS",map_rows),("PRIOR_SHIFT",shifts),("B_INPUT_HASHES",hashes)):
        csv_output(out/f"{name}.csv",data)
    c1=path/"results/C1.csv"
    (out/"C1_FROZEN_REFERENCE.csv").write_text(c1.read_text())
