"""Reproduce V7.2 and isolate failure mechanisms on fitting and calibration."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from sys import _getframe
from unittest.mock import patch

import numpy as np

from run_stage1_confirmation import file_sha256
from . import stage1_landmark_v71 as v71_model
from . import stage1_landmark_v72 as base
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v7 import geometric_side, identity, region
from .stage1_landmark_v7_study import json_value, outputs, reference, reference_anchor
from .stage1_landmark_v71_study import diagnostics_anchor, relative_arrays
from .stage1_landmark_v72_controls import sides_v7
from .stage1_landmark_v72_study import (
    LEGACY, cfgs, fit_arm, load_case, metrics, slot_audit, verify,
)

PRIMARY = ("TP_R", "TP_L", "SAP_R", "SAP_L", "SP")
COUNT = base.primary_chain
SUPPORT = base.support
BUILD = base.make_sequences
START = base.resolve_numbering


def summary(record, decision, v7):
    q = metrics(record, decision, outputs(len(record["xyz"]), decision), v7, False)
    return {k:q[k] for k in ("lumbar_joint", "level", "laterality", "part_joint", "relative",
                              "owner_slots", "starting_validated", "wrong_level_points")}


def ownership(level, mask, ids):
    h = Counter(level[ids][mask[ids]].tolist())
    total = sum(h.values())
    best = h.most_common(1)
    return (best[0][0] if total >= 6 and best[0][1] > .5*total else 0,
            best[0][1]/total if total else 0., dict(h))


def audit_observations(record, regions, seq, d, fit, cfg):
    l, _, _, lum, _, joint = reference(record)
    active = {tuple(x) for x in d["sequence_trace"]["primary_source_regions"]}
    row, scores = {}, {}
    for name, obs in seq.items():
        out = []
        for z in obs:
            ids = np.concatenate([regions[i]["vertices"] for i in z["members"]])
            owner, purity, h = ownership(l, lum, ids)
            out.append({**z, "owner":owner, "purity":purity, "owner_counts":h,
                        "measured":len(ids), "fragment_count":len(z["members"]),
                        "semantic_confidence":float(np.mean([regions[i]["confidence"] for i in z["members"]])),
                        "primary":name == d["primary"] and tuple(z["members"]) in active})
        distances = {"same_owner_mm":[], "distinct_owner_mm":[]}
        for a,b in combinations([z for z in out if z["owner"]],2):
            key = "same_owner_mm" if a["owner"] == b["owner"] else "distinct_owner_mm"
            distances[key].append(abs(a["position"]-b["position"]))
        row[name] = {"observations":out, "owners":sorted({z["owner"] for z in out if z["owner"]}), **distances}
        if name not in PRIMARY:
            continue
        chain, _, score = COUNT(name,seq,fit["spacing"],cfg)
        poss = np.array([obs[i]["position"] for i in chain])
        if not len(poss):
            scores[name] = {"indices":[]}
            continue
        pot = np.diff(poss)/fit["spacing"]
        penalty = sum(.60*abs(s-max(1,round(s)))+.14*max(0.,s-1.)+(.70 if s<cfg["short_spacing_fraction"] else 0.) for s in pot)
        agreement = .11*sum(base.match_sequence(v,poss)[2] for key,v in seq.items() if key != name and key in PRIMARY)
        coverage = .15*min(1.,np.ptp(poss)/(4*fit["spacing"]))
        obs_weight = sum(obs[i]["weight"] for i in chain)
        evidence = sum(min(sum(w[v] for v in base.distinct_votes(w,cfg["insert_pair_weight"])-{name}),2.)
                       for w in (SUPPORT(seq,x) for x in poss))*.19
        np.testing.assert_allclose(score, obs_weight+evidence-penalty+agreement+coverage)
        scores[name] = {"indices":chain, "positions":poss, "score":score,
                        "observation_weight":obs_weight, "length":len(chain), "mean_weight":obs_weight/len(chain),
                        "support_contribution":evidence,"spacing_penalty":penalty,"agreement":agreement,"coverage":coverage,
                        "owners":[out[i]["owner"] for i in chain]}
    raw = [{"id":i, "part":q["part"], "width":float(q["upper"][0]-q["lower"][0]),
            "position":q["position"], "semantic_confidence":q["confidence"], "points":len(q["vertices"]),
            "purity_and_owners":ownership(l, lum, q["vertices"])} for i,q in enumerate(regions) if q["part"]<3]
    return row, scores, raw


def merge_by_reference(record, regions, seq):
    l, p, side, lum, _, joint = reference(record)
    for name, obs in seq.items():
        groups = defaultdict(list)
        for i,q in enumerate(obs):
            ids = np.concatenate([regions[j]["vertices"] for j in q["members"]])
            expected = 2 if name=="SP" else {"L":0,"R":1}.get(name[-1],-1)
            owner, purity, _ = ownership(l, lum, ids)
            verified = joint[ids] & (p[ids]==q["part"]) & (side[ids]==expected) & (l[ids]==owner)
            genuine = owner and purity>=.80 and verified.sum()>=6
            groups[owner if genuine else -(i+1)].append(q)
        seq[name] = sorted([
            {**z[0], "members":sorted(i for q in z for i in q["members"]),
             "weight":max(q["weight"] for q in z),
             "position":float(np.median([q["position"] for q in z]))}
            for z in groups.values()], key=lambda q:q["position"])
    return seq


def split_by_reference(record, x, p, regions, part=None):
    l, _, _, lum, _, _ = reference(record)
    revised = []
    for q in regions:
        ids = q["vertices"]
        if q["part"]==3 or (part is not None and q["part"]!=part):
            revised.append(q)
            continue
        h = Counter(l[ids][lum[ids]].tolist())
        strong = [k for k,n in h.items() if n>=6 and n>=.18*sum(h.values())]
        if len(strong) < 2:
            revised.append(q)
            continue
        parts = [ids[l[ids]==k] for k in strong]
        unverified = ids[~np.isin(l[ids],strong)]
        parts.append(unverified)
        revised.extend(region(x,p,q["part"],idx,q["parent"]) for idx in parts if len(idx))
    return revised


def observe_support(seq, positions, threshold):
    """Record actual winner IDs and their monotone counterparts at the same positions."""
    best = defaultdict(list)
    matches = base.match_all(seq,np.asarray(positions))
    table = []
    for j,pos in enumerate(positions):
        row = []
        for name,oo in seq.items():
            mapping,w,_ = matches[name]
            if not len(oo):
                continue
            i = int(np.argmax(w[:,j]))
            if w[i,j]>=threshold:
                best[(name,i)].append(j+1)
                row.append({"sequence":name,"observation":i,"region_ids":oo[i]["members"],
                            "weight":float(w[i,j]),"exclusive":mapping.get(i)==j})
        table.append({"position":j+1,"votes":row})
    repeated = [{"sequence":n,"observation":i,"regions":seq[n][i]["members"],"positions":j}
                for (n,i),j in best.items() if len(j)>1]
    return {"votes":table,"reused":repeated, "reused_votes":sum(len(a["positions"])-1 for a in repeated),
            "affected_positions":sorted({i for a in repeated for i in a["positions"]})}


def exclusive_at(seq, pos, j, matches=None):
    if matches is None:
        matches = base.match_all(seq,pos)
    return {name:max((float(w[i,j]) for i,k in mapping.items() if k==j),default=0.)
            for name,(mapping,w,_) in matches.items()}


def exclusive_score(name, seq, spacing, cfg):
    chain, rejected, original = COUNT(name,seq,spacing,cfg)
    pos = np.asarray([seq[name][i]["position"] for i in chain])
    matches = base.match_all(seq,pos)
    delta = 0.
    for j,x in enumerate(pos):
        w_new = exclusive_at(seq,pos,j,matches)
        w_old = SUPPORT(seq,x)
        evidence = lambda w:min(sum(w[n] for n in base.distinct_votes(w,cfg["insert_pair_weight"])-{name}),2.)
        delta += .19*(evidence(w_new)-evidence(w_old))
    return chain,rejected,original+delta


def numbering_intervention(pos, seq, anchor, prior, spacing, cfg, v71, *, full=False):
    receipt, levels, reason, valid = START(pos,seq,anchor,prior,spacing,cfg,v71)
    if not len(pos) or "s" not in anchor or not prior:
        return receipt,levels,reason,valid
    candidates = []
    for i,r in enumerate(receipt):
        w = SUPPORT(seq,pos[i])
        votes = base.distinct_votes(w,max(.38,cfg["insert_pair_weight"]))
        d = float(pos[i]-anchor["s"])
        bound = max(-5., prior["mean"]-1.65*prior["scale"])
        compatible = bound <= d <= prior["mean"]+1.65*prior["scale"]
        h,_,_ = v71_model.numberings(pos[i:],seq,anchor,prior,spacing,v71)
        prefix = pos[:i]-anchor["s"]
        # Earlier evidence entirely outside the fitted transition range has a smaller cost.
        skipped = [1.0 if v>=bound else .25 for v in prefix]
        paths = []
        for path in h:
            steps = np.asarray(path["steps"])
            gaps = np.diff(pos[i:])/spacing
            gap_cost = float(np.sum((gaps[:len(steps)]-steps)**2/(2*v71["gap_uncertainty_fraction"]**2)))
            tail = int(np.count_nonzero(np.asarray(path["levels"])==0))
            normalization = sum(skipped)+.25*tail if full else 0.
            score = path["score"]-normalization
            paths.append({**path,"score":score,"suffix_score":path["score"],"scored_intervals":len(steps),
                          "gap_cost":gap_cost,"start_distance_mm":d,"skipped":list(range(1,i+1)),
                          "skipped_cost":sum(skipped),"unnumbered_suffix":tail})
        r.update(votes=sorted(votes),full_chain_paths=paths)
        if full:
            r.pop("selected",None)
            r.pop("competing_paths",None)
            okay = bool(anchor["valid"] and compatible and len(votes)>=cfg["minimum_l5_votes"])
            r.update(valid=okay,reason="compatible measured start" if okay else "insufficient start evidence")
            if okay:
                candidates.extend((path["score"],i,path) for path in paths)
    if not full:
        return receipt,levels,reason,valid
    candidates.sort(key=lambda a:a[0],reverse=True)
    levels = np.zeros(len(pos),dtype=int)
    if not candidates:
        return receipt,levels,"no supported L5 starting position",False
    _, i, best = candidates[0]
    ties = [(j,q) for score,j,q in candidates if best["score"]-score<=v71["numbering_margin"]]
    if best["start"]!=5 or any(j!=i or q["start"]!=5 for j,q in ties):
        return receipt,levels,"competing full-chain interpretations",False
    for k in range(len(pos)-i):
        labels = {q["levels"][k] for _,q in ties}
        if len(labels)==1:
            levels[i+k]=labels.pop()
    receipt[i].update(selected=True,competing_paths=[q for _,q in ties],best=best)
    return receipt,levels,"full-chain interpretation supports the L5 start",True


def label_decision(decision, levels):
    d = deepcopy(decision)
    for q in d["regions"]:
        if q["part"]==3:
            continue
        j=q["relative"]
        q["level"] = int(levels[j-1]) if j else 0
        q["identity"] = identity(q["part"],q["level"],q["side"])
    return d


def oracle_sap(record, d, v7):
    l,p,s,lum,_,joint=reference(record)
    a=outputs(len(l),d); rel=relative_arrays(a,d)
    ownership_of_slot={row["relative"]:row["owner"] for row in slot_audit(record,rel)["rows"] if row["owner"]}
    actor={q["relative"]:q["level"] for q in d["regions"] if q["relative"]}
    use=lum&joint&(p==1)
    valid = use & (a["part"]==1)
    out={}
    for kind in ("association","numbering","both"):
        level=a["level"].copy()
        for i in np.flatnonzero(valid):
            same=[j for j,k in ownership_of_slot.items() if k==l[i]]
            if kind=="association" and same:
                j=min(same,key=lambda j:(j!=rel[i],abs(j-rel[i])))
                level[i]=actor[j]
            elif kind=="numbering" and rel[i] in ownership_of_slot:
                level[i]=ownership_of_slot[rel[i]]
            elif kind=="both" and same:
                level[i]=l[i]
        out[kind]={"reference":int(use.sum()),"joint":int(np.sum(use&(l==level)&(p==a["part"])&(s==a["side"]))),
                   "level":int(np.sum(use&(l==level))),"numbered":int(np.sum(use&(level>0)))}
    return out


def sap_paths(x,record,d,seq,fit,cfg):
    l,p,s,lum,_,joint=reference(record)
    positions=np.array(d["relative_positions_mm"])
    out=[]
    for i,q in enumerate(d["regions"]):
        if q["part"]!=1:
            continue
        ids=q["vertices"]
        own,purity,owners=ownership(l,lum,ids)
        z=x[ids,0]-fit["offsets"]["1"]
        fractions=np.mean(abs(z[:,None]-positions)<=cfg["supplementary_radius_mm"],axis=0)
        info=next(((name,o) for name,t in d["sequences"].items() for o in t["observations"] if i in o["regions"]),None)
        out.append({"source_region":q["source_region"],"region":i,"semantic_confidence":q["confidence"],
                    "owner":own,"purity":purity,"owners":owners,"relative":q["relative"],"level":q["level"],
                    "side":q["side"],"status":q["status"],"eligibility":q["state"],"handling":"split" if q.get("subdivided") else "whole",
                    "in_sequence":info,"whole_region_fractions":fractions,
                    "verified_joint_SAP":int(np.sum(joint[ids]&(p[ids]==1)))})
    return out


def evaluate_case(x, probabilities, regions, anchors, fit, cfg, v71, v7, r, d):
    p=probabilities["R2-61"]; spacing=fit["spacing"]; anchor=anchors["E1"]
    def run(rr=regions):
        return base.decode(x,p,rr,anchors,fit,cfg,v71,v7,"P3")
    line,sides=sides_v7(regions,anchors["historic"],v7)
    seq=BUILD(x,regions,sides,base.classify_regions(x,regions,anchor,spacing,cfg),fit,v71,v7)
    obs, chains, raw = audit_observations(r,regions,seq,d,fit,cfg)
    result = {"baseline":summary(r,d,v7),"observations":obs,"candidate_chains":chains,"raw_regions":raw}
    rows=defaultdict(list)
    def trace(seq, pos):
        weights=SUPPORT(seq,pos)
        selected=base.distinct_votes(weights,cfg["insert_pair_weight"])
        scope=_getframe(1).f_code.co_name
        for name in sorted(selected):
            i=max(range(len(seq[name])),key=lambda i:seq[name][i]["weight"]*max(0.,1-((seq[name][i]["position"]-pos)/seq[name][i]["tol"])**2))
            rows[scope].append({"at_mm":pos,"sequence":name,"observation":i,"regions":seq[name][i]["members"],
                                "weight":weights[name]})
        return weights
    with patch.object(base,"support",trace), patch.object(v71_model,"support",trace):
        tr=run()
    np.testing.assert_array_equal(outputs(len(x),tr)["level"], outputs(len(x),d)["level"])
    def reference_builder(x,rr,side,state,*args):
        return merge_by_reference(r,rr,BUILD(x,rr,side,state,*args))
    with patch.object(base,"make_sequences",reference_builder):
        ref_merge=summary(r,run(),v7)
    split=split_by_reference(r,x,p,regions)
    split_sap=split_by_reference(r,x,p,regions,part=1)
    result["H1"]={"consolidation":ref_merge,"subdivision":summary(r,run(split),v7),
                  "raw_components":len(regions),"after_reference_subdivision":len(split)}
    def force(name):
        return lambda key,*args: COUNT(key,*args) if key==name else ([],[],-np.inf)
    result["H2"]={}
    for name,chain in chains.items():
        if chain["indices"]:
            with patch.object(base,"primary_chain",force(name)):
                result["H2"][name]=summary(r,run(),v7)
    pos=np.array(d["relative_positions_mm"])
    result["H3"]={"fixed_chain":observe_support(seq,pos,cfg["insert_pair_weight"]),"uses":dict(rows)}
    with patch.object(base,"primary_chain",exclusive_score):
        result["H3"]["rank_with_exclusive_complementary_support"]=summary(r,run(),v7)
    result["H4"]={"decisions":sap_paths(x,r,d,seq,fit,cfg),"oracle":oracle_sap(r,d,v7),
                  "reference_SAP_subdivision":summary(r,run(split_sap),v7)}
    l,part,sd,lum,_,joint=reference(r)
    number_args=(pos,seq,anchor,fit["start"]["E1"],spacing,cfg,v71)
    result["H5"]={"retained_support":diagnostics_anchor(x,r,anchors,p,v7),
                  "current_starts":numbering_intervention(*number_args)[0]}
    h,lv,why,ok=numbering_intervention(*number_args,full=True)
    dec=label_decision(d,lv);dec.update(transition_supported=ok,transition_reason=why)
    result["H5"]["full_chain"]={"result":summary(r,dec,v7),"starts":h}
    matches=base.match_all(seq,pos)
    def matched_support(obs, value):
        j=int(np.argmin(abs(pos-value)))
        return exclusive_at(obs,pos,j,matches)
    with patch.object(base,"support",matched_support), patch.object(v71_model,"support",matched_support):
        h,lv,why,ok=START(*number_args)
    dec=label_decision(d,lv);dec.update(transition_supported=ok,transition_reason=why)
    result["H5"]["exclusive_start"]={"result":summary(r,dec,v7),"starts":h}
    ref=reference_anchor(x,r,v7)
    if ref["valid"]:
        h,lv,reason,ok=START(pos,seq,{**anchor,"s":ref["s"]},fit["start"]["reference"],spacing,cfg,v71)
        dec=label_decision(d,lv); dec.update(transition_supported=ok,transition_reason=reason)
        result["H5"]["reference_edge"]={"result":summary(r,dec,v7),"starts":h}
    slots=result["baseline"]["owner_slots"]["rows"]
    l5=[z for z in slots if z["owner"]==5]
    if l5:
        j=max(l5,key=lambda z:z["owner_counts"][5])["relative"]-1
        forced=np.zeros(len(pos),dtype=int)
        h,_,_=v71_model.numberings(pos[j:],seq,{**anchor,"s":pos[j]-fit["start"]["E1"]["mean"]},
                                   fit["start"]["E1"],spacing,v71)
        chosen=next(q for q in h if q["start"]==5)
        forced[j:]=chosen["levels"]
        dec=label_decision(d,forced);dec["transition_supported"]=True
        result["H5"]["verified_L5_start"]={"result":summary(r,dec,v7),"slot":j+1}
    a=outputs(len(l),d); mask=lum&joint
    result["H6"]={"oracle_correct":int(np.sum(mask&(part==a["part"])&(l==a["level"]))),
                  "midline":line,"regions":[{"id":i,"side":q["side"],"signed_mm":q["signed_mm"],
                             "lateral_bounds":list(np.asarray([q["lower"][1],q["upper"][1]])),
                             "evaluable":int(mask[q["vertices"]].sum())} for i,q in enumerate(d["regions"])]}
    result["H7"]={"measured_gaps":np.diff(pos),"fit_offset_spread_mm":fit["spread"],
                  "region_widths_mm":[q["width"] for q in raw],"fragments":[q["fragment_count"] for t in obs.values() for q in t["observations"]],
                  "region_confidences":[q["semantic_confidence"] for q in raw]}
    return result


def investigate(source,v6,old,parent,prior,out):
    cfg,v71,v7=cfgs()
    cal=verify(parent,prior); fit=cal["fit"]
    seal=sealed(old/"predictions.json")
    prior_seal=sealed(prior/"predictions.json")
    check(prior/"predictions.json",sealed(prior/"evaluation.json")["predictions_sha256"])
    _,clouds=read_samples(source,v6,{"training","calibration","evaluation"},False)
    verified={}
    for sid,r in clouds.items():
        x,_,p,rr,aa=load_case(old,seal,sid,r,v71,v7)
        archive=prior/"actor"/f"{sid}.npz"
        check(archive,prior_seal["sessions"][sid]["npz"])
        with np.load(archive) as z:
            np.testing.assert_array_equal(z["xyz_mm"],r["xyz"])
            for key in (*LEGACY,"P3"):
                d=fit_arm(x,p,rr,aa,fit,cfg,v71,v7,key)
                a=outputs(len(x),d)
                a["relative"]=relative_arrays(a,d)
                for k,v in a.items():
                    np.testing.assert_array_equal(v,z[key+"__"+k])
        verified[sid]=len(x)
        print("reproduced",sid,len(x),flush=True)
    _,records=read_samples(source,v6,{"training","calibration"},True)
    rows={}
    for sid,r in records.items():
        x,_,p,rr,aa=load_case(old,seal,sid,r,v71,v7)
        d=fit_arm(x,p,rr,aa,fit,cfg,v71,v7,"P3")
        rows[sid]=evaluate_case(x,p,rr,aa,fit,cfg,v71,v7,r,d)
        print("investigated",sid,flush=True)
    freeze(out/"diagnostic_evidence.json",json_value({"sessions":rows,"vertices":verified,
           "v72_calibration_sha256":file_sha256(prior/"calibration.json"),
           "v72_predictions_sha256":file_sha256(prior/"predictions.json"),
           "diagnostic_code_sha256":file_sha256(Path(__file__))}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","v6","old","parent","prior","out"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    investigate(a.source,a.v6,a.old,a.parent,a.prior,a.out)
