"""Replay the archived counter, audit tracks, and score measured-map repairs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v29_evaluate import reference
from .stage1_landmark_v29_metrics import compare_fixed,fields,preservation
from .stage1_landmark_v31_evaluate import fixed_index
from .stage1_landmark_v34_counting import BONE,GAP,SACRUM,sequential,spatial
from .stage1_landmark_v34_integrate import association,owners
from .stage1_landmark_v34_repair import read_map
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_c_v35_capture import PROTOCOL,V17
from .stage1_model_c_v35_tracks import (anonymous_tracks,count_statistics,oracle_relation,structured,track_statistics)

V34 = Path("experiments/multi_anatomy/stage1_model_b_v34/protocol.json")


def load_benchmark(archive, case):
    source=archive.parent/"sonogym-v32"/"inventory"
    p,=source.glob(f"*/{case}/E0-S1.npz")
    original,card=read_map(p)
    fit = sealed(archive/"repair/actor_seal.json")
    repaired,r_card=read_map(Path(fit["maps"][case]).with_suffix(".npz"))
    for key in ("xyz_mm","vertex","part","side","membership"):
        np.testing.assert_array_equal(repaired[key],original[key])
    return original,repaired,card


def window_claims(events, scan, tracks, matched):
    """Associate repeatable owner evidence across calibrated passes."""
    x=-scan["position"][:,0]
    votes=defaultdict(lambda:defaultdict(set))
    links=[]
    for index,t in enumerate(tracks,1):
        k=t["absolute_ordinal"]
        if not k:
            continue
        contributions=defaultdict(set)
        for f in t["frames"]:
            for side,code in ((1,BONE),(-1,SACRUM if k==1 else BONE)):
                d=side*(x-x[f])
                mask = (events==code)&(d>=2)&(d<=11)&(
                        np.linalg.norm(scan["position"]-scan["position"][f],axis=1)<=17)
                for obs in np.flatnonzero(mask):
                    source=int(scan["frame"][obs])
                    owner=matched.get(source,-1)
                    if owner>=0 or side==-1 and k==1 and owner==-2:
                        contributions[side,owner].add(source)
        selected={}
        for s in (-1,1):
            support=[(len(v),owner) for (direction,owner),v in contributions.items() if direction==s]
            support.sort(reverse=True)
            if support and support[0][0]>=2 and (len(support)==1 or support[0][0]>=2*support[1][0]):
                selected[s]=support[0][1]
        if set(selected)!={-1,1} or selected[1]<0 or selected[-1]==selected[1] or (
                k==1 and selected[-1]!=-2):
            continue
        for side,level in ((1,6-k),(-1,7-k)):
            group=selected[side]
            if group>=0 and 1<=level<=5:
                votes[group][level].add(index)
                links.append((group,level,index))
    return {g:next(iter(v)) for g,v in votes.items() if len(v)==1},links


def multiple_surface_owners(base, measured):
    """Return several repeatable registered surface groups per frame."""
    if not len(measured["xyz"]):
        return {}
    dist,ix=cKDTree(base["xyz_mm"]).query(measured["xyz"],k=2)
    a,b=ix.T
    part,side=base["part"],base["side"]
    group=np.where(part==3,-2,base["membership"])
    near=(dist[:,0]<=2.) & (group[a]!=-1) & ((group[a]==group[b]) | (dist[:,1]-dist[:,0]>=.25))
    accepted=np.flatnonzero(near)
    frames=measured["frame"]
    result={}
    for f in np.unique(frames[accepted]):
        use=accepted[frames[accepted]==f]
        votes=Counter((int(group[a[i]]),int(part[a[i]]),int(side[a[i]])) for i in use)
        result[int(f)]={k:n for k,n in votes.items() if n>=3 and (k[1]>=2 or k[2] in (0,1))}
    return result


def paired_surfaces(events, scan, tracks, matched, verify=None):
    """Require corroborated surface links on both observed sides of a gap."""
    x=-scan["position"][:,0]
    candidates=defaultdict(lambda:defaultdict(set))
    records=[]
    for index,track in enumerate(tracks,1):
        ordinal=track["absolute_ordinal"]
        if not ordinal:
            continue
        support=defaultdict(set)
        for f in track["frames"]:
            for s,label in ((1,BONE),(-1,SACRUM if ordinal==1 else BONE)):
                d=(x-x[f])*s
                nearby=np.flatnonzero((events==label)&(d>=1.5)&(d<=12)&(
                                      np.linalg.norm(scan["position"]-scan["position"][f],axis=1)<=18))
                for j in nearby:
                    frame=int(scan["frame"][j])
                    for group,part,side in matched.get(frame,{}):
                        expected=6-ordinal if s>0 else 7-ordinal if ordinal>1 else 0
                        if verify is not None and verify.get(group)!=expected:
                            continue
                        support[s,group,part,side].add(frame)
        surfaces=defaultdict(list)
        for (s,group,part,side),frames in support.items():
            if len(frames)>=2:
                surfaces[s,part,side].append((len(frames),group))
        choice={}
        for family,options in surfaces.items():
            options.sort(reverse=True)
            if len(options)==1 or options[0][0]>=2*options[1][0]:
                choice[family]=options[0][1]
        sacral=any(s==-1 and part==3 and g==-2 for (s,part,side),g in choice.items())
        for (s,part,side),high in choice.items():
            if s!=1 or high<0:
                continue
            low=choice.get((-1,part,side))
            if ordinal==1 and not sacral or ordinal>1 and (low is None or low==high or low<0):
                continue
            tested=[(high,6-ordinal)]
            if ordinal>1:
                tested.append((low,7-ordinal))
            for group,value in tested:
                if 1<=value<=5:
                    candidates[group][value].add(index)
                    records.append((group,value,index))
    return {g:next(iter(c)) for g,c in candidates.items() if len(c)==1},records


def measured_owner_truth(root, case, base, matched):
    """Evaluator-only ownership valid on the same physically matched groups."""
    truth,_=reference(root/V17,case)
    index=fixed_index(base["xyz_mm"],truth)
    group=base["membership"][np.maximum(index,0)]
    groups={g for values in matched.values() for g,_,_ in values}
    result={-2:0}
    for k in groups-{-2}:
        eligible=(index>=0)&(group==k)&(truth["part"]<3)
        if not np.any(eligible):
            continue
        label,n=Counter(truth["owner"][eligible]).most_common(1)[0]
        if n>=.8*eligible.sum():
            result[k]=int(label)
    return result


def repair(base, current, claim, links, safeguard):
    """Bound repair to supported measured instances; retain the rest byte-exactly."""
    output = current.copy()
    edits = {}
    support=defaultdict(set)
    for group,level,source in links:
        if claim.get(group)==level:
            support[group].add(source)
    for group,level in claim.items():
        ids = base["membership"]==group
        if not ids.any() or np.any(base["part"][ids]==3):
            continue
        old=np.unique(current[ids])
        if len(old)!=1 or old[0]==level:
            continue
        edits[group]=(int(old[0]),int(level))
    numbered=set(np.unique(base["membership"][(base["membership"]>=0)&(current>0)]))
    conflicts={g for g,(old,_) in edits.items() if old>0}
    offsets={edits[g][1]-edits[g][0] for g in conflicts}
    witnesses={track for g in conflicts for track in support[g]}
    whole=(len(conflicts)>=2 and conflicts==numbered and len(offsets)==1 and len(witnesses)>=3
           and (not safeguard or all(len(support[g])>=2 for g in conflicts)))
    for group,(old,level) in edits.items():
        local=(len(conflicts)==1 and abs(level-old)==1 and (not safeguard or len(support[group])>=2))
        if not old or whole or local:
            output[base["membership"]==group]=level
    return output,whole


def scored(root, case, base, original, level):
    truth, _=reference(root/V17,case)
    index=fixed_index(base["xyz_mm"],truth)
    seen,_,_,_,_,baseline=compare_fixed(index,fields(base["part"],original,base["side"]),truth)
    _,_,_,correct,lumbar,new=compare_fixed(index,fields(base["part"],level,base["side"]),truth)
    group=preservation(new,baseline,seen,lumbar)
    return dict(lumbar=int(new[lumbar].sum()),full=int(new.sum()),level=int(correct[lumbar,1].sum()),
                denominator=int(lumbar.sum()),full_den=len(lumbar),anchor="incumbent_retained",
                changed_vertices=int(np.sum(original!=level)),
                **{f"{scope}_{k}":v for scope in ("lumbar","full") for k,v in group[scope].items()})


def oracle_owner(root, case, base, public, mapped, scan, event, ordinal):
    """Use qualified evaluator identity only on echo-supported measured groups."""
    truth,_=reference(root/V17,case)
    ix=fixed_index(base["xyz_mm"],truth)
    groups=base["membership"][np.maximum(ix,0)]
    by_frame={}
    for i,f in enumerate(scan["frame"]):
        support=mapped.get(int(f))
        if event[i]==SACRUM and support==-2:
            by_frame[int(f)]=-2
            continue
        if event[i]!=BONE or support is None or support<0:
            continue
        use=(ix>=0)&(truth["part"]<3)&(groups==support)
        target=6-ordinal[i]
        if use.any() and np.mean(truth["owner"][use]==target)>=.8:
            by_frame[int(f)]=support
    return by_frame


def ladders(root, old, out, cfg):
    v34=json.loads(V34.read_text())
    p34=v34["pilot"]
    rows,quality,repair_rows,errors=[],[],[],[]
    for bank in sorted((old/"observations").glob("*/robot")):
        case=bank.parent.name
        card=sealed(bank/"receipt.json")
        for file,key in (("observations.npz","observations"),("supervision.npz","supervision")):
            check(bank/file,card[key])
        scan=npz(bank/"observations.npz")
        truth=npz(bank/"supervision.npz")
        event,ordinal=truth["event"],truth["ordinal"]
        complete=card["oracle"]["eligible_complete"]
        x=-scan["position"][:,0]
        old_sp,old_tracks=spatial(event,x,valid=scan["valid"],merge_mm=8,maximum_gap_mm=7.5)
        groups=anonymous_tracks(event,ordinal)
        o2,tracks2,_,a2=structured(scan,event,groups,cfg)
        relation=oracle_relation(scan,event,ordinal,groups,cfg)
        o3,tracks3,edges,a3=structured(scan,event,groups,cfg,relation)
        benchmark, anchored, card_map=load_benchmark(old,case)
        public=npz(bank.parent/"sweep_public_echoes.npz")
        echo_params=v34["integration"]
        matched=owners(benchmark,scan,public,echo_params)
        perfect_match=oracle_owner(root,case,benchmark,public,matched,scan,event,ordinal)
        for arm, values, tracks in (("O1_V34_sequential",sequential(event),[]),
                                    ("O1_V34_spatial",old_sp,old_tracks),
                                    ("O2_anonymous",o2,tracks2),("O3_observed_relative",o3,tracks3)):
            z=count_statistics(event,ordinal,event,values,complete,tracks)
            claims,links=window_claims(event,scan,tracks,matched)
            candidate,_=repair(benchmark,anchored["levels"][0],claims,links,False)
            scored_map=scored(root,case,benchmark,anchored["levels"][0],candidate)
            rows.append(dict(case=case,arm=arm,**z,linked_instances=len(claims),
                             recoverable=scored_map["lumbar_gained"],damaged=scored_map["lumbar_damaged"]))
        multi=multiple_surface_owners(benchmark,public)
        eligible_owners=measured_owner_truth(root,case,benchmark,multi)
        for kind,matches in (("V34_motion_association",matched),("actor_visible_geometry",matched),
                             ("perfect_on_matched_support",perfect_match),
                             ("paired_measured_surfaces",multi),("paired_surface_owner_oracle",multi)):
            if kind=="V34_motion_association":
                claim,ev,_=association(scan,event,tracks3,matches,echo_params)
                links=[(g,k,j) for j,e in enumerate(ev) for g,k in e["clusters"].items()]
            elif kind.startswith("paired_"):
                claim,links=paired_surfaces(event,scan,tracks3,matches,eligible_owners if kind.endswith("oracle") else None)
            else:
                claim,links=window_claims(event,scan,tracks3,matches)
            updated,_=repair(benchmark,anchored["levels"][0],claim,links,False)
            repair_rows.append(dict(case=case,arm=kind,matched_frames=len(matches),owned_groups=len(claim),
                                   **scored(root,case,benchmark,anchored["levels"][0],updated)))
        p=old/"c3/C3-Spatial/predictions"/case/"native.npz"
        if p.is_file():
            sealed_pred=sealed(p.with_suffix(".json"))
            check(p,sealed_pred["probabilities"])
            prob=npz(p)["probability"]
            detect=np.where(prob.max(1)>=.5,prob.argmax(1),-1)
            out_ord,pred_tracks=spatial(detect,x,valid=scan["valid"],merge_mm=8,maximum_gap_mm=7.5)
            for legacy in (True,False):
                quality.append(dict(case=case,mode="published" if legacy else "qualified_gap_only",
                                    **track_statistics(event,ordinal,detect,pred_tracks,legacy=legacy)))
        else:
            detect=None
            pred_tracks=[]
        all_ord=set(ordinal[event==GAP].tolist())
        window = card["evaluator_frames"]
        geometry = npz(root/"stage1-model-b-v15-4-20261210/annotations"/f"{case}.npz")
        # First diagnosed failure is backed by available receipts. An absent
        # label is unknown visibility if the acoustic test was inconclusive.
        for k in range(1,6):
            chords=geometry[f"geometry_{k+26}"]
            hit=bool(len(chords) and (np.min(-chords[:,:,0])<=x.max() and np.max(-chords[:,:,0])>=x.min()))
            eligible=k in all_ord
            candidate=sum(k+26 in w["gap_candidates"] for w in window)
            identities=[]
            for track in pred_tracks:
                selected=np.asarray(track["frames"],dtype=int)
                identities.append(set(ordinal[selected[event[selected]==GAP]].tolist()))
            fragments=sum(k in g for g in identities)
            merged=any(k in g and len(g)>1 for g in identities)
            errors.append(dict(case=case,event=k,pose_range_overlaps=hit,proxy_available=bool(len(chords)),
                        track_fragments=fragments if detect is not None else None,track_merged=merged if detect is not None else None,
                        visibility_windows=candidate,qualified=eligible,
                        detected=None if detect is None else bool(np.any((event==GAP)&(ordinal==k)&(detect==GAP))),
                        correct_O2=int(np.sum((event==GAP)&(ordinal==k)&(o2==k))),
                        correct_O3=int(np.sum((event==GAP)&(ordinal==k)&(o3==k))),
                        diagnosis="missing proxy" if not len(chords) else "acquisition range" if not hit else
                        "echo visibility unadjudicated" if not eligible and not candidate else
                        "ownership qualification" if not eligible else
                        "classification" if detect is not None and not np.any((event==GAP)&(ordinal==k)&(detect==GAP)) else
                        "same gap split" if fragments>1 else "different gaps merged" if merged else
                        "missing sacrum" if not a3 else "anchor or relation" if not np.any((event==GAP)&(ordinal==k)&(o3==k)) else "instance association"))
        receipt(out/"oracle_tracks"/f"{case}.json",dict(O2=tracks2,O3=tracks3,relationships=edges,anchor=a3))
    out.mkdir(parents=True,exist_ok=True)
    for name,data in (("v34_track_audit",quality),("oracles",rows),("O4_instances",repair_rows),("failure_ledger",errors)):
        write_csv(out/f"{name}.csv",data)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","old","out"):
        parser.add_argument(name,type=Path)
    p=parser.parse_args()
    ladders(p.root,p.old,p.out,json.loads(PROTOCOL.read_text()))


if __name__=="__main__":
    main()
