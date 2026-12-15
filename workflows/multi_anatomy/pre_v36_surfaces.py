"""Support local candidate questions with measured V34/V35 echo associations."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v34_counting import GAP
from .stage1_landmark_v92_evaluate import npz
from .stage1_model_c_v35_evaluate import measured_owner_truth, multiple_surface_owners, paired_surfaces
from .stage1_model_c_v35_score import acoustic_echoes


def old_route(work,case):
    d=work/"sonogym-v34/observations"/case
    s=d/"robot"
    card=s/"receipt.json"
    echo=d/"sweep_public_echoes.npz"
    if not (card.exists() and echo.exists()):
        return None
    v=sealed(card)
    check(s/"observations.npz",v["observations"])
    check(s/"supervision.npz",v["supervision"])
    check(echo,sealed(echo.with_suffix(".json"))["arrays"])
    return npz(s/"observations.npz"),npz(s/"supervision.npz"),npz(echo),file_sha256(card)


def new_routes(work,case):
    d=work/"sonogym-v35/dataset"/case
    for mode in ("direct","sweep"):
        parent=d/mode
        p=parent/"observations.json"
        if not p.is_file():
            continue
        card=sealed(p)
        if card["role"]=="fit":
            continue
        known=sealed(parent/"supervision.json")
        check(parent/"observations.npz",card["arrays"])
        check(parent/"supervision.npz",known["arrays"])
        if known["measurements"]!=card["arrays"]:
            raise ValueError("V35 visible-event supervision and observed sequence do not match")
        scan=npz(parent/"observations.npz")
        yield mode,(scan,npz(parent/"supervision.npz"),acoustic_echoes(scan),file_sha256(parent/"supervision.json"))


def observations(root,work,case,base):
    routes=list(new_routes(work,case))
    legacy=old_route(work,case)
    if legacy is not None:
        routes.append(("V34-robot",legacy))
    retained={}
    audit=[]
    for route,(scan,qualified,echo,signature) in routes:
        matched=multiple_surface_owners(base,echo)
        if not matched:
            continue
        owner=measured_owner_truth(root,case,base,matched)
        events, ordinal = qualified["event"],qualified["ordinal"]
        for code in sorted(set(ordinal[events==GAP].tolist())-{0}):
            at=np.flatnonzero((events==GAP)&(ordinal==code))
            if len(at)<2:
                continue
            track=dict(frames=at.tolist(),absolute_ordinal=int(code))
            claims,_=paired_surfaces(events,scan,[track],matched,owner)
            hi={k for k,v in claims.items() if v==6-code}
            lo={k for k,v in claims.items() if v==7-code}
            if not hi or (code!=1 and not lo):
                continue
            n=len(at)
            span=len(set(scan["lane"][at]))
            kind="absolute" if code==1 else "relative"
            # Collapse correlated group and frame claims to one physical event.
            # The longest witnessed repeat wins within the same event identity.
            obs=dict(kind=kind,label=f"surface-{code}",hi=sorted(hi),lo=sorted(lo),frames=n,
                     lanes=span,source=route,hash=signature)
            audit.append(dict(case=case,**obs))
            if code not in retained or (len(hi | lo),span,n) > (
                    len(retained[code]["hi"]+retained[code]["lo"]),retained[code]["lanes"],retained[code]["frames"]):
                retained[code]=obs
    return list(retained.values()),audit


def projection(base,z,observed):
    if not observed:
        return {}
    dist,near=cKDTree(z["xyz_mm"]).query(base["xyz_mm"])
    valid=(dist<=2)&(z["part"][near]==base["part"])&(z["side"][near]==base["side"])
    result={}
    for r in observed:
        endpoints=[]
        for groups in (r["hi"],r["lo"]):
            choices=[]
            for group in groups:
                use=base["membership"]==group
                ids=np.unique(near[use&valid])
                if len(ids)>=5 and np.sum(use&valid)>=.8*use.sum():
                    choices.append(ids)
            endpoints.append(choices)
        if endpoints[0] and (endpoints[1] or r["kind"]=="absolute"):
            result[r["label"]]=endpoints
    return result


def predict(level, projections):
    result={}
    for label,(hi,lo) in projections.items():
        votes=[]
        for group in (hi,lo):
            vals=[]
            for ids in group:
                distinct, count=np.unique(level[ids],return_counts=True)
                k=int(count.argmax())
                if distinct[k]>0 and count[k]>=.8*len(ids):
                    vals.append(int(distinct[k]))
            votes.append(set(vals))
        upper,lower=votes
        if len(upper)==1 and (len(lower)==1 or label=="surface-1"):
            h=next(iter(upper))
            result[label]=next(iter(lower))-h if lower else h
    return result
