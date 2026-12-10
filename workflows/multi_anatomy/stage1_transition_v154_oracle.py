"""Add anonymous local posterior transitions to the existing cluster search."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v138_graph import cohorts
from .stage1_landmark_v138_run import config, measured
from .stage1_landmark_v141 import ARM
from .stage1_landmark_v134a_rules import label_groups
from .stage1_landmark_v143 import compare
from .stage1_landmark_v150 import GAPS
from .stage1_landmark_v151 import STAGES, load_stage
from .stage1_landmark_v153 import AXIS, generate_arm, ideal_region, inputs
from .stage1_transition_v154_data import SPEC

V153 = "stage1-model-b-v15-3-20261209"
SCENARIOS = ("B1","B2")
ARMS = ("M0","M1","M2")


def annotations(out,sid):
    p=out/"annotations"/f"{sid}.json"
    card=sealed(p)
    check(p.with_suffix(".npz"),card["arrays_sha256"])
    return card,npz(p.with_suffix(".npz"))


def anonymize(data,scenario):
    if scenario=="B1":
        pairs=np.concatenate([data[f"geometry_{a}"] for a,_ in GAPS])
        types=np.repeat([0,1,1,1,1],[len(data[f"geometry_{a}"]) for a,_ in GAPS])
        provenance=[None]*len(types)
    else:
        i,j=np.nonzero(data["status"]==6)
        pairs=data["xyz"][i,j]
        types=(j!=0).astype(int)
        provenance=[[int(data[k][ix]) for k in ("frame","lane","station")] for ix in i]
    rows=[{"type":"lumbar" if label else "lumbosacral","pair_mm":pair,"frame_lane_station":origin}
          for label,pair,origin in zip(types,pairs,provenance,strict=True)]
    return sorted(rows,key=lambda r:(r["type"],tuple(r["pair_mm"].ravel()),r["frame_lane_station"] or []))


def seal_observations(root,out):
    _,_,cohort=cohorts(root)
    ids=sorted(s for h in cohort.values() for s in h)
    files={}
    for sid in ids:
        card,data=annotations(out,sid)
        for scenario in SCENARIOS:
            p=out/"observations"/scenario/f"{sid}.json"
            receipt(p,anonymize(data,scenario))
            files[f"{scenario}/{sid}"]=file_sha256(p)
    receipt(out/"observation_freeze.json",{"files":files,"protocol_sha256":file_sha256(out/"protocol.json"),
        "source_annotations":{s:file_sha256(out/"annotations"/f"{s}.json") for s in ids}})


def associate(observations,kind,scale):
    selected=[e for e in observations if e["type"]==kind]
    if not selected:
        return []
    pairs=np.array([e["pair_mm"] for e in selected],float)*AXIS
    unique,back=np.unique(pairs,axis=0,return_inverse=True)
    transformed=(unique/scale).reshape(len(unique),-1)
    groups=(fcluster(linkage(pdist(transformed,metric="chebyshev"),method="complete"),1.,criterion="distance")
            if len(unique)>1 else np.ones(len(unique),int))
    bundles=[]
    for group in np.unique(groups):
        local=unique[groups==group]
        source=[selected[i]["frame_lane_station"] for i in np.flatnonzero(groups[back]==group)
                if selected[i]["frame_lane_station"] is not None]
        bundles.append({"pairs":local,"provenance":source,"center":np.median(local.mean(axis=1),axis=0)})
    return sorted(bundles,key=lambda b:tuple(b["center"]))


def near_margin(points,lateral):
    return points[np.argmin(np.abs(points[:,1]-lateral))]


def offsets(root,out,stage):
    state=load_stage(root,stage)
    _,base,_,_,setup,_,_,_=state
    plan=sealed(out/"protocol.json")
    if set(setup["fit"])&set(setup["validation"]):
        raise ValueError("Anatomy overlap in fit and held sets")
    training={}
    extents=[]
    for sid in setup["fit"]:
        if not (out/"annotations"/f"{sid}.sha256").is_file():
            raise ValueError(f"Missing fitting anatomy {sid}")
        _,data=annotations(out,sid)
        n=Numbering(measured(base,sid,ARM),setup["prior"],*config())
        stamps=sealed(base/"graph"/sid/"evaluation.json")["fitting"]["counts"][ARM]
        region=ideal_region(root,sid)
        if region is not None:
            extents.append(region[1])
        values={}
        for upper,lower in GAPS[1:]:
            pairs=data[f"geometry_{upper}"]*AXIS
            if not len(pairs):
                continue
            for side,code in enumerate((upper,lower)):
                level=32-code
                for cid,r in n.by_id.items():
                    hist=stamps.get(str(cid),[0]*6)
                    if hist[level]<6 or hist[level]<.8*sum(hist):
                        continue
                    xyz=np.array(r["median"])
                    delta=xyz-near_margin(pairs[:,side],xyz[1])
                    delta[1]=abs(delta[1])
                    values.setdefault((side,r["part"]),[]).append(delta)
        for key,group in values.items():
            training.setdefault(key,[]).append((sid,np.median(group,axis=0)))
        n.clear()
    fitted={}
    for (side,part),rows in sorted(training.items()):
        if len(rows)<plan["minimum_fit_anatomies_per_family_side"]:
            continue
        x=np.array([v for _,v in rows])
        center=np.median(x,axis=0)
        scale=np.maximum(plan["fit_scale_floor_mm"],1.4826*np.median(abs(x-center),axis=0))
        fitted[f"{side}/{part}"]={"center":center,"scale":scale,"fit":[s for s,_ in rows]}
    receipt(out/"fit"/f"{stage}.json",{"ordinary":fitted,"lumbosacral_extent":np.median(extents,axis=0),
            "fit":setup["fit"],"validation":setup["validation"],"protocol_sha256":file_sha256(out/"protocol.json"),
            "fitting_annotation_sha256":{s:file_sha256(out/"annotations"/f"{s}.json") for s in setup["fit"]}})


def match_ordered(values):
    """Soft one-to-one assignment with unmatched observations kept in the denominator."""
    if not len(values):
        return 0.
    width=len(values[0])+1
    previous=[0.]*width
    for row in values:
        current=[0.]
        for j,v in enumerate(row,1):
            current.append(max(previous[j],current[-1],previous[j-1]+v))
        previous=current
    return previous[-1]


def scorer(numberer,bundles,profiles,maximum,radius,*,matrix_only=False):
    # Each cluster is evaluated against a local endpoint from the observed slice
    # closest in the measured lateral coordinate. Its family remains explicit.
    terms={}
    for index,b in enumerate(bundles):
        for side in (0,1):
            local=b["pairs"][:,side]
            for cid,r in numberer.by_id.items():
                fit=profiles.get(f"{side}/{r['part']}")
                if fit is None or r["point_count"]<4 or r["reliability"]<.12:
                    continue
                xyz=np.array(r["median"])
                delta=xyz-near_margin(local,xyz[1])
                delta[1]=abs(delta[1])
                residual=np.abs(delta-fit["center"])
                residual[0]+=radius
                scale=np.hypot(fit["scale"],np.array([r["spread_mm"]/4,0,0]))
                cost=float((residual/scale)@np.array([1.,.25,.25]))
                terms[index,side,cid]=(r["part"],cost,r["reliability"])

    @lru_cache(maxsize=None)
    def pair_cost(upper,lower):
        values=[]
        for j in range(len(bundles)):
            levels=[]
            for side,group in ((0,upper),(1,lower)):
                families={}
                for cid in group:
                    if term:=terms.get((j,side,cid)):
                        family,cost,weight=term
                        total,mass=families.get(family,(0.,0.))
                        families[family]=(total+cost*weight,mass+weight)
                levels.append([total/mass for total,mass in families.values()])
            values.append(max(0.,1-(sum(levels[0])/len(levels[0])+sum(levels[1])/len(levels[1]))/5.)
                          if levels[0] and levels[1] else 0.)
        return tuple(values)

    def matrix(slots):
        return [pair_cost(right,left) for (a,left),(b,right) in zip(slots,slots[1:]) if b-a==1]

    @lru_cache(maxsize=None)
    def score(slots):
        return maximum*match_ordered(matrix(slots))/len(bundles) if bundles else 0.

    return matrix if matrix_only else score


def grouping_choice(n,pool,current,additions,evidence):
    """Compare grouping on identical measured support with the caudal group fixed."""
    if current is None:
        return None,None
    base=pool[current]

    def groups(h):
        return label_groups(h["labels"])

    def score(h):
        by_level=groups(h)
        return evidence(tuple((by_level[0][0]-level,ids) for level,ids in by_level))

    base_score=score(base)
    eligible=[]
    for i,h in enumerate(additions,len(pool)):
        if (h["anchor_index"]!=base["anchor_index"] or h["labels"].keys()!=base["labels"].keys() or
                h["completed"].keys()!=base["completed"].keys() or groups(h)[0]!=groups(base)[0]):
            continue
        agreement=compare(n,base,h,[])
        if agreement["shift"] or agreement["dominant_fraction"]<.80:
            continue
        value=score(h)
        if value>base_score+1e-9:
            eligible.append((value,i))
    if not eligible:
        return None,None
    value,i=max(eligible,key=lambda p:(p[0],-p[1]))
    return i,value-base_score


def measured_l5(groups,extent):
    if not groups:
        return None
    # Treat separated modes as ambiguous. The local pair inventory is still retained.
    if len(groups)>1:
        return None
    return groups[0]["center"],np.asarray(extent)


def perturb(observations,name):
    if name in ("duplicate","drop alternate"):
        return (observations+observations if name=="duplicate" else
                [e for i,e in enumerate(observations) if e["type"]!="lumbar" or i%2==0])
    if name in ("ambiguous","spurious"):
        lumbar=[e for e in observations if e["type"]=="lumbar"]
        dx=8 if name=="ambiguous" else 18
        return observations+[{**e,"pair_mm":np.array(e["pair_mm"])+np.array([-dx,0,0])}
                             for e in lumbar[:1]]
    side,amount,_=name.split()
    vector=np.array([-float(amount),0,0]) if side=="cranial" else np.array([0,float(amount),0])
    return [{**e,"pair_mm":np.array(e["pair_mm"])+vector} if e["type"]=="lumbar" else e for e in observations]


def actors(root,out,stage,sensitivity=False):
    state=load_stage(root,stage)
    _,_,_,_,setup,ctx,_,freeze=state
    plan=sealed(out/"protocol.json")
    if plan!=read_json(SPEC):
        raise ValueError("Protocol changed after sealing")
    jobs=sealed(root/V153/"protocol.json")
    fitted=sealed(out/"fit"/f"{stage}.json")
    check(out/"protocol.json",fitted["protocol_sha256"])
    obs=sealed(out/"observation_freeze.json")
    check(out/"protocol.json",obs["protocol_sha256"])
    scale=np.array(plan["association_scale_mm"],float)
    hashes={}
    dst=out/"actors"/("sensitivity" if sensitivity else "study")/stage
    for sid in setup["validation"]:
        n,pool,b0,anchors,_=inputs(root,sid,state)
        result={}
        obs_rows={}
        for scenario in (("B1",) if sensitivity else SCENARIOS):
            p=out/"observations"/scenario/f"{sid}.json"
            check(p,obs["files"][f"{scenario}/{sid}"])
            observed=sealed(p)
            l5=(ideal_region(root,sid) if scenario=="B1" else
                measured_l5(associate(observed,"lumbosacral",scale),fitted["lumbosacral_extent"]))
            bundles=associate(observed,"lumbar",scale)
            obs_rows[scenario]={"ordinary_bundles":bundles,"lumbosacral":l5}
            if sensitivity:
                for name in plan["sensitivity"]:
                    changed=associate(perturb(observed,name),"lumbar",scale)
                    score=scorer(n,changed,fitted["ordinary"],plan["ordinary_bonus_cap"],plan["generation_radius_mm"])
                    result[name]=generate_arm(n,pool,b0,anchors,setup,jobs,ctx["offsets"],"G2",l5,None,transition_score=score)
            else:
                if scenario=="B1":
                    m0=generate_arm(n,pool,b0,anchors,setup,jobs,ctx["offsets"],"G2-control",None,None)
                result[f"{scenario}/M0"]={**m0,"choices":dict(m0["choices"])}
                result[f"{scenario}/M1"]=generate_arm(n,pool,b0,anchors,setup,jobs,ctx["offsets"],"G2",l5,None)
                score=scorer(n,bundles,fitted["ordinary"],plan["ordinary_bonus_cap"],plan["generation_radius_mm"])
                result[f"{scenario}/M2"]=generate_arm(n,pool,b0,anchors,setup,jobs,ctx["offsets"],"G2",l5,None,transition_score=score)
                for arm in ARMS:
                    candidate_set=result[f"{scenario}/{arm}"]
                    candidate,gain=grouping_choice(n,pool,b0["selected"],candidate_set["additions"],score)
                    candidate_set["choices"]["grouping"]=candidate
                    candidate_set["grouping_gain"]=gain
        p=dst/f"{sid}.json"
        receipt(p,{"source_sha256":freeze["actors"][sid],"results":result,"observations":obs_rows})
        hashes[sid]=file_sha256(p)
        n.clear()
        print(stage,sid,"sealed",flush=True)
    receipt(dst/"seal.json",{"anatomies":hashes,"protocol_sha256":file_sha256(out/"protocol.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("observe","fit","actor","sensitivity"))
    p.add_argument("--stage",choices=STAGES)
    args=p.parse_args()
    if args.action=="observe":
        seal_observations(args.root,args.out)
    elif args.action=="fit":
        offsets(args.root,args.out,args.stage)
    else:
        actors(args.root,args.out,args.stage,args.action=="sensitivity")
