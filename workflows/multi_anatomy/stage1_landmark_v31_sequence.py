"""Bounded measured-sweep evidence for absolute candidate alignment."""

from collections import defaultdict

import numpy as np


def sequence_observations(obs,raw,member,mapping,nodes,anchors,landmark,spacing,cfg):
    frame=obs["frame_ids"]
    lane=obs["frame_lane"]
    origin=obs["pose_origin"]
    segment=obs["segment"]
    axial=-origin[:,0]
    by_frame=np.searchsorted(frame,raw["frame"])
    usable=member[mapping]>=0
    rows=np.unique(np.column_stack((by_frame[usable],member[mapping[usable]],mapping[usable])),axis=0)
    mm={i:r["s_common"] for i,r in nodes.items()}
    sacral_frames={}
    for k,a in enumerate(anchors):
        hits=np.isin(mapping,a.get("vertices",[]))
        if a["valid"] and hits.any():
            sacral_frames[k]=np.unique(by_frame[hits])
    support=defaultdict(dict)
    for f,n in rows[:,:2]:
        r=support[int(segment[f])]
        n=int(n)
        if n in mm:
            r.setdefault(n,set()).add(int(f))
    # Diagnose access independently of the actual Model C lineage/decision.
    receipts=[]
    for seg,relations in support.items():
        ix=np.flatnonzero(segment==seg)
        if len(ix)<12:
            continue
        diff=np.diff(axial[ix])
        direction=np.sign(np.median(diff[abs(diff)>.05])) if (abs(diff)>.05).any() else 0
        turn=(diff*direction<-.6).sum()
        positions={i:float(np.median(list(fs))) for i,fs in relations.items() if len(fs)>=3}
        receipts.append({"segment":seg,"lane":int(lane[ix[0]]),"frames":len(ix),"range_mm":float(np.ptp(axial[ix])),
                         "cranial_direction":int(direction),"reversals":int(turn),
                         "node_count":len(positions),"positions":positions,
                         "sacrum_frame_count":{k:int(np.isin(fs,ix).sum()) for k,fs in sacral_frames.items()}})
    options=[]
    if landmark.get("ambiguous",True):
        return receipts,options
    for h in landmark.get("hypotheses",[])[:3]:
        seeds=set(h["members"])
        anchor=h["sacrum"]
        if anchor is None:
            continue
        for r in receipts:
            if r["cranial_direction"]==0 or r["range_mm"]<spacing or r["reversals"]>2:
                continue
            if r["sacrum_frame_count"].get(anchor,0)<3:
                continue
            local=r["positions"]
            anchor_frames=sacral_frames[anchor]
            anchor_frames=anchor_frames[segment[anchor_frames]==r["segment"]]
            for start in sorted(local.keys()&seeds):
                # Broad Sacrum support may extend into the L5 part of the sweep.
                # At least one actual anchor observation must occur on its caudal side.
                if not np.any((local[start]-anchor_frames)*r["cranial_direction"]>=0):
                    continue
                chain=[i for i,t in local.items() if (t-local[start])*r["cranial_direction"]>=0]
                chain.sort(key=lambda i:((local[i]-local[start])*r["cranial_direction"],i))
                # A state can skip an unobserved level, but only a measured cranial gap
                # can advance it. Other frames are repeats and cannot vote again.
                dp={(start,5):(0.,[(start,5)])}
                for j in chain:
                    if j==start:
                        continue
                    additions={}
                    for (i,level),(score,path) in dp.items():
                        gap=(mm[j]-mm[i])/spacing
                        step=int(np.rint(gap))
                        if not (0.65<=gap<=2.45 and .65<=gap/max(1,step)<=1.45 and 0<step<level):
                            continue
                        if abs(local[j]-local[i])>r["frames"]*.5:
                            continue
                        k=(j,level-step)
                        val=score+1.-abs(gap-step)-.25*(step-1)
                        if k not in additions or additions[k][0]<val:
                            additions[k]=(val,[*path,k])
                    dp.update(additions)
                score,path=max(dp.values(),key=lambda x:x[0])
                if len(path)>=cfg["min_sweep_steps"]:
                    options.append({"lane":r["lane"],"segment":r["segment"],"nodes":path,
                                    "anchor":anchor,"mode":h["mode"],"measured_score":score})
    return receipts,sorted(options,key=lambda x:-x["measured_score"])[:4]


def scores(candidates,paths):
    result={}
    for c in candidates:
        z={int(i):l for i,l in c["completed"].items()}
        tests=[]
        for r in paths:
            # Require the same complete tracked support from a compared candidate.
            if all(i in z for i,_ in r["nodes"]):
                tests.append(np.mean([z[i]==l for i,l in r["nodes"]]))
        result[c["identity"]]=max(tests,default=None)
    return result
