"""Measured local-frame alternatives and the exact official R2/G0 transfer."""

from collections import Counter

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v13_rules import descriptors, sacral_support
from .stage1_landmark_v138_run import archived_actor
from .stage1_landmark_v17_data import measured, paths
from .stage1_landmark_v29_data import PROTOCOL as V29
from .stage1_landmark_v29_geometry import AXIS, fit_frame, side_labels
from .stage1_landmark_v30 import fill_only, supported_fallback, PROTOCOL as V30
from .stage1_landmark_v30_evaluate import official_routes
from .stage1_landmark_v92_evaluate import npz


def old_official(root,v17,plan,fold,sid):
    cohort=plan["cases"][sid]["cohort"]
    path,cached=official_routes(root,cohort)[sid]
    if cached is None:
        d=root/"stage1-model-b-v13-4b-20261208"/"input"/sid
        check(d/"R2.npz",sealed(d/"source.json")["actors"]["R2"])
        cached=npz(d/"R2.npz")
    frozen=archived_actor(path.parent.parent,sid)["R2"]["rules"]["E0"]
    level,relative,side,_=maps(cached,frozen)
    cloud=paths(root,v17,fold,sid,"D0")
    raw,fused,mapping=measured(cloud)
    np.testing.assert_array_equal(fused["xyz_mm"],cached["xyz_mm"])
    np.testing.assert_array_equal(cached["vertex_index"],np.arange(len(fused["xyz_mm"])))
    from .stage1_landmark_v138_run import config
    x=fused["xyz_mm"]*AXIS
    visits={"map":mapping,"lane":raw["lane"],"frame":raw["frame"]}
    geom=sacral_support(x,cached["probability"],config()[1])
    rows=descriptors(x,cached["semantic"],cached["probability"],cached["membership"],visits,geom,config()[1])
    return {**cached,"level":level,"relative":relative,"side":side,"raw_to_fused":mapping},raw,rows,[geom],frozen,file_sha256(path)


def frame_controls(pred,raw,rows,anchors,prior):
    """Leave-lane-out witnesses are sensitivity analyses rather than independent votes."""
    cfg=read_json(V29)["frame"]
    rules=read_json(V30)["fallback"]
    xyz=pred["xyz_mm"]
    part=pred["semantic"]
    member=pred["membership"]
    old=np.where(part==2,2,pred["side"])
    offsets=prior["bilateral_center_offsets"]
    f=fit_frame(xyz,rows,anchors,cfg,bilateral=True,depth_offsets=offsets)
    local,unc=f.project(xyz)
    distance=np.min(abs(local[:,0,None]-f.support),axis=1) if len(f.support) else np.full(len(xyz),np.inf)
    geo=side_labels(part,local,unc)
    labels={"original":old,"S0":geo,"S1":fill_only(part,geo,old),
            "S2":supported_fallback(part,geo,old,local,distance,member,rules)}
    hypotheses=[]
    mapping=pred["raw_to_fused"]
    for lane,_ in Counter(map(int,raw["lane"])).most_common(2):
        kept=raw["lane"]!=lane
        observed=np.zeros(len(xyz),bool)
        observed[mapping[kept]]=True
        rows2=[]
        for r in rows:
            ix=np.asarray(r["vertices"],int)
            new=ix[observed[ix]]
            if len(new)<.65*len(ix) or not len(new):
                continue
            lanes=[j for j in r["lanes"] if j!=lane]
            rows2.append({**r,"vertices":new,"point_count":len(new),"lanes":lanes})
        anchors2=[{**a,"vertices":np.asarray(a.get("vertices",[]),int)[observed[np.asarray(a.get("vertices",[]),int)]]}
                  for a in anchors]
        f2=fit_frame(xyz,rows2,anchors2,cfg,bilateral=True,depth_offsets=offsets)
        p,u=f2.project(xyz)
        hypotheses.append((int(lane),side_labels(part,p,u),f2.describe([p[:,0].min(),p[:,0].max()])))
    consensus=geo.copy()
    if len(hypotheses)==2:
        x,y=hypotheses[0][1],hypotheses[1][1]
        resolves=(geo<0)&np.isin(x,(0,1))&(x==y)&(distance<=30.)&(
                    np.sign(local[:,1])==np.where(x==1,1,-1))
        consensus[resolves]=x[resolves]
    labels["consensus"]=consensus
    return labels,{"full":f.describe([local[:,0].min(),local[:,0].max()]),
                   "alternatives":[{"excluded_lane":j,"frame":f2} for j,_,f2 in hypotheses]},local,unc
