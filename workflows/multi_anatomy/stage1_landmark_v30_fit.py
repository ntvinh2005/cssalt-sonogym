"""Transfer the V29 bilateral correction using eligible archived geometry only."""

from collections import defaultdict

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v17_data import measured, paths
from .stage1_landmark_v26 import targets
from .stage1_landmark_v29_data import PROTOCOL
from .stage1_landmark_v29_geometry import fit_frame
from .stage1_landmark_v81_data import receipt


def fit_legacy_offsets(root,out,v17,plan,fold):
    spec=plan["splits"][fold]
    assert not set(spec["fit"]) & set(spec["inner"]+spec["held"])
    cfg=read_json(PROTOCOL)["frame"]
    fitted=defaultdict(list)
    lineage=[]
    for sid in spec["fit"]:
        cloud=paths(root,v17,fold,sid,"D0")
        t,stamp=targets(v17,fold,sid,"D0",cloud)
        raw,fused,mapping=measured(cloud)
        xyz=fused["xyz_mm"]
        np.testing.assert_array_equal(t["vertex_index"],np.arange(len(xyz)))
        p,l,s=t["part"],t["owner"],t["side"]
        rows=[]
        points={}
        for level in range(1,6):
            for part in range(3):
                for side in ((2,) if part==2 else (0,1)):
                    ii=np.flatnonzero((l==level)&(p==part)&((part==2)|(s==side)))
                    if len(ii)>=8:
                        points[level,part,side]=ii
                        if part==2:
                            rows.append({"part":2,"vertices":ii,"point_count":len(ii),"confidence":[1.,1.,1.],
                                         "lanes":np.unique(raw["lane"][np.isin(mapping,ii)])})
        # Use the same local observation frame convention as the V29 prior.
        f=fit_frame(xyz,rows,[],cfg)
        local,_=f.project(xyz)
        centers={k:np.median(local[ix],axis=0) for k,ix in points.items()}
        for part in (0,1):
            pairs=[]
            for level in range(1,6):
                keys=[(level,part,0),(level,part,1),(level,2,2)]
                if all(k in centers for k in keys):
                    a,b,sp=(centers[k] for k in keys)
                    pairs.append(((a+b)/2-sp)[[0,2]])
            if pairs:
                fitted[part].append(np.median(pairs,axis=0))
        lineage.append({"sid":sid,"cloud":str(cloud),"target_sha256":stamp["sha256"],
                        "cloud_sha256":stamp["cloud_receipt"],
                        "inherited_model_a":plan["cases"][sid]["baseline_checkpoint"],
                        "inherited_A_fit":plan["cases"][sid]["baseline_fit"]})
    receipt(out/"e0_offsets"/f"{fold}.json",{"route":fold,
        "bilateral_center_offsets":{str(k):np.median(v,axis=0) for k,v in fitted.items()},
        "part_support":{k:len(v) for k,v in fitted.items()},"fitting":lineage,"inner":spec["inner"],
        "held":spec["held"],"source_plan":file_sha256(v17/"plan.json"),
        "frame_rule":file_sha256(PROTOCOL)})
