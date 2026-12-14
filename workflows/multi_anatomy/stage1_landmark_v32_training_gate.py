"""Qualification funnel for a possible new Model B hard-example training run."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from run_stage1_confirmation import read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v19_evaluate import write_csv
from .stage1_landmark_v17_data import FOLDS,paths
from .stage1_landmark_v26 import PROTOCOL as V26,targets,upstream
from .stage1_landmark_v26_train import targeted_pairs
from .stage1_landmark_v31_actor import predict_model
from .stage1_landmark_v31_data import load
from .stage1_landmark_v9_model import supervision
from .stage1_landmark_v11_data import V9
from .stage1_landmark_v32 import PROTOCOL
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz


def fitting_case(root,out,v17,plan,fold,sid,cfg):
    if sid not in plan["splits"][fold]["fit"]:
        raise ValueError("Hard-example selection is restricted to the fitting partition")
    old=out.parent/"sonogym-v31"
    measured,obs=load(old,"fit",fold,sid)
    cloud=paths(root,v17,fold,sid,"D1")
    t,seal=targets(v17,fold,sid,"D1",cloud)
    f=out.parent/"sonogym-v26"/"quality"/fold/"D1"/f"{sid}.npz"
    qc=sealed(f.with_suffix(".json"))
    check(f,qc["sha256"])
    if qc["target"]!=seal["sha256"] or qc["cloud"]!=obs["cloud_seal"]:
        raise ValueError("Training quality provenance differs")
    quality=npz(f)
    xyz=measured["xyz"]
    np.testing.assert_array_equal(t["vertex_index"],measured["vertex_index"])
    np.testing.assert_array_equal(t["vertex_index"],quality["vertex_index"])
    p,e,h=predict_model(old,fold,"B0",12,measured)
    top=np.argsort(-p,axis=1,kind="stable")[:,:2]
    tp_sap=(top<2).all(1)&(np.abs(p[:,0]-p[:,1])<=.18)
    sacrum=p[:,3]>=.85
    candidate=tp_sap|sacrum
    part,owner,instances=t["part"],t["owner"],t["truth"]
    context=part==3
    near_lumbar=np.zeros(len(part),bool)
    if context.any() and np.isin(part,(0,1,2)).any():
        near_lumbar[context]=cKDTree(xyz[np.isin(part,(0,1,2))]).query(xyz[context])[0]<=15.
    hard=((part<2)&(part>=0)&tp_sap)|((part>=0)&(part<3)&sacrum)|(context&near_lumbar&(p[:,:3].sum(1)>=.08))
    before=hard&(part>=0)
    after_rays=before&quality["hard"]
    views=after_rays&(measured["lanes"]>=2)
    trust=views&(measured["correspondence_rms_mm"]<=1.2)
    supervised=quality["hard"]&(measured["lanes"]>=2)&(measured["correspondence_rms_mm"]<=1.2)
    inst_cfg=read_json(V9)
    pairs0=supervision(xyz,instances,part,inst_cfg["hard_negative_distance_mm"],cfg["seed"])
    _,pairs=targeted_pairs(xyz,owner,instances,pairs0,supervised,e,{**read_json(V26),"joint_extra_pair_cap_per_class":24})
    return {"case":sid,"fold":fold,"candidate_unlabeled":int(candidate.sum()),
            "excluded_ambiguous_reference":int((candidate&(part<0)).sum()),"labeled_hard":int(before.sum()),
            "excluded_ray_quality":int((before&~after_rays).sum()),"excluded_view_support":int((after_rays&~views).sum()),
            "excluded_uncertainty":int((views&~trust).sum()),"hard_unique_points":int(trust.sum()),
            "hard_unique_instances":len(np.unique(instances[trust&(instances>=0)])),
            "checkpoint":h,"targets":seal["sha256"],"observation":obs["arrays"],"pair_receipt":str(pairs)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    p.add_argument("action",choices=("fold","summary"));p.add_argument("--shard",type=int,default=0)
    a=p.parse_args();v17,plan=upstream(a.root);cfg=read_json(PROTOCOL)
    dest=a.out/"training-gate";dest.mkdir(exist_ok=True)
    if a.action=="fold":
        torch.set_num_threads(1)
        f=FOLDS[a.shard]
        rows=[fitting_case(a.root,a.out,v17,plan,f,s,cfg) for s in plan["splits"][f]["fit"]]
        receipt(dest/f"{f}.json",{"rows":rows})
        return
    rows=[r for f in FOLDS for r in sealed(dest/f"{f}.json")["rows"]]
    fit={f:sum(r["fold"]==f and r["hard_unique_points"]>=cfg["minimum_unique_hard_points_per_anatomy"] and
               r["hard_unique_instances"]>=cfg["minimum_distinct_hard_instances_per_anatomy"] for r in rows) for f in FOLDS}
    advance=all(n>=cfg["minimum_qualified_hard_anatomies_per_fold"] for n in fit.values())
    receipt(dest/"decision.json",{"qualified_by_fold":fit,"eligible":advance,
           "minimum_per_fold":cfg["minimum_qualified_hard_anatomies_per_fold"],
           "min_points_per_anatomy":cfg["minimum_unique_hard_points_per_anatomy"],
           "min_instances_per_anatomy":cfg["minimum_distinct_hard_instances_per_anatomy"]})
    write_csv(dest/"funnel.csv",rows)
    print("Model B training gate",advance,fit,flush=True)


if __name__=="__main__":
    main()
