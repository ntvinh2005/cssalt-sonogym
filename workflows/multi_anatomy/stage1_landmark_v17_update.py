"""Audit the archived s0058 additive observation update with an unchanged V17 checkpoint."""

from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v11_model import JointAnatomicalModel
from .stage1_landmark_v12_train import prediction
from .stage1_landmark_v17 import decoder
from .stage1_landmark_v17_actor import context,fold_for,infer
from .stage1_landmark_v17_data import V3,measured


def changed(before,after,truth,known):
    base=known&(before==truth)
    revised=known&(after==truth)
    return {"changed":int((before!=after).sum()),"previously_correct":int(base.sum()),
            "gained":int((revised&~base).sum()),"damaged":int((base&~revised).sum())}


def pair_transitions(before,after,truth):
    """Count same-instance and cross-instance corrections on shared assigned support."""
    at=(before>=0)&(after>=0)&(truth>=0)
    a,b,t=before[at],after[at],truth[at]
    def pairs(*columns):
        _,sizes=np.unique(np.column_stack(columns),axis=0,return_counts=True)
        return int(np.sum(sizes*(sizes-1)//2))

    both_same=pairs(a,b,t)
    both_wrong=pairs(a,b)-both_same
    return {"qualified_shared_clustered_vertices":int(at.sum()),
            "same_instance_pairs_rejoined":pairs(b,t)-both_same,
            "same_instance_pairs_fragmented":pairs(a,t)-both_same,
            "cross_instance_pairs_separated":pairs(a)-pairs(a,t)-both_wrong,
            "cross_instance_pairs_merged":pairs(b)-pairs(b,t)-both_wrong}


def center_transitions(before,after,truth):
    """Compare dominant clusters against the same original reference samples."""
    n=len(truth)
    rows=[]
    for ref in np.unique(truth[truth>=0]):
        at=np.flatnonzero(truth==ref)
        if len(at)<6:
            continue
        target=np.median(before["xyz_mm"][at],axis=0)
        distances=[]
        for result in (before,after):
            size=np.bincount(result["membership"][at][result["membership"][at]>=0])
            if not len(size):
                break
            chosen=result["membership"]==int(size.argmax())
            qualified=chosen[:n]&(truth>=0)
            if size.max()<.5*len(at) or size.max()<.85*qualified.sum():
                break
            distances.append(float(np.linalg.norm(np.median(result["xyz_mm"][chosen],axis=0)-target)))
        if len(distances)==2:
            rows.append({"reference_identity_code":int(ref),"before_mm":distances[0],"after_mm":distances[1]})
    return rows


def run(root,out):
    sid="s0058"
    manifest=sealed(out/"plan.json")
    stage=fold_for(manifest,sid)
    fit=sealed(out/"fitting"/f"{stage}.json")
    expected=fit["selected"]
    cloud=root/V3/"reconstruction"/"A4"/sid
    baseline=root/V3/"pipeline"
    raw,fused,mapping=measured(cloud)
    geometry={"xyz":fused["xyz_mm"],"vertex_index":np.arange(len(fused["xyz_mm"]))}
    results={}
    for arm,before_path in (
        ("archived",baseline/"E0"/sid),
        ("E2",out/"pipeline"/"E2"/sid),
        (expected,out/"pipeline"/{"E3":"X3","E4":"X4"}[expected]/sid),
    ):
        if arm=="archived":
            revised=baseline/"E4"/sid
        else:
            ckpt=out/"fits"/stage/arm/"checkpoint.pt"
            digest=fit["arms"][arm]["checkpoint"]
            check(ckpt,digest)
            model=JointAnatomicalModel().eval()
            model.load_state_dict(torch.load(ckpt,weights_only=True,map_location="cpu"))
            data=prediction(geometry,decoder(root),model,torch.device("cpu"))
            data["raw_to_fused"]=mapping
            revised=out/"observation_update"/arm
            infer(revised,sid,"D28",stage,data,cloud,digest,context(root,stage))
        b,a=[sealed(p/"actor.json") for p in (before_path,revised)]
        check(before_path/"prediction.npz",b["sha256"])
        check(revised/"prediction.npz",a["sha256"])
        p,q=[npz(p/"prediction.npz") for p in (before_path,revised)]
        n=len(p["xyz_mm"])
        np.testing.assert_array_equal(p["xyz_mm"],q["xyz_mm"][:n])
        np.testing.assert_array_equal(p["vertex_index"],q["vertex_index"][:n])
        if a["model_b"]!=b["model_b"]:
            raise ValueError("Observation update changed Model B rather than just observations")
        path=root/V3/"evaluation"/f"{sid}.npz"
        check(path,sealed(path.with_suffix(".json"))["reference_sha256"])
        ref=npz(path)
        total=np.isin(ref["E0_reference_part"],(0,1,2))&(ref["E0_reference_level"]>0)
        part,owner,side=(ref[f"E0_reference_{kind}"] for kind in ("part","level","side"))
        truth=np.where(total&(side>=0),32*owner.astype(np.int32)+4*part+side,-1)
        before,after=b["numbering"]["anchor"],a["numbering"]["anchor"]
        old=p["membership"]; new=q["membership"][:n]
        overlap=set(zip(old[(old>=0)&(new>=0)],new[(old>=0)&(new>=0)]))
        before_sizes={i:len({j for k,j in overlap if i==k}) for i in np.unique(old[old>=0])}
        after_sizes={j:len({i for i,k in overlap if j==k}) for j in np.unique(new[new>=0])}
        results[arm]={"points_added":len(q["xyz_mm"])-n,"original":n,"checkpoint":a["model_b"],
             "semantic":changed(p["semantic"],q["semantic"][:n],ref["E0_reference_part"],ref["E0_reference_part"]>=0),
             "numbering":changed(p["level"],q["level"][:n],ref["E0_reference_level"],total),
             "embedding_median_delta":float(np.median(np.linalg.norm(p["embedding"]-q["embedding"][:n],axis=1))),
             "qualified_pair_changes":pair_transitions(old,new,truth),
             "qualified_center_changes":center_transitions(p,q,truth),
             "splits_on_original_points":sum(v>1 for v in before_sizes.values()),
             "merges_on_original_points":sum(v>1 for v in after_sizes.values()),
             "anchor_displacement_mm":float(np.linalg.norm(np.asarray(before["anchor_xyz"])-
                   after["anchor_xyz"])) if before["valid"] and after["valid"] else None,
             "edges":[len(b["edges"]),len(a["edges"])],"candidates":[len(b["inventory"]),len(a["inventory"])],
             "selected_ids":[b["selected_id"],a["selected_id"]],
             "actor_sha256":[file_sha256(before_path/"actor.json"),file_sha256(revised/"actor.json")]}
    receipt(out/"observation_update"/"s0058.json",results)


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    root,out=sys.argv[1:]
    run(Path(root),Path(out))
