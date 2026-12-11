"""Run the existing measured numbering actor on every V17 representation."""

from functools import lru_cache
from pathlib import Path
from time import perf_counter
import os

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v151 import load_stage
from .stage1_landmark_v163_reproduce import archived
from .stage1_landmark_v17 import TEST_DOMAIN
from .stage1_landmark_v17_data import FOLDS, V3, measured
from .stage1_model_a_v2_actor import H0, H2, H3, P2, V160, V161, V163, numbering


def fold_for(manifest, sid):
    return next((f for f in FOLDS if sid in manifest["splits"][f]["held"]), "final")


@lru_cache(maxsize=8)
def context(root, stage):
    rules = sealed(root/V161/"protocol.json")
    solver = sealed(root/V160/"protocol.json")
    fit = sealed(archived(root,stage)[0]/"fitting.json")
    h3 = (sealed(root/V163/"fitting"/f"{stage}.json") if stage in FOLDS
          else sealed(root/V163/"development.json")["historical"])
    return (load_stage(root,stage)[4],fit,rules,solver,h3["h3_active"],
            sealed(root/V163/"protocol.json")["h3_edge_penalty_nats"])


def input_actor(root,out,stage,arm,sid):
    if arm=="E1":
        src=root/V3/"pipeline"/arm/sid
        card=sealed(src/"actor.json")
        cloud=Path(card["reconstruction_dir"])
        checkpoint=card["model_b"]
    else:
        src=out/"semantic"/stage/arm/sid
        card=sealed(src/"actor.json")
        if card["stage"]!=stage or card["domain"]!=TEST_DOMAIN[arm]:
            raise ValueError("Semantic input differs from the sealed V17 schedule")
        cloud=Path(card["cloud"])
        checkpoint=card["checkpoint"]
    check(src/"prediction.npz",card["sha256"])
    return npz(src/"prediction.npz"),cloud,checkpoint


def infer(dest,sid,role,stage,pred,cloud,checkpoint,state,*,adaptation=None):
    if (dest/"actor.sha256").exists():
        card=sealed(dest/"actor.json")
        check(dest/"prediction.npz",card["sha256"])
        if (card["model_b"],card["adaptation"])!=(checkpoint,adaptation):
            raise ValueError("Previously sealed actor checkpoint or adaptation differs")
        return file_sha256(dest/"actor.json")
    started=perf_counter()
    raw,fused,mapping=measured(cloud)
    np.testing.assert_array_equal(pred["vertex_index"],np.arange(len(fused["xyz_mm"])))
    np.testing.assert_array_equal(pred["xyz_mm"],fused["xyz_mm"])
    np.testing.assert_array_equal(pred["raw_to_fused"],mapping)
    graph,decisions=numbering(pred,raw,mapping,*state,record_rejections=True)
    result=decisions["arms"][P2]["numbering"]
    level,relative,side,_=maps(pred,result)
    sha=emit(dest/"prediction.npz",**{**pred,"level":level,"relative":relative,"side":side})
    receipt(dest/"actor.json",{"anatomy":sid,"cohort":role,"stage":stage,
        "reconstruction_dir":str(cloud),"prediction_source_sha256":file_sha256(cloud/"actor.json"),
        "sha256":sha,"model_b":checkpoint,"adaptation":adaptation,
        "numbering":result,"baseline_numbering":graph["arms"][H0]["numbering"],
        "p2":decisions["p2"],"selected_id":decisions["arms"][P2]["id"],
        "inventory":decisions["candidates"],"h3_available":state[4],"edges":graph["edges"],
        "nodes":graph["nodes"],"anchors":graph["anchors"],"probabilities":graph["probabilities"],
        "graph_arms":{a:v for a,v in graph["arms"].items() if a in (H2,H3)},
        "invalid_graph_candidates":graph.get("invalid_graph_candidates",{}),
        "solvers":{a:v["solver"] for a,v in graph["constrained"].items()},
        "seconds":perf_counter()-started,"job":os.getenv("SLURM_JOB_ID")})
    print("Numbered",dest.parent.name,sid,len(level),flush=True)
    return file_sha256(dest/"actor.json")


def run(root,out,stage,shard="0",workers="1"):
    plan=sealed(out/"plan.json")
    fold=plan["splits"][stage]
    old=sealed(out/"fitting"/f"{stage}.json")
    hashes={}
    for sid in sorted(fold["held"])[int(shard)::int(workers)]:
        role=plan["cases"][sid]["cohort"]
        state=context(root,stage if role=="D28" else role)
        for arm in TEST_DOMAIN:
            model={"X2":"E2","X3":"E3","X4":"E4"}.get(arm,arm)
            pred,cloud,checkpoint=input_actor(root,out,stage,arm,sid)
            if checkpoint!=old["arms"][model]["checkpoint"]:
                raise ValueError("Inference checkpoint differs from the training seal")
            hashes.setdefault(sid,{})[arm]=infer(out/"pipeline"/arm/sid,sid,role,stage,
                                                   pred,cloud,checkpoint,state)
    receipt(out/"pipeline"/f"{stage}-{shard}-of-{workers}.json",hashes)


if __name__=="__main__":
    import sys
    root,out,*args=sys.argv[1:]
    run(Path(root),Path(out),*args)
