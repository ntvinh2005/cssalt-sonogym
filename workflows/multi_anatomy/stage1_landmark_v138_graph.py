"""Apply the sealed V12 R2 graph to the exact measured JH actors."""

import argparse
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import emit, json_value, receipt
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v9_evaluate import challenge_pairs
from .stage1_landmark_v10_evaluate import changes, evaluate
from .stage1_landmark_v11_evaluate import semantic_score
from .stage1_landmark_v111_run import merge_types, read_prediction, score_other
from .stage1_landmark_v112_graph import FEATURES, build_graph, predict
from .stage1_landmark_v112_run import PROTOCOL, refined, source_freeze
from .stage1_landmark_v12_train import V9, centered, geometry as inputs, load_joint
from .stage1_landmark_v13_data import source, reference_data
from .stage1_landmark_v131_run import case_context, qualified_anchor
from .stage1_landmark_v134a_evaluate import export_mask, perfect_mask
from .stage1_landmark_v134b_data import FIELDS, development, historical
from .stage1_landmark_v134b_priors import geometry, level_counts, qualified_owners
from .stage1_landmark_v134b_run import config
from .stage1_landmark_v92_evaluate import npz


ARM = "JH-R2"
DIAGNOSTIC = ("s1029","s1373","s0720","s1379","s0703","s1123","s1391","s1372","s1233")


def cohorts(root):
    archive=root/"stage1-model-b-v13-4b-20261208"
    inv=sealed(archive/"inventory.json")
    groups=inv["groups"]
    return archive,inv,{"D28":groups["D16"]+groups["D12-Graph"],
                         "calibration":groups["calibration"],"retrospective":groups["retrospective"]}


def items(root, archive, role, ids):
    if role == "D28":
        yield from (item for item,_ in development(root,archive,ids))
    else:
        yield from (item for item in historical(root,archive,role) if item[0] in ids)


def transfer(jh, embedding, head, cfg):
    graph = build_graph({**jh,"embedding":embedding},cfg["graph"])
    affinity = predict(graph,head)
    updated, actions = refined(jh,graph,affinity,cfg["partition"],True)
    for key in ("xyz_mm","vertex_index","probability","decoder_eligible"):
        np.testing.assert_array_equal(updated[key],jh[key])
    for part in (3,4):
        np.testing.assert_array_equal(updated["semantic"]==part,jh["semantic"]==part)
    if np.any((updated["membership"]>=0)&~jh["decoder_eligible"]):
        raise ValueError("Refinement changed protected foreground")
    return updated, actions, graph, affinity


def stats(graph, p):
    cols=("embedding_distance","mean_cluster_embedding_residual")
    values={"edges":len(p),"affinity":p}
    for name in cols:
        values[name]=graph["features"][:,FEATURES.index(name)]
    values["affinity_ge_0_5"]=float(np.mean(p>=.5)) if len(p) else None
    for k,v in values.items():
        if isinstance(v,np.ndarray):
            values[k]=np.quantile(v,[.1,.5,.9]).tolist() if len(v) else []
    return values


def graph_shard(root,out,index,shards):
    torch.set_num_threads(1)
    archive,_,groups=cohorts(root)
    data, previous, v12=source(root)
    lock=sealed(v12/"selection.json")
    if not lock["target_views_used"]:
        raise ValueError("R2 requires the targeted hard affinity head")
    check(v12/"Graph-Hard.json",lock["Graph-Hard_sha256"])
    check(v12/"roles.json",lock["roles_sha256"])
    cfg=read_json(PROTOCOL)
    for name,digest in lock["actor_code_sha256"].items():
        check(Path(name),digest)
    path=v12/"heads/hard.npz"
    check(path,lock["trained_heads"]["hard"])
    head=npz(path)
    cp=v12/"joint/JH/checkpoints/J1/checkpoint.pt"
    check(cp,lock["checkpoints"]["JH"])
    cpu=torch.device("cpu")
    model=load_joint(cp,cpu)
    geom=read_json(V9)
    ids=list(chain.from_iterable(groups.values()))[index::shards]
    receipt(out/f"graph-{index}.json",{"anatomies":ids,"model_sha256":lock["checkpoints"]["JH"],
                                     "affinity_sha256":lock["trained_heads"]["hard"],
                                     "partition":cfg["partition"],"graph":cfg["graph"],
                                     "config_sha256":file_sha256(PROTOCOL),
                                     "inventory_sha256":file_sha256(archive/"inventory.json")})
    for role, allowed in groups.items():
        selected=set(ids)&set(allowed)
        if not selected:
            continue
        for item in items(root,archive,role,selected):
            sid,_,scene,actors,args=item
            dest=out/"graph"/sid
            if (dest/"actor.sha256").exists():
                card=sealed(dest/"actor.json")
                check(dest/"prediction.npz",card["prediction_sha256"])
                continue
            jh=actors["JH"]
            xyz=scene["xyz"]
            with torch.inference_mode():
                logits,emb=model(inputs(xyz,cpu),torch.from_numpy(centered(xyz,geom)).to(cpu))
            emb=emb.numpy()
            diff=float(np.max(np.abs(logits.softmax(1).numpy()-jh["probability"])))
            if diff>2e-6:
                raise ValueError(f"Frozen JH checkpoint probability mismatch {sid} {diff}")
            updated, actions, graph, affinity=transfer(jh,emb,head,cfg)
            diagnostics={"JH":stats(graph,affinity)}
            replay=None
            if sid in DIAGNOSTIC or sid==groups["calibration"][0]:
                inherited=args[4]
                prior=read_prediction(previous,source_freeze(previous,inherited),"J1-D16",sid)
                j0=build_graph(prior,cfg["graph"])
                p=predict(j0,head)
                diagnostics["J0"]=stats(j0,p)
                if sid==groups["calibration"][0]:
                    actual,_=refined(prior,j0,p,cfg["partition"],True)
                    for key in FIELDS:
                        np.testing.assert_array_equal(actual[key],actors["R2"][key])
                    replay=True
            stamp=emit(dest/"prediction.npz",**updated,embedding=emb)
            _,descs=geometry((*item[:3],{ARM:updated,"JH":jh},item[-1]),config()[1])
            if json_value(descs[ARM]["anchor"])!=json_value(descs["JH"]["anchor"]):
                raise ValueError(f"Protected Sacrum support changed {sid}")
            receipt(dest/"descriptors.json",descs)
            receipt(dest/"actor.json",{"prediction_sha256":stamp,
                 "descriptors_sha256":file_sha256(dest/"descriptors.json"),"operations":actions,
                 "operation_counts":dict(Counter(a["kind"] for a in actions)), "affinity":diagnostics,
                 "exact_R2_replay":replay,"source_probability_max_delta":diff,
                 "semantic_changes":int(np.sum(updated["semantic"]!=jh["semantic"])),
                 "protected_fields_verified":True})
            print("Sealed JH-R2",role,sid,len(actions),flush=True)
    for role, allowed in groups.items():
        selected=set(ids)&set(allowed)
        if not selected:
            continue
        for item in items(root,archive,role,selected):
            sid,_,scene,actors,args=item
            dest=out/"graph"/sid
            if (dest/"evaluation.sha256").exists():
                continue
            card=sealed(dest/"actor.json")
            check(dest/"prediction.npz",card["prediction_sha256"])
            check(dest/"descriptors.json",card["descriptors_sha256"])
            updated=npz(dest/"prediction.npz")
            ref=reference_data(args)
            _,original,*_=config()
            xyz,_=case_context(item,original)
            pairs=challenge_pairs(scene["xyz"],ref["references"])
            clouds={k:actors[k] for k in ("J0","R2","JH")}|{ARM:updated}
            results={k:evaluate(p,ref,pairs) for k,p in clouds.items()}
            for value in results.values():
                value["merge_types"]=merge_types(value,ref["references"],read_json(V8))
            src,bundle,_,_,inherited,_=args
            other=score_other(src,bundle,scene,inherited)
            semantics={k:semantic_score(ref["semantic_target"],other["expanded_target"],other["source_native"],
                                          p["semantic"],p["decoder_eligible"]) for k,p in clouds.items()}
            old=actors["JH"]["semantic"]
            new=updated["semantic"]
            y=ref["semantic_target"]
            known=y>=0
            old_correct=known&(old==y)
            new_correct=known&(new==y)
            oracle={k:int(perfect_mask(p,ref).mask.sum()) for k,p in clouds.items()}
            mask=export_mask(dest/"perfect.npz",perfect_mask(updated,ref))
            measured=sealed(dest/"descriptors.json")
            receipt(dest/"evaluation.json",{"clustering":results,"semantic":semantics,"perfect":oracle,
                    "transition":changes(results["JH"],results[ARM]),
                    "semantic_transition":{"preserved":int(np.sum(old_correct&new_correct)),
                         "damaged":int(np.sum(old_correct&~new_correct)),"gained":int(np.sum(~old_correct&new_correct))},
                    "oracle":mask,"fitting":{"reference_edge":qualified_anchor(xyz,ref,original),
                         "counts":{ARM:level_counts(updated,ref)},
                         "owners":{ARM:qualified_owners(updated,measured[ARM]["rows"],ref)}},
                    "affinity":card["affinity"],"anchor":measured[ARM]["anchor"]})
            print("Measured clustering",role,sid,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--index",type=int,required=True)
    p.add_argument("--shards",type=int,default=4)
    a=p.parse_args()
    graph_shard(a.root,a.out,a.index,a.shards)
