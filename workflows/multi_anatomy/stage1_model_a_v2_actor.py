"""Run frozen anatomical inference afresh on each measured reconstruction."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from run_stage1_confirmation import file_sha256,read_json
from .stage1_landmark_v6_data import check,fusion_membership,sealed
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v12_run import load_head
from .stage1_landmark_v12_train import load_joint,prediction
from .stage1_landmark_v13_data import source
from .stage1_landmark_v13_evaluate import maps
from .stage1_landmark_v13_rules import descriptors,positions,sacral_support
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v135a_rank import raw_order
from .stage1_landmark_v136_run import choice,frozen_emit
from .stage1_landmark_v138_graph import cohorts,items,transfer
from .stage1_landmark_v138_run import config,release
from .stage1_landmark_v139_run import GRAPH
from .stage1_landmark_v141 import anchor_options,make_variant
from .stage1_landmark_v142 import frozen_pool
from .stage1_landmark_v151 import load_stage
from .stage1_landmark_v161 import V160
from .stage1_landmark_v161_graph import topology
from .stage1_landmark_v162_decode import absolute,forest
from .stage1_landmark_v162_relation import LEARNED,design,probability,symmetric_logits
from .stage1_landmark_v163_reproduce import archived
from .stage1_landmark_v163_solver import constrained
from .stage1_landmark_v163_study import H0,H2,H3,V161
from .stage1_landmark_v164_actor import P2,V163,assembly,decide_case,graph_admission_failure,rank_inputs,ranks
from .stage1_model_a_v2_data import BASE,SPEC
from .stage1_multilane_clouds import read_cloud
from .stage1_transition_v155 import source_case


def measurement(pred,raw,mapping):
    x=positions(pred["xyz_mm"],config()[1])
    visits={"map":mapping,"frame":raw["frame"],"lane":raw["lane"]}
    p=pred["probability"].copy()
    p[pred["semantic"]==4]=0
    anchor=sacral_support(x,p,config()[1])
    return x,visits,{"anchor":anchor,"rows":descriptors(x,pred["semantic"],p,pred["membership"],visits,anchor,config()[1])}


def numbering(pred,raw,mapping,setup,fit,graph_plan,solver_plan,use_h3,h3_penalty,*,record_rejections=False,rank_examples=False):
    x,visits,measured=measurement(pred,raw,mapping)
    n=Numbering(measured,setup["prior"],*config())
    pool=n.verification_pool()
    ranked=raw_order(pool,setup["head"])
    frac,policy=setup["policy"]
    common=n.candidates("local")[1]
    a0={"numbering":n.apply(ranked,common,frac*setup["margin_unit"],policy),
        "raw":[h["labels"] for h in ranked]}
    from .stage1_landmark_v134a_rules import propagate
    a0["propagated"]=[propagate(h,n.by_id,n.prior,n.cfg,n.extent,True) for h in ranked]
    a0["selected_raw"]=ranked[0]["labels"] if ranked else None
    cfg,original,*_=config()
    _,alternates=anchor_options(x,pred,visits,measured["anchor"],setup["prior"],original,cfg)
    revised=make_variant(n,pool,ranked,a0,n.alignment("local")+n.alignment("longitudinal"),alternates,setup) if alternates else a0
    completed,anchors=frozen_pool({"arms":{"A1":revised},"alternatives":alternates},pool,setup,n)
    selected=revised.get("selected_raw") or None
    spacing=n.prior["spacing"]
    edges=topology(n.by_id,spacing,graph_plan,solver_plan,"E2")
    a,b,g=design(n.by_id,edges,spacing,n.priors)
    learned=probability(symmetric_logits(fit["models"][LEARNED],a,b),fit["parameters"][LEARNED][1])
    groups,reason=forest(n.by_id,edges,learned,spacing,fit["confidence_threshold"])
    fallback=[e for e,r in zip(edges,reason,strict=True) if r=="accepted"]
    card={"arms":{H0:{"numbering":revised["numbering"],"selected_raw":selected,"pool":completed}},
          "constrained":{},"edges":edges,"anchors":anchors,"probabilities":{LEARNED:learned},
          "nodes":n.rows,"features":a,"threshold":fit["confidence_threshold"]}
    if len(edges):
        for arm in ((H2,H3) if use_h3 else (H2,)):
            hypotheses,solver=constrained(n.by_id,edges,learned,spacing,solver_plan,groups,fallback,
                                          deactivate=h3_penalty if arm==H3 else None)
            result,pool,audit=absolute(n,hypotheses,anchors,solver_plan)
            card["arms"][arm]={"numbering":result,"pool":pool,"absolute_candidates":audit,"relative":hypotheses}
            card["constrained"][arm]={"solver":solver}
    else:
        for arm in ((H2,H3) if use_h3 else (H2,)):
            card["arms"][arm]={"numbering":revised["numbering"],"pool":[],"absolute_candidates":[],"relative":[]}
            card["constrained"][arm]={"solver":{"decoder":"no measured edges","incumbent":False}}
    if record_rejections:
        rejections={}
        for arm,record in card["constrained"].items():
            inferred=card["arms"][arm]
            eligible=[]
            for hypothesis in inferred["pool"]:
                reason=graph_admission_failure(hypothesis,inferred,record["solver"])
                if reason is None:
                    eligible.append(hypothesis)
                else:
                    rejections.setdefault(arm,[]).append(
                        {"id":hypothesis["id"],"anchor":hypothesis["anchor_index"],"reason":reason})
            inferred["pool"]=eligible
        card["invalid_graph_candidates"]=rejections
    cs,inputs=assembly(card,revised["numbering"],pred["membership"],pred["vertex_index"])
    order=ranks(cs,rank_inputs(inputs),setup)
    case={"candidates":cs,"ranked_raw":order,"original_assigned":int((maps(pred,revised["numbering"])[0]>0).sum())}
    decisions=decide_case(n,case,card,{"numbering":revised["numbering"],"selected":0 if selected else None},
                          anchors,setup,solver_plan["anchor_margin"])
    if rank_examples:
        decisions["rank_examples"]=[{k:h[k] for k in ("features","completed")} for h in order]
    n.clear()
    return card,decisions


def e0(root,sid,stage,pred,base_path):
    old=base_path/"graph"/sid
    card=sealed(old/"actor.json")
    check(old/"prediction.npz",card["prediction_sha256"])
    recorded=npz(old/"prediction.npz")
    for k in ("xyz_mm","vertex_index","semantic","membership","decoder_eligible"):
        np.testing.assert_array_equal(pred[k],recorded[k],err_msg=f"{sid}: archived J-Long {k}")
    drift={}
    for k in ("probability","embedding"):
        np.testing.assert_allclose(pred[k],recorded[k],rtol=2e-5,atol=2e-6,err_msg=f"{sid}: {k}")
        drift[k]=float(np.max(np.abs(pred[k]-recorded[k]),initial=0))
    src=root/BASE/"actor"/stage
    decisions=source_case(src,sid,sealed(src/"seal.json"))
    archived=sealed(root/BASE/"evaluation"/f"{stage}.json")[sid]
    fp=root/BASE/"evaluated_maps"/f"{sid}.npz"
    check(fp,archived["array_sha256"])
    result=decisions["arms"][P2]["numbering"]
    np.testing.assert_array_equal(maps(pred,result)[0],npz(fp)[P2])
    return result,{"jit_max_abs":drift,"original_actor":str(src/f"{sid}.json")}


def official(pred,raw,index,root,stage):
    _,_,measured=measurement(pred,raw,index)
    folder=release(root,"5a")/(stage if stage.startswith("fold-") else "locked")
    prior,head,pick=choice(folder,"R2")
    n=Numbering(measured,prior,*config())
    pool=n.verification_pool()
    result=frozen_emit(n,pool,head,pick,[])
    n.clear()
    return result


def run(root,out,shard,workers):
    torch.set_num_threads(1)
    dataset=sealed(out/"dataset.json")
    rec=sealed(out/"reconstruction_lock.json")
    check(out/"detector_lock.json",rec["detector_lock"])
    trained=sealed(out/"detector_lock.json")
    case_stage={s:k for k,d in dataset["splits"].items() for s in d["held"]}
    cpu=torch.device("cpu")
    jlong=root/"stage1-model-b-v13-9-20261208/models/J-Long/J1/checkpoint.pt"
    model=load_joint(jlong,cpu)
    _,_,v12=source(root)
    jh=v12/"joint/JH/checkpoints/J1/checkpoint.pt"
    r2=load_joint(jh,cpu)
    head=load_head(v12,"hard")
    graph_cfg=read_json(GRAPH)
    graph_plan=sealed(root/V161/"protocol.json")
    solver_plan=sealed(root/V160/"protocol.json")
    old163=sealed(root/V163/"protocol.json")
    stages={s:load_stage(root,s) for s in ("fold-0","fold-1","fold-2","fold-3","calibration","retrospective")}
    fit={s:sealed(archived(root,s)[0]/"fitting.json") for s in stages}
    archive,inventory,groups=cohorts(root)
    published={}
    for role,ids in groups.items():
        for sid,_,scene,_,args in items(root,archive,role,sorted(ids)[shard::workers]):
            stage=role if role!="D28" else case_stage[sid]
            if not sid in dataset["splits"][case_stage[sid]]["held"]:
                raise ValueError("Held anatomy scope changed")
            if "routes" in trained:
                routes=trained["routes"][sid].items()
            else:
                selected=trained["stages"][case_stage[sid]]["selected"]
                routes=(("E0","MA0"),("E1",selected),("E2","MA4"))
            fit_card=sealed(root/V163/"fitting"/f"{stage}.json") if role=="D28" else sealed(
                root/V163/"development.json")["historical"]
            for arm,ma in routes:
                dest=out/"pipeline"/arm/sid
                if (dest/"actor.sha256").is_file():
                    card=sealed(dest/"actor.json")
                    check(dest/"prediction.npz",card["sha256"])
                    published.setdefault(arm,{})[sid]=file_sha256(dest/"actor.json")
                    continue
                start=perf_counter()
                folder=(Path(dataset["cases"][sid]["cloud_archive"]) if arm=="E0"
                        else out/"reconstruction"/ma/sid)
                if arm!="E0":
                    check(folder/"actor.json",rec["actors"][ma][sid])
                card=sealed(folder/"actor.json")
                for f in ("A_raw.npz","A_fused.npz"):
                    check(folder/f,card["files"][f])
                raw,cloud=(read_cloud(folder/f"A_{k}.npz") for k in ("raw","fused"))
                index=fusion_membership(raw,cloud,1.5)
                geo={"xyz":cloud["xyz_mm"],"vertex_index":np.arange(len(cloud["xyz_mm"]))}
                pred=prediction(geo,args[3],model,cpu)
                if arm=="E0":
                    result,replayed=e0(root,sid,stage,pred,stages[stage][1])
                    old=root/BASE/"actor"/stage
                    v164=source_case(old,sid,sealed(old/"seal.json"))
                    inv=root/BASE/"inventory"/stage
                    contents=source_case(inv,sid,sealed(inv/"seal.json"))
                    cuts=root/V163/"actor"/stage
                    graph=source_case(cuts,sid,sealed(cuts/"seal.json"))
                    decisions=v164
                    decisions["inventory"]=contents["candidates"]
                    official_result=None
                    r2_pred=None
                else:
                    graph,decisions=numbering(pred,raw,index,stages[stage][4],fit[stage],graph_plan,solver_plan,
                                              fit_card["h3_active"],old163["h3_edge_penalty_nats"],
                                              record_rejections="routes" in trained)
                    result=decisions["arms"][P2]["numbering"]
                    decisions["inventory"]=decisions["candidates"]
                    replayed=None
                    r2_jh=prediction(geo,args[3],r2,cpu)
                    r2_pred,*_=transfer(r2_jh,r2_jh["embedding"],head,graph_cfg)
                    official_result=official(r2_pred,raw,index,root,stage)
                level,relative,side,_=maps(pred,result)
                arrays={**pred,"level":level,"relative":relative,"side":side,"raw_to_fused":index}
                if r2_pred is not None:
                    arrays.update({f"R2_{k}":r2_pred[k] for k in ("membership","semantic","decoder_eligible","probability")})
                    arrays["R2_level"],arrays["R2_relative"],arrays["R2_side"],_=maps(r2_pred,official_result)
                digest=emit(dest/"prediction.npz",**arrays)
                receipt(dest/"actor.json",{"anatomy":sid,"cohort":role,"stage":stage,"reconstruction":ma,
                    "reconstruction_dir":str(folder),"prediction_source_sha256":file_sha256(folder/"actor.json"),
                    "sha256":digest,"model_b":file_sha256(jlong),"official_checkpoint":file_sha256(jh),
                    "numbering":result,"baseline_numbering":graph["arms"][H0]["numbering"],
                    "p2":decisions["p2"],"selected_id":decisions["arms"][P2]["id"],
                    "inventory":decisions["inventory"],"h3_available":fit_card["h3_active"],"edges":graph["edges"],
                    "nodes":graph["nodes"],"anchors":graph["anchors"],"probabilities":graph["probabilities"],
                    "graph_arms":{a:v for a,v in graph["arms"].items() if a in (H2,H3)},
                    "invalid_graph_candidates":graph.get("invalid_graph_candidates",{}),
                    "solvers":{a:v["solver"] for a,v in graph["constrained"].items() if a in (H2,H3)},
                    "baseline_replay":replayed,"official_numbering":official_result,
                    "seconds":perf_counter()-start,"job":__import__("os").environ.get("SLURM_JOB_ID")})
                published.setdefault(arm,{})[sid]=file_sha256(dest/"actor.json")
                print("Frozen downstream",arm,sid,len(level),len(graph["edges"]),
                      "rejected",sum(map(len,graph.get("invalid_graph_candidates",{}).values())),flush=True)
    receipt(out/"pipeline"/f"shard-{shard}.json",published)
