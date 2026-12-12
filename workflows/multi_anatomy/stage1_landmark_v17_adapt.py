"""Calibrate the existing ordinal pipeline on upstream-omitted fitting predictions."""

from fcntl import LOCK_EX,flock
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v131_anchor import bias_stats
from .stage1_landmark_v131_run import qualified_anchor
from .stage1_landmark_v134b_priors import central_geometry,overview,per_arm,qualified_owners
from .stage1_landmark_v135a_rank import differences,fit as fit_ranker,scale_for
from .stage1_landmark_v138_run import config
from .stage1_landmark_v162_relation import LEARNED,fit as fit_relation,fitting_scenes
from .stage1_landmark_v17 import reference_rows
from .stage1_landmark_v17_actor import context,fold_for,infer,input_actor
from .stage1_landmark_v17_data import FOLDS,measured,qualification
from .stage1_model_a_v2_actor import measurement,numbering


def check_fitting_source(manifest,stage,sid,source_stage,arm):
    protected=set(manifest["splits"][stage]["held"])
    if sid in protected or sid not in manifest["splits"][stage]["outer_fit"]:
        raise ValueError("Adaptation case is outside the fitting partition")
    route=manifest["splits"][source_stage]
    if arm=="E1":
        if sid in manifest["archived_jlong"]["training"] or stage!="final":
            raise ValueError("Archived Model B prediction is not split-compatible")
    elif sid in route["fit"] or not set(route["fit"]).isdisjoint(protected):
        raise ValueError("Model B fitting provenance overlaps calibration or held anatomy")
    if set(manifest["model_a"][source_stage]["dependencies"]) & protected:
        raise ValueError("Model A lineage overlaps the evaluation cohort")


def candidate_preferences(rows,pred,ref):
    qualified=ref["lumbar"]&(ref["part"]>=0)&(ref["part"]<3)
    owner=ref["owner"][qualified]
    cluster=pred["membership"][qualified]
    counts={int(i):np.bincount(owner[cluster==i],minlength=6)
            for i in np.unique(cluster[cluster>=0])}
    return [{**h,"utility":sum(int(counts.get(int(i),np.zeros(6,int))[l])
                               for i,l in h["completed"].items())/max(1,len(owner))} for h in rows]


def adapt_parameters(records,setup,relation,graph,solver):
    old,original,*_=config()
    frozen=setup["prior"]
    stats={**frozen}
    changes={}
    if len(records)>=5:
        try:
            stats=per_arm(records,"J-Long",overview(records),old)
            changes["geometry"]="Refitted existing offsets, spacing, pair distributions and start profiles"
        except ValueError as error:
            changes["geometry"]=str(error)
    else:
        changes["geometry"]="Kept frozen offsets and spacing because the established estimator requires five independent anatomy observations"
    anchors=[{"anatomy":s,"predicted":p["J-Long"]["anchor"],"reference":r["reference_edge"]}
             for s,(p,r) in records.items()]
    bias=bias_stats(anchors)
    if bias["anatomies"]>=3:
        stats={**stats,"bias":bias}
        changes["anchor"]="Refitted existing robust Sacrum bias correction on fitting anatomy residuals"
    else:
        changes["anchor"]="Kept frozen Sacrum correction because fewer than three fitting residuals qualified"
    scenes=fitting_scenes(records,stats,old,graph,solver,extra=True)
    regularization=relation["parameters"][LEARNED][0]
    extra=relation["models"][LEARNED]["extra_pair_weight"]
    support=sum(len(row[3]) for row in scenes.values())
    if support and sum(bool(len(row[3])) for row in scenes.values())>=3:
        fit_model=fit_relation(scenes,regularization,extra)
        changes["relation"]="Refitted existing signed classifier with frozen penalty, temperature and forest threshold"
    else:
        fit_model=relation["models"][LEARNED]
        changes["relation"]="Kept frozen signed classifier because fewer than three fitting cases supplied qualified pairs"
    relation={**relation,"models":{**relation["models"],LEARNED:fit_model}}
    setup={**setup,"prior":stats}
    return setup,relation,changes,support,bias


def fit(root,out,stage,control=False):
    plan=sealed(out/"plan.json")
    fold=plan["splits"][stage]
    final=stage=="final"
    variant="E5-control" if control else "E5"
    if control and not final:
        raise ValueError("The archived Model B comparator overlaps D28 held dependencies")
    settings=out/"adaptation"/variant/f"{stage}.json"
    old_stage="calibration" if final else stage
    setup,relation,graph,solver,h3,penalty=context(root,old_stage)
    if settings.with_suffix(".sha256").exists():
        return sealed(settings)
    best="E1" if control else sealed(out/"fitting"/f"{stage}.json")["selected"]
    ids=fold["inner"] if not final else [
        sid for sid in fold["fit"] if not control or sid not in plan["archived_jlong"]["training"]
    ]
    inputs,records,witness={},{},{}
    _,original,*_=config()
    for sid in ids:
        source_stage=fold_for(plan,sid) if final else stage
        check_fitting_source(plan,stage,sid,source_stage,best)
        pred,cloud,ckpt=input_actor(root,out,source_stage,best,sid)
        target_stage=source_stage if not final else "final"
        ref=qualification(root,out,target_stage,sid,"D1",plan)
        np.testing.assert_array_equal(pred["vertex_index"],ref["vertex_index"])
        raw,_,mapping=measured(cloud)
        xyz,_,public=measurement(pred,raw,mapping)
        ref={**ref,"references":reference_rows(ref,pred["xyz_mm"])}
        records[sid]=({"J-Long":public},{"centers":central_geometry(xyz,ref),
             "reference_edge":qualified_anchor(xyz,ref,original),
             "owners":{"J-Long":qualified_owners(pred,public["rows"],ref)}})
        inputs[sid]=(pred,raw,mapping,ref)
        witness[sid]={"upstream_fold":source_stage,"model_b":ckpt,
                      "cloud":file_sha256(cloud/"actor.json"),
                      "qualification":file_sha256(out/"targets"/target_stage/"D1"/f"{sid}.json")}
    original_setup,original_relation=setup,relation
    setup,relation,changes,support,bias=adapt_parameters(records,setup,relation,graph,solver)
    pools={}
    for sid,(pred,raw,mapping,ref) in inputs.items():
        omitted={s:record for s,record in records.items() if s!=sid}
        lo_setup,lo_relation,*_=adapt_parameters(omitted,original_setup,original_relation,graph,solver)
        _,decision=numbering(pred,raw,mapping,lo_setup,lo_relation,graph,solver,h3,penalty,
                            record_rejections=True,rank_examples=True)
        pools[sid]=candidate_preferences(decision["rank_examples"],pred,ref)
        print("Fitting candidate preferences",stage,variant,sid,len(pools[sid]),flush=True)
    pairwise={sid:{"real":[differences(pool)]} for sid,pool in pools.items()}
    if sum(bool(len(row["real"][0])) for row in pairwise.values())>=3:
        ranker=fit_ranker(pairwise,setup["head"].get("penalty",.05),0.)
        setup={**setup,"head":ranker,"margin_unit":scale_for(list(pools.values()),ranker)}
        changes["rank"]="Refitted existing S2 on candidates generated with leave-one-anatomy-out adapted parameters"
    else:
        changes["rank"]="Kept S2 because fewer than three fitting anatomies supplied distinct candidate preferences"
    # Only deployable fitted parameters are read when numbering held cases.
    receipt(settings,{"setup":setup,"relation":relation,"selected":best,
                      "fit_sources":witness,"held":fold["held"],"changes":changes,
                      "qualified_relation_pairs":support,"ranking_pairs":{s:len(q["real"][0]) for s,q in pairwise.items()},
                      "anchor_fitting_count":bias["anatomies"],"rank_upstream":"leave-one-fitting-anatomy-out new parameters",
                      "old_temperature":original_relation["parameters"][LEARNED][1]})
    return sealed(settings)


def run(root,out,stage,which="E5"):
    # A prefetch job may finish adaptation while the frozen numbering job is still running.
    locks=out/".locks"
    locks.mkdir(exist_ok=True)
    with (locks/f"{stage}-{which}.lock").open("a") as lock:
        flock(lock,LOCK_EX)
        emit_adapted(root,out,stage,which)


def emit_adapted(root,out,stage,which):
    control=which=="E5-control"
    fit(root,out,stage,control)
    settings=out/"adaptation"/which/f"{stage}.json"
    fitted=sealed(settings)
    signature=file_sha256(settings)
    plan=sealed(out/"plan.json")
    hashes={}
    for sid in plan["splits"][stage]["held"]:
        role=plan["cases"][sid]["cohort"]
        original=context(root,stage if role=="D28" else role)
        pred,cloud,checkpoint=input_actor(root,out,stage,fitted["selected"],sid)
        state=(fitted["setup"],fitted["relation"],*original[2:])
        hashes[sid]=infer(out/"pipeline"/which/sid,sid,role,stage,pred,cloud,checkpoint,state,adaptation=signature)
    receipt(out/"adaptation"/which/f"{stage}-actors.json",hashes)


if __name__=="__main__":
    import sys
    root,out,*args=sys.argv[1:]
    run(Path(root),Path(out),*args)
