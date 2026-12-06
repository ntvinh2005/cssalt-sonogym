"""Calibrate anonymous part clustering, seal actor artifacts, then score references."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v61_study import raw_sources
from .stage1_landmark_v7_study import PROTOCOL as V7, json_value
from .stage1_landmark_v8 import cluster_arms
from .stage1_landmark_v8_audit import PROTOCOL, actor_case
from .stage1_landmark_v8_evaluation import PARTS, TARGETS, evaluate, oracle, references

CLUSTERING = PROTOCOL.with_name("clustering.json")
CODE = (PROTOCOL,CLUSTERING,Path(__file__),*[Path(__file__).with_name("stage1_landmark_v8"+suffix+".py")
                                           for suffix in ("","_geometry","_evaluation","_audit")])


def arrays(clusters,n):
    membership=np.full(n,-1,np.int16)
    side=np.full(n,-1,np.int8)
    for i,q in enumerate(clusters):
        at=np.asarray(q["vertices"],dtype=int)
        assert len(np.unique(at))==len(at) and np.all(membership[at]==-1)
        membership[at]=i
        side[at]=q["side"]
    return membership,side


def actor_arms(sid,r,old,base,historical,frozen,fit,config,v7):
    x,origin,p,line,controls=actor_case(sid,r,old,base,historical,frozen,fit)
    candidates=cluster_arms(x,p,controls["C0"],line,config,v7)
    return x,origin,p,{**controls,**candidates}


def matched_targets(result,membership,refs):
    report={}
    for j,q in enumerate(refs):
        label=q["identity"]
        if label not in TARGETS:
            continue
        at=q["vertices"]
        matched=result["references"][j]["matched_cluster"]
        report[label]={"reference":len(at),"strict_matched":matched is not None,
                       "recovered_vertices":int(np.sum(membership[at]==matched)) if matched is not None else 0}
    return report


def rank(q):
    keys=("matched_50","matched_75","merged","excess_fragments")
    values=[sum(q["groups"][p][k] for p in PARTS) for k in keys]
    return values[0],values[1],-values[2],-values[3]


def setup(old,base):
    prior=sealed(base/"predictions.json")
    frozen=sealed(old/"predictions.json")
    fit=sealed(base/"calibration.json")["fit"]
    return prior,frozen,fit


def calibrate(source,v6,old,base,out):
    evaluation=read_json(PROTOCOL)
    cfg=read_json(CLUSTERING); v7=read_json(V7)
    baseline=sealed(out/"baseline_clustering.json")
    check(PROTOCOL,baseline["evaluation_protocol_sha256"])
    check(base/"predictions.json",baseline["baseline_predictions_sha256"])
    check(v6/"dataset.json",baseline["source_manifest_sha256"])
    prior,frozen,fit=setup(old,base)
    _,records=read_samples(source,v6,{"training","calibration"},True)
    results={}
    for sid,r in records.items():
        _,_,p,arms=actor_arms(sid,r,old,base,prior,frozen,fit,cfg,v7)
        truth,ref,_=references(r,raw_sources(source,sid,r),evaluation)
        semantic=p.argmax(1)
        rows={arm:evaluate(arms[arm],truth,ref,semantic,evaluation) for arm in cfg["arms"]}
        for arm in ("C0","V7-consolidated","Q0-observations"):
            observed=evaluate(arms[arm],truth,ref,semantic,evaluation)
            original=baseline["sessions"][sid]["scores"][arm]
            assert observed["groups"]==original["groups"]
        results[sid]={arm:row["groups"] for arm,row in rows.items()}
        print("development",sid,{k:rank(v) for k,v in rows.items()},flush=True)
    validation=results["s1365"]
    ranking=sorted(cfg["arms"],key=lambda a:rank({"groups":validation[a]}),reverse=True)
    selected=ranking[0]
    freeze(out/"calibration.json",json_value({"selected":selected,"ranking":ranking,"development":results,
        "code_sha256":{f.name:file_sha256(f) for f in CODE},
        "baseline_sha256":file_sha256(out/"baseline_clustering.json"),
        "semantic_cache_sha256":file_sha256(old/"predictions.json"),
        "previous_actor_sha256":file_sha256(base/"predictions.json")}))
    print("sealed calibration",selected,ranking,flush=True)


def verify(out):
    cal=sealed(out/"calibration.json")
    for f in CODE:
        check(f,cal["code_sha256"][f.name])
    check(out/"baseline_clustering.json",cal["baseline_sha256"])
    return cal


def infer(source,v6,old,base,out):
    cal=verify(out)
    cfg=read_json(CLUSTERING);v7=read_json(V7)
    check(base/"predictions.json",cal["previous_actor_sha256"])
    check(old/"predictions.json",cal["semantic_cache_sha256"])
    prior,frozen,fit=setup(old,base)
    _,clouds=read_samples(source,v6,{"training","calibration","evaluation"},False)
    dst=out/"actor";dst.mkdir(exist_ok=True)
    receipt={}
    for sid,r in clouds.items():
        _,origin,p,arms=actor_arms(sid,r,old,base,prior,frozen,fit,cfg,v7)
        sem=p.argmax(1)
        fields={}
        for key, clusters in arms.items():
            member,side=arrays(clusters,len(sem))
            for i,q in enumerate(clusters):
                assert np.all(sem[q["vertices"]]==q["part"])
            fields[key+"__membership"]=member
            fields[key+"__side"]=side
        f=dst/f"{sid}.npz";j=f.with_suffix(".json")
        np.savez_compressed(f,xyz_mm=r["xyz"],vertex_index=np.arange(len(sem)),probability=p,
                            semantic=sem,**fields)
        freeze(j,json_value({"arms":arms,"cloud_sha256":r["row"]["cloud_sha256"],"origin_mm":origin}))
        receipt[sid]={"npz":file_sha256(f),"json":file_sha256(j),"vertices":len(sem)}
        print("sealed actor",sid,len(sem),flush=True)
    assert sum(v["vertices"] for v in receipt.values())==107125
    freeze(out/"predictions.json",{"sessions":receipt,"calibration_sha256":file_sha256(out/"calibration.json")})


def evaluate_all(source,v6,out):
    cal=verify(out)
    policy=read_json(PROTOCOL)
    seal=sealed(out/"predictions.json")
    check(out/"calibration.json",seal["calibration_sha256"])
    _,records=read_samples(source,v6,{"training","calibration","evaluation"},True)
    result={}
    target=0
    for sid,r in records.items():
        f=out/"actor"/f"{sid}.npz";j=f.with_suffix(".json")
        check(f,seal["sessions"][sid]["npz"]);check(j,seal["sessions"][sid]["json"])
        # Restrict reference inputs to the evaluator.
        truth,refs,unknown=references(r,raw_sources(source,sid,r),policy)
        arms=sealed(j)["arms"]
        with np.load(f,allow_pickle=False) as z:
            np.testing.assert_array_equal(r["xyz"],z["xyz_mm"])
            np.testing.assert_array_equal(np.arange(len(r["xyz"])),z["vertex_index"])
            semantic=z["semantic"]
            for arm,c in arms.items():
                member,_=arrays(c,len(semantic))
                np.testing.assert_array_equal(member,z[arm+"__membership"])
        c0=arms["C0"]
        split=oracle(c0,truth,policy,split=True)
        arms.update({"Oracle-Split":split,"Oracle-Merge":oracle(c0,truth,policy,merge=True),
                     "Oracle-Split-Merge":oracle(split,truth,policy,merge=True)})
        scores={}
        for arm,c in arms.items():
            q=evaluate(c,truth,refs,semantic,policy)
            q["targets"]=matched_targets(q,arrays(c,len(semantic))[0],refs)
            if sid in cal["development"] and arm in cal["development"][sid]:
                assert q["groups"]==cal["development"][sid][arm]
            scores[arm]=q
        if r["row"]["role"]=="evaluation":
            target+=sum(q["reference"] for q in scores["C0"]["targets"].values())
        result[sid]={"role":r["row"]["role"],"anatomy":r["row"]["anatomy"],"reference_unknown":unknown,
                     "scores":scores}
        print("scored",sid,{arm:rank(q) for arm,q in scores.items()},flush=True)
    assert target==285
    freeze(out/"evaluation.json",json_value({"selected":cal["selected"],"sessions":result,
           "predictions_sha256":file_sha256(out/"predictions.json"),"right_target_points":target}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v6","old","base","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    calibrate(a.source,a.v6,a.old,a.base,a.out)
    infer(a.source,a.v6,a.old,a.base,a.out)
    evaluate_all(a.source,a.v6,a.out)
