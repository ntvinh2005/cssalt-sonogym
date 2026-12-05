"""Reproduce frozen V6 and separate foreground selection from longitudinal partitions."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v4_audit import fixed_basis
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_evaluate import aggregate, anatomical_errors
from .stage1_landmark_v6_grouping import geometric, match_instances
from .stage1_landmark_v6_infer import semantic_geometry
from .stage1_landmark_v6_train import freeze

PROTOCOL=Path("experiments/multi_anatomy/stage1_model_b_v6_1/protocol.json")
ORIENTATION=Path("experiments/multi_anatomy/stage1_model_b_v4/orientation.json")


def foreground(probability,cfg):
    return (1-probability[:,3])>=cfg["non_sacral_cutoff"]


def coverage(mask, truth):
    return {"retained":int(mask.sum()), "total":len(mask),
            "lumbar":int(np.sum(mask&(truth>=0))),"lumbar_total":int(np.sum(truth>=0)),
            "sacrum":int(np.sum(mask&(truth==-2))),"sacrum_total":int(np.sum(truth==-2)),
            "S1":int(np.sum(mask&(truth==-3))),"unknown":int(np.sum(mask&(truth==-1))),
            "by_owner":{str(k):[int(np.sum(mask&(truth==k))),int(np.sum(truth==k))]
                        for k in np.unique(truth[truth>=0])}}


def probabilities(v51, seal, name, sid):
    ref=v51/"predictions"/f"{name}-{sid}.npz"
    mark=seal["arms"][name]["sessions"][sid]
    check(ref,mark["sha256"])
    with np.load(ref,allow_pickle=False) as z:
        return z["probability"]


def axis_receipt(parent, sessions):
    v4=parent/"stage1-model-b-v4-20261204"
    d=sealed(v4/"observability.json")
    check(ORIENTATION,d["orientation_sha256"])
    cfg=read_json(ORIENTATION)
    assert cfg==d["orientation_declaration"]
    axes=fixed_basis(cfg)[[1,0,2]]
    assert np.array_equal(axes,[[-1,0,0],[0,1,0],[0,0,1]])
    errors=[]
    for sid in sessions:
        r=d["sessions"][sid]
        assert r["orientation_provenance"]=="shared setup only" and r["public_probe_pose_and_frame_hash_verified"]
        errors.append(r["orientation_offline_angle_error_deg"])
    assert max(errors)<cfg["maximum_offline_audit_error_deg"]
    return {"basis":axes.tolist(),"setup_sha256":d["orientation_sha256"],
            "audit_sha256":file_sha256(v4/"observability.json"),"max_previous_offline_check_deg":max(errors)}


def audit(source,v51,v6,out):
    cfg=read_json(PROTOCOL)
    d,all_rows=read_samples(source,v6,{"training","calibration","evaluation"},with_labels=False)
    orient=axis_receipt(v6.parent,all_rows)
    ps=sealed(v6/"prediction_seal.json")
    check(v6/"dataset.json",ps["dataset_sha256"])
    history=sealed(v6/"evaluation.json")
    check(v6/"prediction_seal.json",history["predictions_sha256"])
    sem=sealed(v51/"prediction_seal.json")
    for name in ("E1-61","R2-61"):
        p=v51/"models"/name
        meta=sealed(p/"frozen.json")
        check(p/"checkpoint.pt",d["semantic_checkpoints"][name])
        assert meta["checkpoint_sha256"]==d["semantic_checkpoints"][name]
        assert set(meta["roles"]["fitting"])==set(d["partition"]["training"])
        assert meta["roles"]["calibration"]==d["partition"]["calibration"]
    _,rows=read_samples(source,v6,{"calibration","evaluation"},with_labels=True)
    rows["s0010"]=read_samples(source,v6,{"training"},with_labels=True)[1]["s0010"]
    records={}
    calorie={}
    for name in ("I0","I0-S"):
        old=sealed(v6/f"{name}.json")
        pars=old["selected"]["parameters"]
        for sid,r in rows.items():
            xyz=r["xyz"]
            y=r["instance"]
            p=probabilities(v51,sem,"E1-61",sid)
            est,conf=geometric(xyz,*pars) if name=="I0" else semantic_geometry(xyz,p,pars)
            path=v6/"predictions"/f"{name}-{sid}.npz"
            check(path,ps["arms"][name]["sessions"][sid]["sha256"])
            with np.load(path,allow_pickle=False) as z:
                assert np.array_equal(est,z["instance"]) and np.allclose(conf,z["confidence"],rtol=0,atol=1.e-7)
            result=match_instances(y,est,conf)
            assert result["scores"]==history["arms"][name]["sessions"][sid]["scores"]
            saved={**result,"anatomy":r["row"]["anatomy"],"role":r["row"]["role"],
                   **anatomical_errors(r,est,conf,result,4.0)}
            records.setdefault(name,{})[sid]=saved
            if name=="I0-S" and sid=="s1365":
                mask=foreground(p,cfg)
                clean=np.full(len(xyz),-1)
                clean[y>=0]=geometric(xyz[y>=0],*pars[:3])[0]
                purged=np.where(y>=0,est,-1)
                ids=np.unique(y[y>=0])
                med=np.array([np.median(xyz[y==i,0]) for i in ids])
                slice_oracle=np.where(y>=0,np.abs(xyz[:,0,None]-med).argmin(1),-1)
                calorie={"actor_foreground":coverage(mask,y),
                         "unchanged_partitions_perfect_membership":match_instances(y,purged),
                         "recompute_density_on_perfect_foreground":match_instances(y,clean),
                         "nearest_true_median_slice_on_perfect_foreground":match_instances(y,slice_oracle),
                         "actor_longitudinal_bounds":[[float(xyz[est==k,0].min()),float(xyz[est==k,0].max())]
                                                        for k in np.unique(est[est>=0])],
                         "offline_longitudinal_quantiles":{str(int(i)):np.quantile(xyz[y==i,0],[.05,.5,.95]).tolist()
                                                          for i in ids},"historical_trials":old["trials"]}
    for name,r in records.items():
        print(name,aggregate({k:v for k,v in r.items() if v["role"]=="evaluation"})["0.5"],flush=True)
    freeze(out/"baseline.json",{"orientation":orient,"historical_reproduction_exact":True,"arms":records,
              "calibration_diagnosis":calorie,"v6_dataset_sha256":file_sha256(v6/"dataset.json"),
              "v6_prediction_sha256":file_sha256(v6/"prediction_seal.json"),
              "frozen_semantic_sha256":file_sha256(v51/"prediction_seal.json"),"protocol_sha256":file_sha256(PROTOCOL)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("source","v51","v6","out"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    audit(a.source,a.v51,a.v6,a.out)
