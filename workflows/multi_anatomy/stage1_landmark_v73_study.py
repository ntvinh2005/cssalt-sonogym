"""Compare justified changes and seal all actor decisions before retrospective scoring."""

import argparse
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_model import locations_for_robustness
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v7_study import json_value, outputs, predict, restore, measured_frame
from .stage1_landmark_v71_study import diagnostics_anchor, observed, relative_arrays, relative_stability
from .stage1_landmark_v72_study import cfgs, fit_arm, gate, load_case, verify as verify_parent
from .stage1_landmark_v73 import repair
from .stage1_landmark_v73_evaluation import score
from .stage1_landmark_v73_subdivision_check import check_subdivision


PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v7_3/protocol.json")
CODE = (PROTOCOL, Path(__file__), *[Path(__file__).with_name(k) for k in
        ("stage1_landmark_v73.py","stage1_landmark_v73_evaluation.py","stage1_landmark_v73_investigation.py","stage1_landmark_v73_subdivision_check.py")])


def run_arm(arm, x, p, rr, aa, fit, study, cfg, v71, v7):
    baseline = fit_arm(x,p,rr,aa,fit,cfg,v71,v7,"A3" if arm=="A3" else "P3")
    if arm in ("A3","Q0"):
        return baseline
    return repair(arm,x,p,rr,aa,fit,study,cfg,v71,v7,baseline)


def verify(prior,out):
    cal=sealed(out/"calibration.json")
    for f in CODE:
        check(f,cal["code_sha256"][f.name])
    check(prior/"calibration.json",cal["parent_sha256"])
    check(out/"investigation.json",cal["investigation_sha256"])
    check(out/"fixed_side_subdivision.json",cal["fixed_side_subdivision_sha256"])
    return cal


def compare_perturbations(r, full, run_case, v51, v7):
    x, p, rr, aa = full
    candidates = {}
    for part,name in ((0,"remove_TP"),(1,"remove_SAP"),(2,"remove_SP")):
        found = [q for q in rr if q["part"]==part]
        if found:
            removed = max(found,key=lambda q:len(q["vertices"]))
            candidates[name] = (np.arange(len(x)),x,p,[q for q in rr if q is not removed],aa)
    band=locations_for_robustness(r["xyz"],r["lane"],v7["robustness_seed"])["missing_band"]
    anchor=aa["E1"]
    keep=np.ones(len(x),bool)
    support=np.asarray(anchor["vertices"],dtype=int)
    if anchor["valid"]:
        keep[support[x[support,0]>=anchor["s"]-10]]=False
    models={}
    for name,(xyz,ids) in (("missing_band",band),("incomplete_sacral_edge",(r["xyz"][keep],np.flatnonzero(keep)))):
        if len(ids)==len(x):
            continue
        estimated={key:predict(v51,key,xyz,models) for key in p}
        new_x,_=measured_frame({"xyz":xyz},v7)
        new_rr,new_aa=observed(new_x,estimated,cfgs()[1],v7)
        candidates[name]=(ids,new_x,estimated,new_rr,new_aa)
    result={}
    for arm,old in run_case.items():
        previous=old(x,p,rr,aa)
        original=outputs(len(x),previous)
        original_relative=relative_arrays(original,previous)
        result[arm]={}
        for name,(ids,y,prob,regions,anchors) in candidates.items():
            d=old(y,prob,regions,anchors)
            a=outputs(len(ids),d)
            rec={k:v if k=="row" else v[ids] for k,v in r.items()}
            m=score(rec,d,a,v7,False)
            retain=original["level"][ids]>0
            rs=relative_stability(original_relative[ids],relative_arrays(a,d))
            result[arm][name]={"retained_previously_numbered":int(retain.sum()),
                               "lost_number":int(np.sum(retain&(a["level"]==0))),
                               "changed_number":int(np.sum(retain&(a["level"]>0)&(a["level"]!=original["level"][ids]))),
                               "relative_stability":rs,"lumbar_joint":m["lumbar_joint"]}
    return result


def calibrate(source,v51,v6,old,parent,prior,out):
    study=read_json(PROTOCOL)
    cfg,v71,v7=cfgs()
    historical=verify_parent(parent,prior)
    fit=historical["fit"]
    diagnostic=sealed(out/"diagnostic_evidence.json")
    decisions=sealed(out/"investigation.json")
    check(out/"diagnostic_evidence.json",decisions["diagnostic_sha256"])
    check(prior/"calibration.json",diagnostic["v72_calibration_sha256"])
    assert set(decisions["hypotheses"])=={f"H{i}" for i in range(1,8)}
    arms=study["arms"]
    seal=sealed(old/"predictions.json")
    _,records=read_samples(source,v6,{"training","calibration"},True)
    metrics={}
    matched_subdivision={}
    for sid,r in records.items():
        x,_,p,rr,aa=load_case(old,seal,sid,r,v71,v7)
        metrics[sid]={}
        baseline=run_arm("Q0",x,p,rr,aa,fit,study,cfg,v71,v7)
        matched_subdivision[sid]=check_subdivision(r,x,p["R2-61"],rr,aa,fit,cfg,v71,v7,baseline)
        for arm in arms:
            d=run_arm(arm,x,p,rr,aa,fit,study,cfg,v71,v7)
            arr=outputs(len(x),d)
            metrics[sid][arm]=score(r,d,arr,v7)
        print("calibration" if sid=="s1365" else "fitting",sid,
              [(arm,m["lumbar_joint"]["correct"],m["lumbar_joint"]["assigned"]) for arm,m in metrics[sid].items()],flush=True)
    freeze(out/"fixed_side_subdivision.json",json_value(matched_subdivision))
    c=metrics["s1365"]
    rank=sorted(study["selection"],key=lambda arm:(gate(c[arm],v71["gate"]),c[arm]["lumbar_joint"]["correct"],
                  c[arm]["lumbar_joint"]["assigned_accuracy"] or 0., -c[arm]["owner_slots"]["duplicate_slots"]),reverse=True)
    selected=rank[0]
    r=records["s1365"]
    x,_,p,rr,aa=load_case(old,seal,"s1365",r,v71,v7)
    variants={arm:(lambda y,q,regions,anchors,arm=arm:run_arm(arm,y,q,regions,anchors,fit,study,cfg,v71,v7,)) for arm in dict.fromkeys(("Q0","Q-All",selected))}
    robust=compare_perturbations(r,(x,p,rr,aa),variants,v51,v7)
    freeze(out/"robustness.json",json_value({"s1365":robust}))
    split={"selected":selected,"ranking":rank,"results":metrics,"fit":fit,"study":study,
           "calibration_gate_passed":gate(c[selected],v71["gate"]),
           "code_sha256":{f.name:file_sha256(f) for f in CODE},
           "model_a_sha256":historical["model_a_sha256"],"semantic_sha256":historical["semantic_sha256"],
           "protocol_sha256":file_sha256(PROTOCOL),"algorithm_sha256":file_sha256(CODE[2]),
           "parent_sha256":file_sha256(prior/"calibration.json"),
           "robustness_sha256":file_sha256(out/"robustness.json"),
           "fixed_side_subdivision_sha256":file_sha256(out/"fixed_side_subdivision.json"),
           "investigation_sha256":file_sha256(out/"investigation.json")}
    freeze(out/"calibration.json",json_value(split))
    print("frozen",selected,"gate",split["calibration_gate_passed"],flush=True)


def infer(source,v6,old,prior,out):
    cal=verify(prior,out)
    study=cal["study"]
    cfg,v71,v7=cfgs()
    seal=sealed(old/"predictions.json")
    parent_seal=sealed(prior/"predictions.json")
    _,records=read_samples(source,v6,{"training","calibration","evaluation"},False)
    folder=out/"actor";folder.mkdir(exist_ok=True)
    audit={}
    for sid,r in records.items():
        x,o,p,rr,aa=load_case(old,seal,sid,r,v71,v7)
        a={};d={}
        archive=prior/"actor"/f"{sid}.npz"
        check(archive,parent_seal["sessions"][sid]["npz"])
        with np.load(archive,allow_pickle=False) as original:
            for arm in study["arms"]:
                q=run_arm(arm,x,p,rr,aa,cal["fit"],study,cfg,v71,v7)
                m=outputs(len(x),q)
                m["relative"]=relative_arrays(m,q)
                if arm in ("Q0","A3"):
                    prefix="P3" if arm=="Q0" else "A3"
                    for k,val in m.items():
                        np.testing.assert_array_equal(val,original[prefix+"__"+k],err_msg=f"{sid} {arm} {k}")
                np.testing.assert_array_equal(m["part"],original["P3__part"])
                if arm!="A3" and arm not in study.get("laterality_arms",[]):
                    np.testing.assert_array_equal(m["side"],original["P3__side"],err_msg=f"{sid} {arm} fixed side")
                a.update({arm+"__"+k:v for k,v in m.items()})
                d[arm]=q
        f=folder/f"{sid}.npz"; note=f.with_suffix(".json")
        np.savez_compressed(f,xyz_mm=r["xyz"],vertex_index=np.arange(len(x)),**a)
        freeze(note,json_value({"cloud_sha256":r["row"]["cloud_sha256"],"origin_mm":o,
                               "arms":d,"anchor_comparisons":aa}))
        audit[sid]={"npz":file_sha256(f),"json":file_sha256(note)}
        print("sealed actor",sid,len(x),flush=True)
    freeze(out/"predictions.json",{"sessions":audit,"calibration_sha256":file_sha256(out/"calibration.json")})


def evaluate(source,v6,prior,out):
    cal=verify(prior,out)
    seal=sealed(out/"predictions.json")
    cfg,_,v7=cfgs()
    check(out/"calibration.json",seal["calibration_sha256"])
    _,records=read_samples(source,v6,{"training","calibration","evaluation"},True)
    result={}
    for sid,r in records.items():
        f=out/"actor"/f"{sid}.npz";j=f.with_suffix(".json")
        check(f,seal["sessions"][sid]["npz"]);check(j,seal["sessions"][sid]["json"])
        d=sealed(j)
        x,_=measured_frame(r,v7)
        result[sid]={"edges":diagnostics_anchor(x,r,d["anchor_comparisons"],None,v7),
                     "role":r["row"]["role"],"anatomy":r["row"]["anatomy"]}
        with np.load(f,allow_pickle=False) as archive:
            np.testing.assert_array_equal(r["xyz"],archive["xyz_mm"])
            for arm,note in d["arms"].items():
                a={k.split("__")[1]:archive[k] for k in archive.files if k.startswith(arm+"__")}
                q=score(r,restore(note),a,v7)
                if sid in cal["results"]:
                    assert q["lumbar_joint"]==cal["results"][sid][arm]["lumbar_joint"]
                result[sid][arm]=q
        print("scored",sid,[(arm,q["lumbar_joint"]["correct"]) for arm,q in result[sid].items() if arm in d["arms"]],flush=True)
    freeze(out/"evaluation.json",json_value({"selected":cal["selected"],"sessions":result,
                 "calibration_sha256":file_sha256(out/"calibration.json"),
                 "predictions_sha256":file_sha256(out/"predictions.json")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","v51","v6","old","parent","prior","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    calibrate(a.source,a.v51,a.v6,a.old,a.parent,a.prior,a.out)
    infer(a.source,a.v6,a.old,a.prior,a.out)
    evaluate(a.source,a.v6,a.prior,a.out)
