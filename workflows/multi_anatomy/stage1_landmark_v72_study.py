"""Freeze direct counting before joining the retrospective reference labels."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v5_model import locations_for_robustness
from .stage1_landmark_v6_data import check, read_samples, sealed
from .stage1_landmark_v6_evaluate import TARGETS
from .stage1_landmark_v6_train import freeze
from .stage1_landmark_v7_study import (
    PROTOCOL as V7, measured_frame, outputs, json_value, predict, reference, restore,
)
from .stage1_landmark_v71_study import (
    PROTOCOL as V71, diagnostics_anchor, inputs, observed, quality, relative_arrays,
    relative_stability, verify as verify_v71,
)
from .stage1_landmark_v72 import decode
from .stage1_landmark_v72_controls import ARMS as LEGACY, legacy

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v7_2/protocol.json")
HERE = Path(__file__).parent
CODE = (PROTOCOL, HERE/"stage1_landmark_v72.py", HERE/"stage1_landmark_v72_controls.py", Path(__file__))


def cfgs():
    return read_json(PROTOCOL), read_json(V71), read_json(V7)


def stable_files(old,parent,out):
    previous=verify_v71(old,parent)
    controls=sealed(out/"controls.json")
    check(parent/"calibration.json",controls["parent_calibration_sha256"])
    check(HERE/"stage1_landmark_v72_controls.py",controls["code_sha256"])
    parent_seal=sealed(parent/"predictions.json")
    check(parent/"predictions.json",sealed(parent/"evaluation.json")["predictions_sha256"])
    return previous,controls,parent_seal


def load_case(old, seal, sid, record,v71,v7):
    p=inputs(old,seal,sid,record)
    x,o=measured_frame(record,v7)
    rr,aa=observed(x,p,v71,v7)
    return x,o,p,rr,aa


def fit_arm(x,p,rr,aa,fit,cfg,v71,v7,arm):
    if arm in LEGACY:
        return legacy(x,rr,aa,fit,v7,v71,arm)
    return decode(x,p["R2-61"],rr,aa,fit,cfg,v71,v7,arm)


def slot_audit(r,rel):
    l,_,_,lum,_,_=reference(r)
    known = Counter()
    rows=[]
    for i in np.unique(rel[rel>0]):
        owners=Counter(l[lum&(rel==i)].tolist())
        num=sum(owners.values())
        pair=owners.most_common(1)
        owner=pair[0][0] if pair and num>=6 and pair[0][1]>.5*num else None
        if owner is not None:
            known[owner]+=1
        rows.append({"relative":int(i),"measured":int((rel==i).sum()),"verified":num,
                     "owner":owner,"owner_counts":dict(owners)})
    reference_owners=sorted({int(k) for k in l[lum] if np.sum(lum&(l==k))>=6})
    return {"rows":rows,"mapped":sum(known.values()),"duplicate_slots":sum(v-1 for v in known.values()),
            "missing_owners":sorted(set(reference_owners)-set(known)),
            "reference_owners":reference_owners,"unresolved_slots":sum(q["owner"] is None for q in rows)}


def metrics(r,d,a,v7,detail=True):
    q=quality(r,d,a,v7,detail)
    rel=relative_arrays(a,d)
    q["owner_slots"]=slot_audit(r,rel)
    l,p,s,lum,_,_=reference(r)
    for name,n,k in TARGETS:
        m=(r["owner_level"]==n)&(p==k)&(s==1)&lum
        a0=a["level"]
        q["target_decomposition"][name].update(
            wrong_level=int((m&(a0>0)&(l!=a0)).sum()),unassigned_level=int((m&(a0==0)).sum()))
    t=d.get("sequence_trace")
    if t is not None:
        excluded=[d["regions"][i]["vertices"] for i in t["excluded_regions"]]
        u=np.concatenate(excluded) if excluded else np.empty(0,int)
        caudal=[d["regions"][i]["vertices"] for i in t["unresolved_caudal_regions"]]
        b=np.concatenate(caudal) if caudal else np.empty(0,int)
        q["sequence_flow"]={
            "initial_primary":d["primary"],"initial_count":len(t["initial_positions_mm"]),
            "complementary_matches":t["complementary_matches"],"inserted":len(t["insertions"]),
            "near_duplicate_primary":len(t["duplicate_primary_regions"]),
            "duplicates_rejected":len(t["duplicate_observations"]),
            "excluded_regions":len(excluded),"excluded_vertices":len(u),
            "excluded_verified_lumbar":int(lum[u].sum()),
            "excluded_verified_sacrum":int((r["instance"][u]==-2).sum()),
            "caudal_withheld_regions":len(caudal),"caudal_withheld_verified_lumbar":int(lum[b].sum()),
            "ambiguous_gaps":len(t["ambiguous_gaps"]),"final_positions":len(d["relative_positions_mm"]),
        }
        q["start_evidence"]=d["start_evidence"]
    return q


def gate(q,requirements):
    j=q["lumbar_joint"]
    return bool((j["all_accuracy"] or 0.)>=requirements["lumbar_joint_all"] and
                (j["assigned_accuracy"] or 0.)>=requirements["lumbar_joint_assigned"] and
                q["correct_joint_levels"]>=requirements["numbered_levels"] and q["starting_validated"])


def calibrate(source,v6,old,parent,out):
    cfg,v71,v7=cfgs()
    previous,controls,_=stable_files(old,parent,out)
    fit=previous["fit"]
    seal=sealed(old/"predictions.json")
    _,r=read_samples(source,v6,{"training","calibration"},True)
    result={}
    for sid,row in r.items():
        x,_,p,rr,aa=load_case(old,seal,sid,row,v71,v7)
        result[sid]={}
        for arm in cfg["arms"]:
            d=fit_arm(x,p,rr,aa,fit,cfg,v71,v7,arm)
            result[sid][arm]=metrics(row,d,outputs(len(x),d),v7)
        print("development",sid,[(k,q["lumbar_joint"]["correct"],q["sequence_flow"]["final_positions"])
                                  for k,q in result[sid].items()],flush=True)
    c=result["s1365"]
    ranking=sorted(cfg["selection"],key=lambda k:(gate(c[k],v71["gate"]),
            c[k]["lumbar_joint"]["correct"],c[k]["lumbar_joint"]["assigned_accuracy"] or 0.,
            -c[k]["owner_slots"]["duplicate_slots"],-len(c[k]["owner_slots"]["missing_owners"])),reverse=True)
    item = {"selected":ranking[0],"ranking":ranking,"results":result,"fit":fit,
            "calibration_gate_passed":gate(c[ranking[0]],v71["gate"]),
            "code_sha256":{t.name:file_sha256(t) for t in CODE},
            "model_a_sha256":previous["model_a_sha256"],"semantic_sha256":previous["semantic_sha256"],
            "protocol_sha256":file_sha256(PROTOCOL),"algorithm_sha256":file_sha256(CODE[1]),
            "parent_sha256":file_sha256(parent/"calibration.json"),"controls_sha256":file_sha256(out/"controls.json")}
    freeze(out/"calibration.json",json_value(item))
    print("selected",item["selected"],"gate",item["calibration_gate_passed"],flush=True)


def verify(parent,out):
    x=sealed(out/"calibration.json")
    for f in CODE:
        check(f,x["code_sha256"][f.name])
    check(parent/"calibration.json",x["parent_sha256"])
    check(out/"controls.json",x["controls_sha256"])
    return x


def perturb(x,p,rr,aa,r,fit,cfg,v71,v7,arm,base,v51,models):
    records={}
    original=np.arange(len(x))
    for k,name in ((0,"remove_TP"),(1,"remove_SAP")):
        eligible=[q for q in base["regions"] if q["part"]==k and q["relative"]>0 and
                  any(z["part"]<3 and z["part"]!=k and z["relative"]==q["relative"] for z in base["regions"])]
        if eligible:
            big=max(eligible,key=lambda q:len(q["vertices"]))
            source_region=big["source_region"]
            remaining=[q for i,q in enumerate(rr) if i!=source_region]
            records[name]={"indices":original,"removed_source_region":source_region,"removed_position":big["relative"],
                           "decision":decode(x,p["R2-61"],remaining,aa,fit,cfg,v71,v7,arm)}
    band=locations_for_robustness(r["xyz"],r["lane"],v7["robustness_seed"])["missing_band"]
    variants={"missing_band":band}
    a=aa["historic"]
    if a["valid"]:
        keep=np.ones(len(x),dtype=bool)
        idx=a["vertices"]
        keep[idx[x[idx,0]>=a["s"]-10]]=False
        variants["incomplete_cranial_sacrum"]=(r["xyz"][keep],np.flatnonzero(keep))
    for name,(xyz,idx) in variants.items():
        estimates={key:predict(v51,key,xyz,models) for key in p}
        new_x,_=measured_frame({"xyz":xyz},v7)
        new_rr,new_aa=observed(new_x,estimates,v71,v7)
        records[name]={"indices":idx,"decision":decode(new_x,estimates["R2-61"],new_rr,new_aa,fit,cfg,v71,v7,arm)}
    return records


def infer(source,v51,v6,old,parent,out):
    cfg,v71,v7=cfgs()
    cal=verify(parent,out); arm=cal["selected"]
    _,_,parent_seal=stable_files(old,parent,out)
    seal=sealed(old/"predictions.json")
    _,records=read_samples(source,v6,{"training","calibration","evaluation"},False)
    dst=out/"actor"; dst.mkdir(exist_ok=True)
    rows={}; models={}
    for sid,r in records.items():
        x,o,p,rr,aa=load_case(old,seal,sid,r,v71,v7)
        arr={}; decisions={}
        f=parent/"actor"/f"{sid}.npz"
        check(f,parent_seal["sessions"][sid]["npz"])
        with np.load(f,allow_pickle=False) as frozen:
            frozen_side=frozen["B0__side"]
            for method in (*LEGACY,*cfg["arms"]):
                d=fit_arm(x,p,rr,aa,cal["fit"],cfg,v71,v7,method)
                a=outputs(len(x),d)
                # When subdivisions occur, each child's side uses the unchanged V7 line.
                if not any(q.get("subdivided") for q in d["regions"]):
                    np.testing.assert_array_equal(a["side"],frozen_side)
                if method=="A0":
                    for k,val in a.items():
                        np.testing.assert_array_equal(val,frozen["B0__"+k])
                a["relative"]=relative_arrays(a,d)
                arr.update({method+"__"+k:v for k,v in a.items()})
                decisions[method]=d
        fn=dst/f"{sid}.npz"; j=fn.with_suffix(".json")
        np.savez_compressed(fn,xyz_mm=r["xyz"],vertex_index=np.arange(len(x)),**arr)
        freeze(j,json_value({"arms":decisions,"anchor_comparisons":aa,"origin_mm":o,"cloud_sha256":r["row"]["cloud_sha256"]}))
        note={"npz":file_sha256(fn),"json":file_sha256(j)}
        if r["row"]["role"]=="evaluation":
            ft=dst/f"{sid}_robustness.json"
            freeze(ft,json_value(perturb(x,p,rr,aa,r,cal["fit"],cfg,v71,v7,arm,decisions[arm],v51,models)))
            note["robustness"]=file_sha256(ft)
        rows[sid]=note
        print("sealed actor",sid,len(x),flush=True)
    freeze(out/"predictions.json",{"sessions":rows,"calibration_sha256":file_sha256(out/"calibration.json")})


def score(source,v6,old,parent,out):
    cfg,v71,v7=cfgs()
    cal=verify(parent,out); arm=cal["selected"]; active=sealed(out/"predictions.json")
    check(out/"calibration.json",active["calibration_sha256"])
    _,_,parent_seal=stable_files(old,parent,out)
    prior_eval=sealed(parent/"evaluation.json")
    _,records=read_samples(source,v6,{"training","calibration","evaluation"},True)
    data={}
    for sid,r in records.items():
        note=active["sessions"][sid]
        f=out/"actor"/f"{sid}.npz"; j=f.with_suffix(".json")
        check(f,note["npz"]);check(j,note["json"])
        d=sealed(j)
        assert d["cloud_sha256"]==r["row"]["cloud_sha256"]
        res={}
        with np.load(f,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["xyz_mm"],r["xyz"])
            for k,value in d["arms"].items():
                a={q.split("__")[1]:z[q] for q in z.files if q.startswith(k+"__")}
                res[k]=metrics(r,restore(value),a,v7)
                if sid=="s1365" and k in cfg["arms"]:
                    assert res[k]["lumbar_joint"]==cal["results"][sid][k]["lumbar_joint"]
            if "robustness" in note:
                nf=f.with_name(sid+"_robustness.json")
                check(nf,note["robustness"]); pert=sealed(nf)
                res["robustness"]={}
                for k,q in pert.items():
                    idx=np.asarray(q["indices"],dtype=int)
                    rec={name:(value if name=="row" else value[idx]) for name,value in r.items()}
                    dec=restore(q["decision"])
                    a=outputs(len(idx),dec)
                    s=metrics(rec,dec,a,v7,False)
                    before=z[arm+"__level"][idx]; after=a["level"]
                    rs=relative_stability(z[arm+"__relative"][idx],relative_arrays(a,dec))
                    s.update(retained=int((before>0).sum()),
                            changed=int(((before!=after)&(before>0)&(after>0)).sum()),
                            lost=int(((before>0)&(after==0)).sum()),relative_stability=rs)
                    if "removed_position" in q:
                        oldmask=z[arm+"__relative"]==q["removed_position"]
                        s["removed_position_vertices_with_absolute_level"]=int(np.sum(oldmask&(after>0)))
                    res["robustness"][k]=s
        pp=parent/"actor"/f"{sid}.npz"; pn=parent_seal["sessions"][sid]
        check(pp,pn["npz"]);check(pp.with_suffix(".json"),pn["json"])
        old_arm=prior_eval["b4"]
        with np.load(pp,allow_pickle=False) as parent_a:
            res["V71_owner_slots"]=slot_audit(r,parent_a[old_arm+"__relative"])
        res["role"]=r["row"]["role"]; res["anatomy"]=r["row"]["anatomy"]
        x,_=measured_frame(r,v7)
        res["edges"]=diagnostics_anchor(x,r,d["anchor_comparisons"],None,v7)
        data[sid]=res
        print("scored",sid,[(key,res[key]["lumbar_joint"]["correct"]) for key in (*LEGACY,*cfg["arms"])],flush=True)
    freeze(out/"evaluation.json",json_value({"sessions":data,"selected":arm,
          "predictions_sha256":file_sha256(out/"predictions.json"),
          "calibration_sha256":file_sha256(out/"calibration.json")}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","v51","v6","old","parent","out"):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    calibrate(a.source,a.v6,a.old,a.parent,a.out)
    infer(a.source,a.v51,a.v6,a.old,a.parent,a.out)
    score(a.source,a.v6,a.old,a.parent,a.out)
