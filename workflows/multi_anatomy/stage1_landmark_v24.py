"""Replay frozen G0 and audit the native and physical representation ceilings."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check,sealed
from .stage1_landmark_v8_audit import PROTOCOL as V8
from .stage1_landmark_v17 import decoder
from .stage1_landmark_v17_actor import fold_for
from .stage1_landmark_v17_data import V3,V139,archived_lineage,measured
from .stage1_landmark_v18 import PROTOCOL as V18,actor_source,inputs
from .stage1_landmark_v18_evaluate import fixed_correct
from .stage1_landmark_v134a_evaluate import perfect_mask
from .stage1_landmark_v81_data import emit,receipt
from .stage1_landmark_v91_decoder import decode
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v24_decoder import recovery,splitting,trace_g0
from .stage1_landmark_v24_metrics import (
    decomposition,embedding_quality,fixed_oracles,instance_reference,oracle,pairs_for,quality,semantics,
)

PROTOCOL = Path("experiments/multi_anatomy/stage1_model_b_v24/protocol.json")
REPS = ("R0","R1","R2")


def lock(out):
    file = out/"protocol_lock.json"
    files = (PROTOCOL,Path("workflows/multi_anatomy/stage1_landmark_v91_decoder.py"),
             *sorted(Path("workflows/multi_anatomy").glob("stage1_landmark_v24*.py")))
    # Reports and review code can evolve without modifying the scientific seal.
    files = [p for p in files if p.name in {PROTOCOL.name,"stage1_landmark_v91_decoder.py",
                "stage1_landmark_v24.py","stage1_landmark_v24_decoder.py","stage1_landmark_v24_metrics.py"}]
    if not file.exists():
        receipt(file,{"files":{str(p):file_sha256(p) for p in files}})
    for p,h in sealed(file)["files"].items():
        check(Path(p),h)


def lineage(root,out,v17,plan):
    data = {"archived_jlong":archived_lineage(root,plan),"splits":plan["splits"],"selected":{},
            "original_a":plan["archive_model_a"],"v3_a":plan["model_a"],"g0":decoder(root)}
    check(root/V139/"models"/"J-Long"/"J1"/"checkpoint.pt",data["archived_jlong"]["checkpoint"])
    for k,r in data["original_a"].items():
        check(Path(r["checkpoint"]),r["sha256"])
    for stage,a in data["v3_a"].items():
        check(root/V3/"fits"/stage/"A2"/"checkpoint.pt",a["checkpoint"])
        fit = sealed(v17/"fitting"/f"{stage}.json")
        selected = fit["selected"]
        m = fit["arms"][selected]
        check(v17/"fits"/stage/selected/"checkpoint.pt",m["checkpoint"])
        if (set(m["fit"])|set(m["inner"])|set(a["dependencies"]))&set(m["held"]):
            raise ValueError(f"Unexpected upstream fitting overlap for {stage}")
        data["selected"][stage] = {"arm":selected,"fit":m["fit"],"calibration":m["inner"],"held":m["held"],
                                  "checkpoint":m["checkpoint"],"updates":m["updates"],"exposure":m["exposure"]}
    receipt(out/"lineage.json",data)
    return data


def sources(root,v17,plan,sid,rep,archive,replay):
    p,card,arm = actor_source(root,v17,plan,sid,rep)
    old,metrics = replay["actor"],replay["metrics"]
    if Path(old["folder"])!=p or old["arm"]!=arm or card["model_b"]!=old["model_b"]:
        raise ValueError("Checkpoint or selected arm differs from the V18 control")
    prediction = npz(p/"prediction.npz")
    raw,fused,mapping = measured(Path(card["reconstruction_dir"]))
    for actual,want in ((prediction["xyz_mm"],fused["xyz_mm"]),(prediction["raw_to_fused"],mapping),
                        (prediction["vertex_index"],archive[f"{arm}_vertex_index"])):
        np.testing.assert_array_equal(actual,want)
    owner,part,side = (archive[f"{arm}_reference_{k}"] for k in ("level","part","side"))
    ref = {"owner":owner,"part":part,"side":side,"qualified":(owner>0)&np.isin(part,(0,1,2))}
    idx = archive[f"{arm}_fixed_index"]
    d,k = cKDTree(prediction["xyz_mm"]).query(archive["xyz"])
    np.testing.assert_array_equal(idx,np.where(d<=2.,k,-1))
    good = fixed_correct(prediction,archive,idx,prediction["level"])
    np.testing.assert_array_equal(good,archive[f"{arm}_fixed_correct"])
    if int(good.sum())!=metrics["fixed_full"] or int((good&(archive["part"]<3)).sum())!=metrics["fixed_lumbar"]:
        raise ValueError("Fixed identity did not reproduce")
    return prediction,ref,idx,raw,p,card


def perfect_routing(pred,ref,g0,factor):
    p = pred["probability"].copy()
    used = np.flatnonzero(np.isin(ref["part"],(0,1,2,3)))
    new = ref["part"][used]
    old = p[used].argmax(1)
    a,b = p[used,new].copy(),p[used,old].copy()
    p[used,new],p[used,old] = b,a
    if not np.array_equal(p[used].argmax(1),new):
        raise ValueError("Tied probability requires an explicit qualified semantic route")
    result = decode(pred["xyz_mm"],p,g0,factor,embedding=pred["embedding"])
    return p.argmax(1),result["membership"]


def audit_case(root,out,v17,plan,sid,cfg):
    started = perf_counter()
    decode_cfg = decoder(root)
    g0,factor = decode_cfg["decoder"],decode_cfg["decoder_factor"]
    evaluator = sealed(root/cfg["reference_v18"]/"evaluator"/f"{sid}.json")
    path = v17/"evaluation"/f"{sid}.npz"
    check(path,evaluator["reference_sha256"])
    archive = npz(path)
    v8 = read_json(V8)
    rows,arrays = {},{}
    matched = None
    for rep in REPS:
        control = {"actor":sealed(root/cfg["reference_v18"]/"actor"/rep/f"{sid}.json"),
                   "metrics":evaluator["arms"][rep]["metrics"]}
        pred,ref,idx,raw,archive_folder,card = sources(root,v17,plan,sid,rep,archive,control)
        if matched is not None and rep=="R2":
            for key,value in matched["pred"].items():
                np.testing.assert_array_equal(pred[key],value)
            for key,value in matched["ref"].items():
                np.testing.assert_array_equal(ref[key],value)
            np.testing.assert_array_equal(idx,matched["index"])
        trace = trace_g0(pred,g0,factor)
        summary,lev,correct = decomposition(pred,ref,trace,cfg)
        reference = perfect_mask(pred,{"part":ref["part"],"owner":ref["owner"],"lumbar":ref["owner"]>0,"truth":ref["owner"]})
        np.testing.assert_array_equal(correct,reference.mask)
        if [summary["qualified"],summary["oracle"]] != [control["metrics"]["qualified"],control["metrics"]["O1"]]:
            raise ValueError(f"Native V18 oracle differs {sid} {rep}")
        truth,refs = instance_reference(pred,ref,raw,v8)
        quality0 = quality(pred,pred["membership"],ref,truth,refs,cfg,v8)
        pairs = matched["pairs"] if rep=="R2" else pairs_for(pred["xyz_mm"],ref,refs,cfg)
        part1,member1 = perfect_routing(pred,ref,g0,factor)
        level1,mask1 = oracle(member1,ref["owner"],ref["qualified"])
        qualified = ref["qualified"]
        side_ok = ref["side"]>=0
        fixed0 = fixed_oracles(pred,ref,archive,idx,pred["membership"],lev)
        fixed1 = fixed_oracles({**pred,"semantic":part1},ref,archive,idx,member1,level1)
        result = {"native":summary,"semantic":semantics(pred,ref),
                  "quality":quality0,"embedding":embedding_quality(pred,refs,truth,pairs,cfg),
                  "oracles":{"O0":int(correct.sum()),"O1":int(mask1.sum()),"O2":int(correct.sum())+summary["mixed"],
                             "O3":int(correct.sum())+summary["unclustered"],"O4":int(qualified.sum()),
                             "O4_part":int(qualified.sum()),"O4_joint":int((qualified&side_ok).sum()),
                             "O1_recovery":int((mask1&~correct).sum()),"O1_damage":int((correct&~mask1).sum())},
                  "fixed":fixed0,"fixed_routing":fixed1,"archived":control["metrics"],"model_b":card["model_b"],
                  "model_a":control["actor"]["model_a"],"folder":str(archive_folder),"prediction_sha256":card["sha256"],
                  "route":fold_for(plan,sid)}
        rows[rep] = result
        arrays.update({f"{rep}_{k}":v for k,v in {**ref,"oracle":correct,"oracle_level":lev,"instance":truth,
                       "routing":trace["routing"],"basin_fate":trace["basin_fate"],"v24_semantic":pred["semantic"],
                       "member":pred["membership"],"fixed_index":idx}.items()})
        if rep=="R1":
            matched = {"pred":{k:pred[k] for k in ("xyz_mm","vertex_index","raw_to_fused")},
                       "ref":ref,"index":idx,"pairs":pairs}
        if rep=="R2":
            recovered,_ = recovery(pred,g0,factor,pred["membership"],cfg)
            attached = qualified & (recovered>=0) & (pred["membership"]<0)
            dominant = {int(i):int(lev[pred["membership"]==i][0]) for i in np.unique(recovered[attached])}
            result["recoverable_qualified_diagnostic"] = int(attached.sum())
            result["recoverable_correct_diagnostic"] = sum(dominant[recovered[i]]==ref["owner"][i] and
                                                           pred["semantic"][i]==ref["part"][i] for i in np.flatnonzero(attached))
    x,y = (arrays[f"{r}_oracle"] for r in ("R1","R2"))
    q = arrays["R2_qualified"]
    transitions = {"both":int((x&y).sum()),"R1_only":int((x&~y).sum()),"R2_only":int((~x&y).sum()),
                   "neither":int((q&~x&~y).sum()),"tied_level_rule":"L1 before L2 before L3 before L4 before L5"}
    arrays_sha = emit(out/"evaluator"/f"{sid}.npz",**arrays)
    receipt(out/"evaluator"/f"{sid}.json",{"sid":sid,"cohort":plan["cases"][sid]["cohort"],"reps":rows,
            "shared":transitions,"arrays_sha256":arrays_sha,"reference_sha256":evaluator["reference_sha256"],
            "lock":file_sha256(out/"protocol_lock.json"),"seconds":perf_counter()-started})
    print(sid,{rep:[r["native"][k] for k in ("oracle","unclustered","mixed")] for rep,r in rows.items()},flush=True)


def decoder_case(root,out,v17,plan,sid,cfg,gate):
    folder, card, _ = actor_source(root,v17,plan,sid,"R2")
    pred = npz(folder/"prediction.npz")
    g0 = decoder(root)
    factor,cfg0 = g0["decoder_factor"],g0["decoder"]
    trace = trace_g0(pred,cfg0,factor)
    candidates = {"G0":pred["membership"]}
    actions = {}
    for arm in ("G1","G2"):
        if arm in gate["arms"]:
            candidates[arm],actions[arm] = splitting(pred,trace,cfg0,factor,cfg,arm)
    if "G3" in gate["arms"]:
        candidates["G3"],actions["G3"] = recovery(pred,cfg0,factor,pred["membership"],cfg)
    if "G4" in gate["arms"]:
        candidates["G4"],actions["G4"] = recovery(pred,cfg0,factor,candidates["G1"],cfg)
    actor = out/"decoder"/"actor"/f"{sid}.npz"
    h = emit(actor,vertex_index=pred["vertex_index"],**candidates)
    receipt(actor.with_suffix(".json"),{"sha256":h,"source":card["sha256"],"actions":actions,
                "d28_gate":file_sha256(out/"decoder_gate.json")})
    # Audit labels are opened only after the measured-only outputs are sealed.
    row = sealed(out/"evaluator"/f"{sid}.json")
    route = row["reps"]["R2"]
    path = v17/"evaluation"/f"{sid}.npz"
    check(path,row["reference_sha256"])
    archive = npz(path)
    raw,_,_ = measured(Path(sealed(folder/"actor.json")["reconstruction_dir"]))
    data_path = out/"evaluator"/f"{sid}.npz"
    check(data_path,row["arrays_sha256"])
    data = npz(data_path)
    ref = {k:data[f"R2_{k}"] for k in ("owner","part","side","qualified")}
    v8 = read_json(V8)
    truth,refs = instance_reference(pred,ref,raw,v8)
    scores = {}
    for name,x in candidates.items():
        lev,good = oracle(x,ref["owner"],ref["qualified"])
        stats = quality(pred,x,ref,truth,refs,cfg,v8)
        fixed = fixed_oracles(pred,ref,archive,data["R2_fixed_index"],x,lev)
        n = int(good.sum())
        dropped = int((ref["qualified"]&(x<0)).sum())
        scores[name] = {"oracle":n,"unclustered":dropped,"mixed":int(ref["qualified"].sum())-n-dropped,
                        "quality":stats,"fixed":fixed}
    receipt(out/"decoder"/"evaluator"/f"{sid}.json",{"sid":sid,"cohort":row["cohort"],"scores":scores,
                "actor_sha256":h,"native":route["native"]["qualified"]})
    print(sid,{k:r["oracle"] for k,r in scores.items()},flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("lock","audit","decode"))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    a = p.parse_args()
    lock(a.out)
    _,v17,plan = inputs(a.root,V18)
    if a.action=="lock":
        lineage(a.root,a.out,v17,plan)
    else:
        cfg = read_json(PROTOCOL)
        cases = sorted(plan["cases"])[a.shard::a.workers]
        if a.action=="audit":
            for sid in cases:
                audit_case(a.root,a.out,v17,plan,sid,cfg)
        else:
            gate = sealed(a.out/"decoder_gate.json")
            if not gate["arms"]:
                print("Decoder gate closed",flush=True)
            else:
                for sid in cases:
                    decoder_case(a.root,a.out,v17,plan,sid,cfg,gate)
