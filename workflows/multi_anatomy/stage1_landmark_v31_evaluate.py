"""Evaluate sealed V31 actor maps and lock arms on inner validation only."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v19_evaluate import boot, write_csv
from .stage1_landmark_v24_metrics import instance_reference, oracle, quality
from .stage1_landmark_v26 import phase_cases, targets, upstream
from .stage1_landmark_v29_evaluate import candidate_oracle, reference
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v29_metrics import compare_fixed, diagnostics, fields, preservation
from .stage1_landmark_v30_evaluate import embed_diagnostic, fixed_cluster_level, semantic, v24_config
from .stage1_landmark_v31_data import PROTOCOL, load
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz


def fixed_index(xyz, archive):
    dist, near = cKDTree(xyz).query(archive["xyz"])
    return np.where(dist <= 2., near, -1)


def native_lumbar(owner, part):
    return (owner > 0) & np.isin(part, (0, 1, 2))


def stage_rows(out, phase, fold, sid):
    for f in sorted((out/"actors"/phase/fold/sid).glob("*.json")):
        yield f, sealed(f)


def shape_metrics(p, native, raw, member):
    v24, v8 = v24_config()
    lookup, instances = instance_reference(p, native, raw, v8)
    return quality(p, member, native, lookup, instances, v24, v8)


def evaluate(root, out, v17, plan, phase, fold, sid):
    archive, pin = reference(v17, sid)
    lumbar = archive["part"] < 3
    views, all_masks, details = {}, {}, {}
    capacity = {}
    rows = list(stage_rows(out, phase, fold, sid))
    if not rows:
        raise ValueError(f"No sealed actors for {phase}/{fold}/{sid}")
    if phase == "held":
        last = out.parent/"sonogym-v30"/"evaluator"
        for label, model, side in (("E0", "E0", "original"), ("E0+S1", "E0", "S1"),
                                   ("V30Primary+S1", "Selected", "S1"), ("V30JLong+S1", "JLong", "S1")):
            path = last/model/fold/f"{sid}.npz"
            stamp = sealed(path.with_suffix(".json"))
            check(path, stamp["arrays"])
            a = npz(path)
            views[label] = {**stamp["views"][side], "candidate": stamp["candidate"]["unrestricted"]["joint"] if side=="S1" else None,
                            "fixed_cluster": stamp["candidate"]["fixed_cluster_id"] if side=="S1" else None}
            all_masks[label] = (a[side], a["fixed_index"] >= 0)
        control = out/"controls"/f"{sid}.npz"
        r = sealed(control.with_suffix(".json"))
        check(control, r["arrays"])
        p = npz(control)
        ix = fixed_index(p["xyz_mm"], archive)
        a = npz(last/"E0"/fold/f"{sid}.npz")
        details["controls"] = r["controls"]["Selected"]
        for side in ("original", "S0", "S1", "S2", "consensus"):
            k = f"Official-{side}"
            m, q, seen = diagnostics(ix, fields(p["part"],p["level"],p[side]), p["member"], archive)
            if side == "original":
                np.testing.assert_array_equal(q, a["official"])
            if np.array_equal(ix,archive["E0_fixed_index"]):
                owner0=archive["E0_reference_level"]
                valid=native_lumbar(owner0, archive["E0_reference_part"])
                m.update(native=int((valid&(p["level"]==owner0)).sum()),native_den=int(valid.sum()))
            views[k] = m
            all_masks[k] = q, seen

    for path, row in rows:
        array = path.with_suffix(".npz")
        check(array, row["arrays"])
        a = npz(array)
        d = Path(row["actor_source"])
        check(d/"actor.json", row["actor_sha256"])
        card = sealed(d/"actor.json")
        check(d/"prediction.npz", card["sha256"])
        p = npz(d/"prediction.npz")
        xyz = p["xyz_mm"]
        cloud = Path(card["reconstruction_dir"])
        raw, fused, mapping = measured(cloud)
        np.testing.assert_array_equal(fused["xyz_mm"], xyz)
        np.testing.assert_array_equal(mapping, p["raw_to_fused"])
        np.testing.assert_array_equal(a["member"], p["membership"])
        index = fixed_index(xyz, archive)
        if phase == "held":
            route = sealed(v17/"fitting"/f"{fold}.json")["selected"]
            np.testing.assert_array_equal(index, archive[f"{route}_fixed_index"])
            native = {"owner": archive[f"{route}_reference_level"], "part": archive[f"{route}_reference_part"],
                      "side": archive[f"{route}_reference_side"]}
        else:
            native, _ = targets(v17, fold, sid, "D1", cloud)
        owner = native["owner"]
        nq = native["qualified"] = native_lumbar(owner, native["part"])
        _, clustered = oracle(a["member"], owner, nq)
        side = a["S1"]
        label = path.stem
        for name in ("S0", "S1", "S2", "consensus"):
            k = label if name == "S1" else f"{label}-{name}"
            c, mask, seen = diagnostics(index, fields(p["semantic"], p["level"], a[name]), p["membership"], archive)
            views[k] = {**c, "native": int((nq & (p["level"] == owner)).sum()), "native_den": int(nq.sum()),
                        "fixed_cluster": fixed_cluster_level(p, a[name], archive, index)}
            all_masks[k] = mask, seen
        m = views[label]
        if phase == "held" or row["epoch"] == 12:
            m["candidate"] = candidate_oracle({**p, "side": side}, archive, index, card["inventory"])
            if not m["lumbar"] <= m["candidate"] <= m["perfect_level"]:
                raise ValueError((sid, label, m["lumbar"], m["candidate"], m["perfect_level"]))
        m["native_oracle"] = int(clustered.sum())
        m["unclustered"] = int((nq & (a["member"] < 0)).sum())
        m["mixed"] = int((nq & (a["member"] >= 0) & ~clustered).sum())
        m["seconds"] = row["seconds"]
        if phase == "held" or row["partition_test"] or row["arm"] == "B0":
            instance = shape_metrics(p, native, raw, a["member"])
        else:
            instance = {}
        details[label] = {"checkpoint":row["checkpoint"], "actor_sha256":row["actor_sha256"],
                          "semantics":semantic(p, native["part"]), "instance":instance,
                          "anchor":card["numbering"]["anchor"], "candidates":len(card["inventory"])}
        if phase == "held":
            details[label]["embedding"] = embed_diagnostic(p,raw,native)
            cover = np.zeros(len(index),bool)
            pool=[]
            for z in card["inventory"]:
                lv=point_labels(a["member"],{int(i):v for i,v in z["completed"].items()})
                if z.get("point_sha256")!=point_signature(p["vertex_index"],lv):
                    raise ValueError("Arm-local candidate fingerprint mismatch")
                ok=compare_fixed(index,fields(p["semantic"],lv,side),archive)[-1]
                cover |= ok
                pool.append({"id":z["identity"],"rank":z["rank"],"score":z["score"],
                             "native":int((nq&(lv==owner)).sum()),"joint":int((ok&lumbar).sum()),
                             "p2":card["p2"].get(str(z["identity"]),{}).get("reason")})
            details[label].update(pool=pool,emitted=card["selected_id"],
                pool_maxima={k:max((z[k] for z in pool),default=0) for k in ("native","joint")},
                sacrum={"qualified":int((native["part"]==3).sum()),
                        "lumbar_cluster_admission":int(((native["part"]==3)&(a["member"]>=0)).sum()),
                        "anchor_valid":card["numbering"]["anchor"]["valid"],"anchor_s":card["numbering"]["anchor"].get("s")})
            capacity[label]=(cover,seen)
        if row["partition_test"]:
            refined = {**p,"membership":a["refined"]}
            details[label]["refinement"] = {"actions":row["partition_test"],
                "instance":shape_metrics(p,native,raw,a["refined"]),
                "fixed_cluster":fixed_cluster_level(refined,side,archive,index)}
    compare = {}
    baselines = ["B0-12"] if phase == "inner" else ["B0-12", "Official-original", "E0", "E0+S1"]
    for label, (mask, seen) in all_masks.items():
        compare[label] = {b:preservation(mask, all_masks[b][0], seen & all_masks[b][1], lumbar) for b in baselines}
    for name,(cover,seen) in capacity.items():
        details[name]["pointwise_candidate_union"]={
            b:preservation(cover,all_masks[b][0],seen&all_masks[b][1],lumbar) for b in baselines}
    dest = out/"evaluation"/phase/fold/f"{sid}.json"
    digest = emit(dest.with_suffix(".npz"), **{n:mask for n,(mask,_) in all_masks.items()})
    receipt(dest, {"sid":sid,"fold":fold,"cohort":plan["cases"][sid]["cohort"],
                   "reference_sha256":pin,"arrays":digest,"views":views,"preservation":compare,"details":details})
    print(phase, fold, sid, {n:v["lumbar"] for n,v in views.items() if n in ("Official-S1","B0-12") or n.startswith(("B1","B2")) and n.count("-")==1}, flush=True)


def load_evaluation(out, plan, phase):
    return [sealed(out/"evaluation"/phase/f/f"{s}.json") for f,s in phase_cases(plan,"fitting" if phase=="inner" else "held")]


def mean_by_anatomy(rows, new, old):
    grouped = defaultdict(list)
    for r in rows:
        a,b = [r["views"][k] for k in (new,old)]
        grouped[r["sid"]].append((a["lumbar"]-b["lumbar"])/b["lumbar_den"])
    return [float(np.mean(d)) for d in grouped.values()]


def select(out, plan, cfg):
    rows = load_evaluation(out,plan,"inner")
    names = [n for n in rows[0]["views"] if n.startswith(("B1-","B2-","B3-","B3Geometry-")) and n.count("-")==1]
    checks = {}
    for name in names:
        d = mean_by_anatomy(rows,name,"B0-12")
        p = [r["preservation"][name]["B0-12"] for r in rows]
        preserve = {}
        for scope in ("full","lumbar"):
            keep = sum(t[scope]["preserved"] for t in p)
            lost = sum(t[scope]["damaged"] for t in p)
            preserve[scope] = keep/max(1,keep+lost)
        ci = boot([(v,1) for v in d],cfg)
        capacity = sum(r["views"][name]["fixed_cluster"]-r["views"]["B0-12"]["fixed_cluster"] for r in rows)
        gate = ci[0] > 0 and min(preserve.values()) >= cfg["minimum_selected_preservation"] and capacity >= 0
        checks[name] = {"macro_delta":float(np.mean(d)),"ci":ci,"preservation":preserve,
                        "fixed_cluster_delta":capacity,"pass":gate}
    best = max(names,key=lambda k:(checks[k]["pass"], checks[k]["macro_delta"], checks[k]["fixed_cluster_delta"],k))
    variant, epoch = best.split("-")
    receipt(out/"selection.json", {"representation":variant,"pass":int(epoch),"eligible":checks[best]["pass"],
               "reason":"Best inner joint accuracy after eligibility ordering. Failed gates permit diagnostic evaluation only.",
               "inner":checks,"side_policy":"S1","instance_refinement":False,"relation_verifier":False,"sequence":False,
               "observation_gate":file_sha256(out/"observation_gate.json"),
               "protocol":file_sha256(PROTOCOL),"fold_count":len(set(x["fold"] for x in rows)),
               "unique_inner_anatomies":len(set(x["sid"] for x in rows))})
    print("Locked",variant,epoch,checks[best],flush=True)


def summarize(out,plan,cfg):
    rows = load_evaluation(out,plan,"held")
    metrics = ("matched","part","side","level","part_side","lumbar","lumbar_den","full","full_den",
               "native","native_den","perfect_level","fixed_cluster","candidate","native_oracle","unclustered","mixed")
    flat = []
    for r in rows:
        for name,v in r["views"].items():
            info = r["details"].get(name,{})
            flat.append({"sid":r["sid"],"cohort":r["cohort"],"fold":r["fold"],"configuration":name,
                         **{k:v.get(k) for k in metrics},
                         **{f"instance_{k}":info.get("instance",{}).get(k)
                            for k in ("reference","matched_50","matched_75","fragmented","merged","clusters","tiny")}})
    cohort = []
    preserve = []
    for bucket in ("D28","calibration","retrospective","all"):
        selected = [r for r in rows if bucket=="all" or r["cohort"]==bucket]
        for name in rows[0]["views"]:
            subset = [r["views"][name] for r in selected]
            sample = np.sort([v["lumbar"]/v["lumbar_den"] for v in subset])
            stats = {k:sum(v[k] for v in subset) if all(v.get(k) is not None for v in subset) else None for k in metrics}
            cohort.append({"cohort":bucket,"configuration":name,**stats,"macro":float(sample.mean()),
                           "worst":float(sample.min()),"median":float(np.median(sample)),
                           "lower_quartile":float(sample[:int(np.ceil(len(sample)/4))].mean()),
                           "above_90":int((sample>.90).sum()),"below_20":int((sample<.20).sum())})
            for old in selected[0]["preservation"][name]:
                left = mean_by_anatomy(selected,name,old)
                for scope in ("full","lumbar"):
                    changes = [r["preservation"][name][old][scope] for r in selected]
                    gain, loss, keep = [sum(d[k] for d in changes) for k in ("gained","damaged","preserved")]
                    preserve.append({"cohort":bucket,"configuration":name,"baseline":old,"scope":scope,
                                     "gain":gain,"damage":loss,"preserved":keep,"preservation":keep/max(1,keep+loss),
                                     "paired_joint_ci":boot([(d,1) for d in left],cfg),
                                     "new_catastrophe":sum(r["views"][old]["lumbar"]*5>=r["views"][old]["lumbar_den"] and
                                         r["views"][name]["lumbar"]*5<r["views"][name]["lumbar_den"] for r in selected)})
    base = {r["configuration"]:r for r in cohort if r["cohort"]=="all"}
    for k,v in (("E0",19679),("E0+S1",23220),("V30Primary+S1",22617),("V30JLong+S1",22211)):
        if base[k]["lumbar"] != v or base[k]["lumbar_den"] != cfg["fixed_denominator"]:
            raise ValueError((k,base[k]["lumbar"],v))
    observations = []
    for r in rows:
        data, obs = load(out,"held",r["fold"],r["sid"])
        observations.append({"sid":r["sid"],"cohort":r["cohort"],**{k:obs[k] for k in ("frames","raw_hits","vertices","supported","multiple_lanes","distinct_segments","maximum_pixel_registration_error_mm")}})
    outdir = out/"results"
    outdir.mkdir(exist_ok=True)
    write_csv(outdir/"per_anatomy.csv",flat)
    write_csv(outdir/"per_cohort.csv",cohort)
    write_csv(outdir/"preservation.csv",preserve)
    receipt(outdir/"summary.json",{"cohort":cohort,"preservation":preserve,"observation":observations,"scenes":len(rows)})
    from .stage1_landmark_v31_diagnostics import diagnostics as report_diagnostics
    report_diagnostics(out,plan,rows,load_evaluation(out,plan,"inner"),flat,cohort,preserve,cfg)
    print([(d,z["lumbar"],z["above_90"]) for d,z in base.items()],flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("action",choices=("fit-score","select","score","summary"))
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    a = p.parse_args()
    cfg = read_json(PROTOCOL)
    v17, plan = upstream(a.root)
    if a.action == "select":
        select(a.out,plan,cfg)
    elif a.action == "summary":
        summarize(a.out,plan,cfg)
    else:
        phase = "inner" if a.action=="fit-score" else "held"
        for f,s in phase_cases(plan,"fitting" if phase=="inner" else "held")[a.shard::a.workers]:
            evaluate(a.root,a.out,v17,plan,phase,f,s)


if __name__ == "__main__":
    main()
