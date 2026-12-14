"""Verify published baselines and score actor seals on matching fixed domains."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v17_data import measured
from .stage1_landmark_v18_evaluate import fixed_correct
from .stage1_landmark_v164_actor import point_labels, point_signature
from .stage1_landmark_v26 import phase_cases, upstream
from .stage1_landmark_v81_data import emit, receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v29_data import BASELINES, PROTOCOL, legacy, verify_geometry
from .stage1_landmark_v29_metrics import compare_fixed, diagnostics, fields, preservation


def candidate_oracle(pred, archive, index, pool):
    best = 0
    side = pred["side"]
    for c in pool:
        level = point_labels(pred["membership"], {int(i):v for i,v in c["completed"].items()})
        if c.get("point_sha256") and point_signature(pred["vertex_index"], level) != c["point_sha256"]:
            raise ValueError("Baseline pool fingerprint differs")
        labels = fields(pred["semantic"], level, side)
        _, _, _, _, q, correct = compare_fixed(index, labels, archive)
        best = max(best, int((q & correct).sum()))
    return best


def reference(v17, sid):
    path = v17/"evaluation"/f"{sid}.npz"
    digest = sealed(path.with_suffix(".json"))["reference_sha256"]
    check(path, digest)
    return npz(path), digest


def baseline(root, out, v17, plan, fold, sid, cfg):
    archive, digest = reference(v17, sid)
    summary, masks = {}, {}
    xyz_cache = {}
    for name in BASELINES:
        pred, card, pool, arm, source = legacy(root, out, v17, plan, fold, sid, name)
        cloud = card["reconstruction_dir"]
        if cloud not in xyz_cache:
            _, fused, mapping = measured(Path(cloud))
            d, nearest = cKDTree(fused["xyz_mm"]).query(archive["xyz"])
            xyz_cache[cloud] = fused, mapping, np.where(d <= cfg["fixed_tolerance_mm"], nearest, -1)
        fused, mapping, index = xyz_cache[cloud]
        verify_geometry(pred, fused, mapping)
        np.testing.assert_array_equal(index, archive[f"{arm}_fixed_index"])
        np.testing.assert_array_equal(pred["vertex_index"], archive[f"{arm}_vertex_index"])
        labels = fields(pred["semantic"], pred["level"], pred["side"])
        metrics, correct, seen = diagnostics(index, labels, pred["membership"], archive)
        exact = fixed_correct(pred, archive, index, pred["level"])
        np.testing.assert_array_equal(exact, correct)
        if name in ("E0", "R2"):
            np.testing.assert_array_equal(correct, archive[f"{arm}_fixed_correct"])
        q = (archive[f"{arm}_reference_level"] > 0) & np.isin(archive[f"{arm}_reference_part"], (0,1,2))
        metrics.update(native=int((q & (pred["level"] == archive[f"{arm}_reference_level"])).sum()),
                       native_den=int(q.sum()), candidate_oracle=candidate_oracle(pred, archive, index, pool))
        summary[name] = {**metrics, "reference_arm":arm,"source":{k:v for k,v in source.items() if k != "landmark"}}
        masks.update({f"{name}_correct":correct, f"{name}_seen":seen})
    for name in BASELINES:
        summary[name]["vs_E0"] = preservation(masks[f"{name}_correct"], masks["E0_correct"],
                                               masks[f"{name}_seen"] & masks["E0_seen"], archive["part"] < 3)
    sha = emit(out/"baseline"/f"{sid}.npz", **masks)
    receipt(out/"baseline"/f"{sid}.json", {"sid":sid,"fold":fold,"cohort":plan["cases"][sid]["cohort"],
        "metrics":summary, "reference_sha256":digest,"arrays_sha256":sha})
    print(sid, {k:v["lumbar"] for k,v in summary.items()}, flush=True)


def baseline_summary(out, plan, cfg):
    rows = [sealed(out/"baseline"/f"{sid}.json") for _,sid in phase_cases(plan, "held")]
    for cohort, expected in cfg["denominators"].items():
        assert sum(r["metrics"]["R2"]["lumbar_den"] for r in rows if r["cohort"] == cohort) == expected
    for name, expected in cfg["baseline_lumbar"].items():
        found = sum(r["metrics"][name]["lumbar"] for r in rows)
        if found != expected:
            raise ValueError(f"Published {name} fixed joint total: expected {expected}, found {found}")
    for name in BASELINES:
        print(name, {k:sum(r["metrics"][name][k] for r in rows)
                     for k in ("matched", "part", "side", "part_side", "lumbar","native","partition_oracle")})
    receipt(out/"baseline_verified.json", {"scenes":len(rows),"domains":cfg["denominators"],
           "rows":{r["sid"]:file_sha256(out/"baseline"/f"{r['sid']}.json") for r in rows}})
    return rows



def select_frames(root, out, v17, plan, cfg):
    """Select a frame on inner scenes only. Archived level and part stay fixed."""
    from .stage1_landmark_v26 import same_a2
    from .stage1_landmark_v29_data import lock
    lock(out)
    rows = []
    for fold,sid in phase_cases(plan,"fitting"):
        actor = out/"fitting_actor"/"Selected"/fold/f"{sid}.npz"
        stamp = sealed(actor.with_suffix(".json"))
        check(actor,stamp["arrays_sha256"])
        check(out/"method_lock.json",stamp["method_lock"])
        a = npz(actor)
        archive,digest = reference(v17,sid)
        _,_,cloud,_ = same_a2(root,v17,plan,fold,sid,"fitting")
        np.testing.assert_array_equal(a["vertex_index"],np.arange(len(cloud["xyz_mm"])))
        d,ix = cKDTree(cloud["xyz_mm"]).query(archive["xyz"])
        index = np.where(d<=cfg["fixed_tolerance_mm"],ix,-1)
        metrics = {}
        for arm in ("A0","B1","B2","A3","A4"):
            m,_,_ = diagnostics(index,a[arm],a["member_A0"],archive)
            grids = []
            if f"pool_{arm}" in a:
                trials = stamp["alternatives"][arm]["trials"]
                for labels_,record in zip(a[f"pool_{arm}"][:-1],trials,strict=True):
                    row,_,_ = diagnostics(index,labels_,a["member_A0"],archive)
                    grids.append({"joint":row["lumbar"],"energy":record["objective"]["total"],
                                  "anchor":record["start"]["anchor"]})
            metrics[arm] = {k:m[k] for k in ("lumbar","lumbar_den","side","part","level")}
            if grids:
                metrics[arm]["registration_diagnostics"] = grids
        rows.append({"fold":fold,"sid":sid,"actor_sha256":stamp["arrays_sha256"],"reference":digest,"scores":metrics})

    def pick(subset):
        return max(("B1","B2"),key=lambda arm:(np.mean([r["scores"][arm]["lumbar"]/r["scores"][arm]["lumbar_den"]
                                                       for r in subset]),arm=="B1"))

    selected = {f:pick([r for r in rows if r["fold"]==f]) for f in plan["splits"] if f!="final"}
    # Historical selection averages one proportion per anatomy, including repeated inner routes only once.
    grouped = {}
    for r in rows:
        grouped.setdefault(r["sid"],[]).append(r)
    selected["final"] = max(("B1","B2"),key=lambda arm:(np.mean([np.mean([
        r["scores"][arm]["lumbar"]/r["scores"][arm]["lumbar_den"] for r in x]) for x in grouped.values()]),arm=="B1"))
    receipt(out/"frame_selection.json",{"frames":selected,"routes":rows,
            "method_lock":file_sha256(out/"method_lock.json"),"unique_inner":len(grouped)})
    print("Locked frames",selected,"inner evaluation routes",len(rows),flush=True)


def score(root, out, v17, plan, fold, sid, model, cfg):
    from collections import Counter
    from .stage1_landmark_v8_audit import PROTOCOL as V8
    from .stage1_landmark_v13_rules import PROTOCOL as V13
    from .stage1_landmark_v131_run import qualified_anchor
    from .stage1_landmark_v24 import PROTOCOL as V24
    from .stage1_landmark_v24_metrics import instance_reference, quality, semantics
    from .stage1_landmark_v29 import ARMS, MODEL_SOURCE, source
    from .stage1_landmark_v29_geometry import AXIS
    location = out/"actor"/model/fold/f"{sid}.npz"
    stamp = sealed(location.with_suffix(".json"))
    check(location,stamp["arrays_sha256"])
    check(out/"method_lock.json",stamp["method_lock"])
    check(out/"frame_selection.json",stamp["frame_selection"])
    arrays = npz(location)
    pred,card,lineage = source(root,out,v17,plan,"held",model,fold,sid)
    if lineage["actor_hash"]!=stamp["source"]["actor_hash"]:
        raise ValueError("Actor source hash differs")
    archive,digest = reference(v17,sid)
    arm = sealed(v17/"fitting"/f"{fold}.json")["selected"]
    index = archive[f"{arm}_fixed_index"]
    np.testing.assert_array_equal(arrays["vertex_index"],archive[f"{arm}_vertex_index"])
    native = {k:archive[f"{arm}_reference_{n}"] for k,n in (("owner","level"),("part","part"),("side","side"))}
    native["qualified"] = (native["owner"]>0) & np.isin(native["part"],(0,1,2))
    n = int(native["qualified"].sum())
    v8,v24 = read_json(V8),read_json(V24)
    raw,_,_ = measured(Path(card["reconstruction_dir"]))
    instances,refs = instance_reference(pred,native,raw,v8)
    truth_anchor = qualified_anchor(pred["xyz_mm"]*AXIS,{"sacrum":native["part"]==3},read_json(V13))
    bpath = out/"baseline"/f"{sid}.json"
    bas = sealed(bpath)
    check(bpath.with_suffix(".npz"),bas["arrays_sha256"])
    bm = npz(bpath.with_suffix(".npz"))
    rows, portable = {}, {}
    lumbar = archive["part"]<3
    base = MODEL_SOURCE[model]
    for view in ARMS:
        label = arrays[view]
        member = arrays.get(f"member_{view}",arrays["member_A0"])
        m,good,seen = diagnostics(index,label,member,archive)
        _, ft, pl, triplet, _, _ = compare_fixed(index,label,archive)
        at = np.maximum(index,0)
        qside = native["side"][at]
        qpart = native["part"][at]
        qlevel = native["owner"][at]
        agree = (ft[:,0]==qpart)&(ft[:,1]==qlevel)&(ft[:,2]==qside)&seen&lumbar
        m["reference_transfer_agreement"] = int(agree.sum())
        m["reference_transfer_unavailable"] = int((seen&lumbar & ((qpart<0)|(qlevel<=0)|(qside<0))).sum())
        m["side_correct_both_reference_domains"] = int((agree&triplet[:,2]).sum())
        m["side_wrong_when_reference_transfers_agree"] = int((agree&~triplet[:,2]).sum())
        m["side_mismatch_reference_transfer_disagrees"] = int((seen&lumbar&~agree&~triplet[:,2]).sum())
        if view=="A0":
            np.testing.assert_array_equal(good,bm[f"{base}_correct"])
        route = ({**pred,"semantic":label[:,0]})
        report = {"instance":quality(route,member,native,instances,refs,v24,v8),
                  "semantic":semantics(route,native)}
        actual_native = native["qualified"] & (label[:,1]==native["owner"])
        q = native["qualified"]
        offsets = Counter(str(i) for i in (label[:,1]-native["owner"])[q & (label[:,1]>0)])
        counts_per = {}
        for j in np.unique(member[q&(member>=0)]):
            owned = native["owner"][q&(member==j)]
            counts_per[j] = int(np.bincount(owned,minlength=6).max())
        sac = int(((pred["semantic"]==3)&(label[:,0]<3)&(native["part"]==3)).sum())
        m.update(native=int(actual_native.sum()),native_den=n,
                 native_assigned=int((q&(label[:,1]>0)).sum()),native_cluster_oracle=sum(counts_per.values()),
                 shift=dict(offsets), sacrum_consumed=sac)
        for ref_name,ref_arm in (("A0",base),("E0","E0"),("R2","R2")):
            m[f"vs_{ref_name}"] = preservation(good,bm[f"{ref_arm}_correct"],seen&bm[f"{ref_arm}_seen"],lumbar)
        if f"pool_{view}" in arrays:
            trials = stamp["alternatives"][view]
            grades = []
            for y,labels_ in enumerate(arrays[f"pool_{view}"]):
                c = compare_fixed(index,labels_,archive)[-1]
                grades.append({"id":y,"fixed_joint":int((c&lumbar).sum()),
                               "native":int((q&(labels_[:,1]==native["owner"])).sum())})
            m["candidate_oracle"] = max(r["fixed_joint"] for r in grades)
            m["pool_with_baseline_oracle"] = max(m["candidate_oracle"],bas["metrics"][base]["candidate_oracle"])
            m["candidate_grades"] = grades
            m["anchor_status"] = trials["reason"]
        a = card["numbering"]["anchor"]
        if view in ("A3","A4") or view=="A4G" and stamp["alternatives"]["A4"]["accepted"]:
            trial = stamp["alternatives"]["A3" if view=="A3" else "A4"]
            idx = trial["trials"][trial["selected"]]["start"]["anchor"] if trial["absolute"] else None
            a = card["anchors"][idx] if idx is not None else {"valid":False}
        m["selected_anchor_mm"] = a["s"] if a["valid"] else None
        m["reference_anchor_mm"] = truth_anchor["s"] if truth_anchor["valid"] else None
        if a["valid"] and truth_anchor["valid"]:
            m["selected_anchor_error_mm"] = abs(a["s"]-truth_anchor["s"])
        else:
            m["selected_anchor_error_mm"] = None
        rows[view] = {**m,**report}
        portable[f"{view}_correct"] = good
        portable[f"{view}_matched_components"] = triplet
    destination = out/"evaluator"/model/fold/f"{sid}.npz"
    sha = emit(destination,vertex_index=arrays["vertex_index"],fixed_index=index,
               fixed_part=archive["part"],fixed_side=archive["side"],fixed_level=archive["owner"],
               native_owner=native["owner"],native_part=native["part"],native_side=native["side"],**portable)
    receipt(destination.with_suffix(".json"),{"sid":sid,"fold":fold,"cohort":stamp["cohort"],"model":model,
                "scores":rows,"reference_sha256":digest,"arrays_sha256":sha,
                "actor_sha256":stamp["arrays_sha256"],"job":stamp["job"],"seconds":stamp["seconds"]})
    print(model,sid,{k:x["lumbar"] for k,x in rows.items()},flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("phase",choices=("baseline","baseline-summary","select-frames","score","summary"))
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    v17, plan = upstream(args.root)
    cfg = read_json(PROTOCOL)
    if args.phase == "baseline":
        for fold,sid in phase_cases(plan,"held")[args.shard::args.workers]:
            baseline(args.root,args.out,v17,plan,fold,sid,cfg)
    elif args.phase=="baseline-summary":
        baseline_summary(args.out,plan,cfg)
    elif args.phase=="select-frames":
        select_frames(args.root,args.out,v17,plan,cfg)
    elif args.phase=="score":
        routes = [(m,f,s) for m in cfg["experimental_models"] for f,s in phase_cases(plan,"held")]
        for model,fold,sid in routes[args.shard::args.workers]:
            score(args.root,args.out,v17,plan,fold,sid,model,cfg)
    else:
        from .stage1_landmark_v29_summary import summarize
        summarize(args.root,args.out,plan,cfg)


if __name__ == "__main__":
    main()
