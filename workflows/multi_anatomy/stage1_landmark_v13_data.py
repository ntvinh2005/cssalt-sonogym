"""Verify the existing data and estimate geometric statistics on fitting anatomy."""

import argparse
import csv
from pathlib import Path

import numpy as np

from run_stage1_confirmation import file_sha256, read_json
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v7_study import reference
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v9_evaluate import score_prediction
from .stage1_landmark_v9_review import load_geometry
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v111_run import score_targets
from .stage1_landmark_v112_run import inputs
from .stage1_landmark_v13_rules import PARTS, PROTOCOL, positions, sacral_support

ARMS = ("A0", "J0", "JH", "R2")
BASELINE = {"calibration": ((78, 69), (83, 77), (79, 74), (83, 79)),
            "retrospective": ((196, 179), (213, 197), (211, 198), (217, 200))}
FIELDS = ("matched_50", "matched_75", "reference")


def source(root):
    return (root/"stage1-model-b-v10-1-20261207",
            root/"stage1-model-b-v11-1-20261207",
            root/"stage1-model-b-v12-20261207/with-target")


def roles(production):
    old = sealed(production/"roles.json")["roles"]
    pending = set(old.get("reserved", ())) | set(old.get("fresh_cache", ()))
    expected = {"fitting": old["D16-Core"], "calibration": old["calibration"],
                "retrospective": old["retrospective"]}
    cases = sum(expected.values(), [])
    if len(set(cases)) != 32 or pending.intersection(cases):
        raise ValueError("Unexpected experiment partitions")
    if expected["calibration"] != read_json(PROTOCOL)["calibration_cases"]:
        raise ValueError("Calibration membership differs from the registered list")
    return expected


def verify_lineage(root, out):
    data, previous, production = source(root)
    selected = sealed(production/"selection.json")
    hold = sealed(production/"retrospective_predictions.json")
    check(production/"selection.json", hold["selection_sha256"])
    check(production/"roles.json", selected["roles_sha256"])
    check(production/"Graph-Hard.json", selected["Graph-Hard_sha256"])
    if not selected["target_views_used"]:
        raise ValueError("V13 requires the targeted V12 release")
    check(production/"heads/hard.npz", selected["trained_heads"]["hard"])
    check(production/"joint/JH/checkpoints/J1/checkpoint.pt", selected["checkpoints"]["JH"])
    known = roles(production)
    audit = {}
    sources = (data/"partitions.json", previous/"models.json", previous/"training_predictions.json",
               previous/"calibration_predictions.json", previous/"benchmark/freeze.json",
               production/"D16-Hard.json", production/"Graph-Hard.json", production/"selection.json",
               production/"retrospective_predictions.json")
    for path in sources:
        sealed(path)
        audit[str(path)] = file_sha256(path)
    receipt(out/"source_manifest.json", {"roles": known,"source_sha256":audit,"protocol_sha256":file_sha256(PROTOCOL),
                                          "fitting_cluster_sources":["A0","J0"],
                                          "calibration_cluster_sources":list(ARMS),
                                          "retrospective_cluster_sources":list(ARMS)})


def scenes(root, role):
    data, previous, production = source(root)
    allowed = roles(production)[role]
    inherited = {"fitting":"training","calibration":"calibration","retrospective":"fresh"}[role]
    match = None
    if role == "calibration":
        match = sealed(production/"selection.json")["calibration_actor"]
    if role == "retrospective":
        archived = sealed(production/"retrospective_predictions.json")
        check(production/"selection.json", archived["selection_sha256"])
        match = archived["actors"]
    count = []
    for sid, row, scene, original, src, bundle, split, frozen in inputs(data, previous, inherited):
        if sid not in allowed:
            raise ValueError(f"Anatomy {sid} is not allowed in {role}")
        count.append(sid)
        actors = {k:original[k] for k in ("A0","J0")}
        if match is not None:
            actors = {}
            for arm in ARMS:
                path = production/"eval"/role/sid/f"{arm}.npz"
                check(path, match[sid][arm])
                actor = npz(path)
                if set(actor) != {"xyz_mm","vertex_index","semantic","probability","membership","decoder_eligible"}:
                    raise ValueError("Unexpected fields in frozen actor prediction")
                np.testing.assert_array_equal(actor["xyz_mm"],scene["xyz"])
                np.testing.assert_array_equal(actor["vertex_index"],scene["vertex_index"])
                if arm in original:
                    for k in ("semantic","probability","membership","decoder_eligible"):
                        np.testing.assert_array_equal(actor[k],original[arm][k])
                actors[arm] = actor
        yield sid, row, scene, actors, (src,bundle,scene,split,inherited,frozen if inherited=="fresh" else None)
    if set(count) != set(allowed) or len(count) != len(allowed):
        raise ValueError(f"Unexpected {role} anatomy receipt set")


def reference_data(args):
    ref = score_targets(*args)
    path = Path(ref["reference_path"])
    check(path,ref["reference_sha256"])
    owner, part, side, lumbar, sacrum, joint = reference(npz(path))
    return {**ref,"owner":owner,"part":part,"side":side,"lumbar":lumbar,"sacrum":sacrum,"joint":joint}


def fit(root, out):
    cfg = read_json(PROTOCOL)
    cases, shifts, gaps, spacing = {}, [], [], []
    for sid, _, scene, _, args in scenes(root,"fitting"):
        ref = reference_data(args)
        x = positions(scene["xyz"],cfg)
        r = [q for q in ref["references"] if q["eligible"]]
        levels = {}
        for level in range(1,6):
            centers = {part:[float(np.median(x[q["vertices"],0])) for q in r
                             if q["part"]==part and q["identity"].startswith(f"L{level}_")] for part in range(3)}
            levels[level] = {p:float(np.median(v)) for p,v in centers.items() if v}
        center = {k:float(np.median(list(v.values()))) for k,v in levels.items() if v}
        shifts.extend((p, u-center[l]) for l,row in levels.items() for p,u in row.items() if len(row)>1)
        raw = [center[k-1]-center[k] for k in range(2,6) if k in center and k-1 in center]
        spacing.extend(s for s in raw if 10 < s < 60)
        p = np.zeros((len(x),4))
        p[ref["sacrum"],3] = 1.
        a = sacral_support(x,p,cfg)
        if a["valid"] and 5 in center:
            gaps.append(center[5]-a["s"])
        cases[sid] = {"sacrum_edge_mm":a.get("s"),"sacrum_qualified":int(ref["sacrum"].sum()),
                      "lumbar_owner":int(ref["lumbar"].sum()),"family_medians":levels,
                      "centers":center,"adjacent_spacing_mm":raw,"reference_sha256":ref["reference_sha256"]}
    if len(gaps)<5 or len(spacing)<20:
        raise ValueError("Fitting support is inadequate for the registered spacing statistics")
    gap = float(np.median(gaps))
    prior = {"spacing":float(np.median(spacing)),"gap":gap,
             "gap_sd":float(max(cfg["minimum_lumbar_gap_scale_mm"],1.4826*np.median(abs(np.array(gaps)-gap)))),
             "offset":[float(np.median([u for k,u in shifts if k==p])) for p in range(3)]}
    receipt(out/"fitting_statistics.json", {"prior":prior,"anatomies":cases,"sacrum_gap_samples_mm":gaps,
                                            "spacing_samples_mm":spacing,"phase":"fitting only"})
    print("Fitting geometry",prior,flush=True)


def trial_counts(score):
    return {part:[score["groups"][part][field] for field in FIELDS] for part in PARTS}


def baseline(root,out):
    _, _, old = source(root)
    records = {}
    report_order = None
    for role in ("calibration","retrospective"):
        expected = sealed(old/f"{role}.json")
        if report_order is None:
            report_order = list(expected["arms"])
        else:
            if set(report_order)!=set(expected["arms"]):
                raise ValueError("V12 reports have different arm sets")
        if role == "retrospective":
            print("Reconciled arm order",report_order,"versus retrospective iteration",expected["arms"],flush=True)
        records[role] = {}
        for sid,_,_,actors,args in scenes(root,role):
            ref = reference_data(args)
            historical = expected["sessions"][sid]["scores"]
            row = {arm:trial_counts(historical[arm]) for arm in report_order}
            for arm,actor in actors.items():
                actual=trial_counts(score_prediction(actor["membership"],actor["semantic"],ref["truth"],ref["references"]))
                if actual != row[arm]:
                    raise ValueError(f"Frozen V8 evaluation changed on {sid} {arm}")
            records[role][sid] = row
        for arm in report_order:
            totals = [sum(r[arm][part][i] for r in records[role].values() for part in PARTS) for i in range(3)]
            ext = expected["metrics"]["summary"]["overall"][arm]
            reference_total = [ext["strict"]["matched"],ext["coverage_75"]["matched"],ext["strict"]["eligible"]]
            if totals != reference_total or (arm in ARMS and tuple(totals[:2]) != BASELINE[role][ARMS.index(arm)]):
                raise ValueError(f"Reconciled baseline aggregate differs on {role} {arm}")
    receipt(out/"v12_reconciled.json",{"columns":report_order,"cases":records,"fields":FIELDS,
                                       "reproduced_from_predictions":list(ARMS)})
    with (out/"v12_reconciled.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("cohort","anatomy","arm","part",*FIELDS))
        for role, cases in records.items():
            for sid,row in cases.items():
                for arm in report_order:
                    for part in PARTS:
                        writer.writerow((role,sid,arm,part,*row[arm][part]))
    table = ["| Cohort | Anatomy | Eligible TP / SAP / SP | "+" | ".join(report_order)+" |",
             "| --- | --- | --- | "+" | ".join(["---"]*len(report_order))+" |"]
    for role,cases in records.items():
        for sid,row in cases.items():
            denominator=" / ".join(str(row["A0"][p][2]) for p in PARTS)
            counts=" | ".join(str(sum(row[arm][p][0] for p in PARTS)) for arm in report_order)
            table.append(f"| {role} | {sid} | {denominator} | {counts} |")
    (out/"v12_reconciled.md").write_text("\n".join(table)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","baseline"))
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    if args.mode=="fit":
        verify_lineage(args.root,args.out)
        fit(args.root,args.out)
    else:
        baseline(args.root,args.out)
