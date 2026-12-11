"""Check the complete-surface descriptor oracle with fitting-side geometric priors."""

import numpy as np

from run_stage1_confirmation import file_sha256
from .stage1_landmark_v6_data import check, sealed
from .stage1_landmark_v81_data import receipt
from .stage1_landmark_v92_evaluate import npz
from .stage1_landmark_v13_rules import positions
from .stage1_landmark_v131_run import cluster_score
from .stage1_landmark_v134b_priors import overview, per_arm
from .stage1_landmark_v134b_rules import Numbering
from .stage1_landmark_v138_graph import items
from .stage1_landmark_v138_run import config, measured, training_records
from .stage1_landmark_v141 import ARM
from .stage1_landmark_v151 import load_actor, score_case
from .stage1_landmark_v153 import inputs
from .stage1_landmark_v153_evaluate import point_counts
from .stage1_landmark_v160 import context
from .stage1_landmark_v161_geometry import replay_numbering, score_propagation


def with_full(measurements, card):
    rows = []
    for r in measurements["rows"]:
        d = card["descriptors"]["D4"][str(r["id"])]
        rows.append({**r, "median": d["center"], **{key: d[key] for key in ("quantiles", "extent")}})
    return {**measurements, "rows": rows}


def fit_prior(out, stage, archive, base, setup):
    fit = set(setup["fit"])
    if fit & set(setup["validation"]):
        raise ValueError("Fitting and evaluation anatomies overlap")
    records = training_records(base, archive, fit, ARM)
    if set(records) != fit:
        raise ValueError("Incomplete original fitting partition")
    source = {}
    original = config()[1]
    for sid,(observed, reference) in records.items():
        p = out/"geometry_maps_evaluator"/f"{sid}.npz"
        card = sealed(p.with_suffix(".json"))
        check(p, card["sha256"])
        source[sid] = file_sha256(p.with_suffix(".json"))
        reference["centers"] = {}
        raw = npz(p)
        xyz = positions(raw["full"], original)
        fam = {"TP": 0, "SAP": 1, "SP": 2}
        for j, name in enumerate(card["surface_ids"]):
            if name == "Sacrum":
                continue
            level, kind, *_ = name.split("_")
            entry = reference["centers"].setdefault(int(level[1]), {}).setdefault(fam[kind], [])
            entry.append(float(np.median(xyz[raw["full_id"] == j, 0])))
        reference["centers"] = {level: {part: float(np.median(values)) for part, values in parts.items()}
                                for level,parts in reference["centers"].items()}
        observed[ARM] = with_full(observed[ARM], card)
    prior = per_arm(records, ARM, overview(records), config()[0])
    prior["bias"] = setup["prior"]["bias"]
    receipt(out/"matched_fitting_evaluator"/f"{stage}.json", {"prior":prior,"sources":source})
    return prior


def matched_stage(root, out, stage):
    state, _, _, archive = context(root, stage)
    role, base, _, _, setup, case, _, _ = state
    prior = fit_prior(out, stage, archive, base, setup)
    data = {}
    for sid, _, _, _, args in items(root, archive, role, case["validation"]):
        original, _, _, anchors, _ = inputs(root, sid, state)
        card = sealed(out/"geometry_maps_evaluator"/f"{sid}.json")
        reliability = {int(i): v for i, v in card["measured_reliability"].items()}
        if reliability != {i:r["reliability"] for i,r in original.by_id.items()}:
            raise ValueError("Cached reliability differs from the original measured geometry")
        n = Numbering(with_full(measured(base,sid,ARM), card),prior,*config(),
                      measured_reliability=reliability)
        original.clear()
        if n.anchor != anchors[0]:
            raise ValueError("Matched priors changed the measured Sacrum anchor")
        loaded = load_actor(root, sid, state)
        actor, ref, mask, record = score_case(root, sid, state, loaded, args)
        _, old = record(None)
        pool, result = replay_numbering(n, anchors[1:], setup)
        structure = cluster_score(actor, ref)
        edge = sealed(base/"graph"/sid/"evaluation.json")["fitting"]["reference_edge"]
        r, _ = score_propagation(n,pool,result,actor,ref,mask,edge,structure,old,point_counts(actor,ref,mask))
        data[sid] = r
        n.clear()
        print("Matched D4", stage, sid, r["result"]["domains"]["target_semantic"]["correct"], flush=True)
    receipt(out/"matched_evaluator"/f"{stage}.json", data)
