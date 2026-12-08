"""Summarize the sealed evaluators without changing any actor output."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v92_evaluate import npz
from workflows.multi_anatomy.stage1_landmark_v145 import CASES


def candidate_comparison(actor, score):
    selected = score["selected_rank"]
    if selected is None:
        return None
    candidates = score["candidates"]
    best = max(range(len(candidates)), key=lambda i: candidates[i]["unique_completed"])
    x, y = actor["candidates"][selected-1], actor["candidates"][best]
    a, b = x["labels"], y["labels"]
    shared = a.keys() & b.keys()
    return {"selected_rank": selected, "best_rank": best+1,
            "selected_score":x["score"],"best_score":y["score"],
            "selected_utility":candidates[selected-1],"best_utility":candidates[best],
            "shared_clusters":len(shared),
            "best_minus_selected_level": dict(Counter(b[i]-a[i] for i in shared)),
            "switching_same_group_pairs":sum((a[i]==a[j]) != (b[i]==b[j]) for i,j in combinations(shared,2)),
            "selected_only_clusters":sorted(a.keys()-b.keys()),"best_only_clusters":sorted(b.keys()-a.keys()),
            "selected_minus_best_contribution":dict(zip(actor["feature_names"],
                 np.array(x["contributions"])-y["contributions"],strict=True))}


def correlation(x, y):
    if min(len(set(x)), len(set(y))) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def summarize(out):
    scenes,changes,comparisons = [],[],{}
    for sid in (s for ids in CASES.values() for s in ids):
        folder = out/"cases"/sid
        scores = sealed(folder/"evaluation.json")
        check(folder/"actor/freeze.json", scores["actor_freeze_sha256"])
        freeze = sealed(folder/"actor/freeze.json")
        seen = set()
        comparisons[sid] = {}
        for arm, score in scores["scores"].items():
            path = folder/"actor"/f"{arm}.json"
            check(path, freeze["snapshot_hashes"][arm])
            actor = sealed(path)
            comparisons[sid][arm] = candidate_comparison(actor, score)
            inventory = tuple(actor["stations"])
            if inventory in seen:
                continue
            seen.add(inventory)
            scenes.append({"anatomy":sid,"arm":arm,"unique_error":1-score["unique"]["correct"]/score["unique"]["qualified"],
                           **actor["indicator"]})
        for pair, transition in freeze["transitions"].items():
            if not (pair.startswith("segment_") or pair.startswith("lane_")):
                continue
            v = scores["comparisons"][pair]["unique"]
            changes.append({"anatomy":sid,"transition":pair,
                            "label_change": transition["labels_changed_comparable"]/transition["geometry"]["shared_voxels"],
                            "unique_error_after":1-v["after"]["correct"]/v["after"]["qualified"],
                            "unique_accuracy_loss":(v["before"]["correct"]-v["after"]["correct"])/v["before"]["qualified"]})
    indicators = {}
    for k in ("anchor_spread_mm","rank_margin","absolute_competitors","max_relative_disagreement"):
        valid = [r for r in scenes if r[k] is not None]
        indicators[k] = {"scenes":len(valid),"rho":correlation([r[k] for r in valid],[r["unique_error"] for r in valid])}
    folder = out/"cases/s0703"
    match = npz(folder/"actor/D0_to_D2.npz")
    expected = npz(folder/"evaluator/D0.npz")
    np.testing.assert_array_equal(match["stable_raw_id"],expected["raw_id"])
    was_correct = expected["raw_qualified"] & (match["before_level"]==expected["raw_reference"])
    a,b = match["before_level"][was_correct], match["after_level"][was_correct]
    core = []
    for k in ("D0","D2"):
        card = sealed(folder/"actor"/f"{k}.json")
        cloud = npz(folder/"actor"/f"{k}.npz")
        core.append(cloud["archive_voxel"][card["anchor"]["vertices"]])
    receipt(out/"stability_summary.json", {"scenes":scenes,"indicator_correlations":indicators,
            "controlled_changes":changes,"candidate_comparisons":comparisons,
            "label_change_rho_error":correlation([r["label_change"] for r in changes],
                                                 [r["unique_error_after"] for r in changes]),
            "label_change_rho_accuracy_loss":correlation([r["label_change"] for r in changes],
                                                         [r["unique_accuracy_loss"] for r in changes]),
            "s0703":{"formerly_correct_new_unassigned":int(np.sum(b==0)),
                     "formerly_correct_shift_minus_1_still_numbered":int(np.sum((b>0)&((b-a)==-1))),
                     "formerly_correct_L1_now_unassigned":int(np.sum((b==0)&(a==1))),
                     "sacrum_core_voxels":[len(x) for x in core],
                     "shared_sacrum_core_voxels":len(np.intersect1d(*core))}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    summarize(parser.parse_args().out)
