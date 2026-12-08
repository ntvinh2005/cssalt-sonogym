"""Apply the existing B5 propagation rule to sealed B2 and B3 candidates."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import check, sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
from workflows.multi_anatomy.stage1_landmark_v13_data import ARMS
from workflows.multi_anatomy.stage1_landmark_v131_run import cluster_score
from workflows.multi_anatomy.stage1_landmark_v132_run import score_case
from workflows.multi_anatomy.stage1_landmark_v133_priors import pair_evidence
from workflows.multi_anatomy.stage1_landmark_v134a_data import measured_scenes
from workflows.multi_anatomy.stage1_landmark_v134a_evaluate import paired_targets, perfect_mask, preservation, score, summary
from workflows.multi_anatomy.stage1_landmark_v134a_rules import probability_free_maps
from workflows.multi_anatomy.stage1_landmark_v134a_run import frozen

METHODS = ("B2", "B3")


def apply_propagation(descriptors, baseline, prior, cfg, priors):
    rows = {r["id"]: r for r in descriptors}

    @lru_cache(maxsize=4096)
    def evidence(a, b):
        return pair_evidence(rows[a], rows[b], priors, "extent")

    candidates = [{**h, "sources": [h["source"]], "labels": {int(i): level for i, level in h["labels"].items()}}
                  for h in baseline["candidate_hypotheses"]]
    if any(a["score"] < b["score"] for a, b in zip(candidates, candidates[1:])):
        raise ValueError("Sealed candidates are not ranked")
    args = (descriptors, candidates, baseline["tracks"], [{"positions": baseline["positions"]}],
            baseline["anchor"], baseline["anchor_candidates"], prior, cfg, evidence)
    policy = {"margin": cfg["comparison_margin"], "best": False, "details": False}
    replay = probability_free_maps(*args, propagation=None, **policy)
    for key in ("positions", "clusters", "first_level", "plausible_count", "hypotheses"):
        if key == "hypotheses":
            expected = [(h["id"], h["score"], {int(i): level for i, level in h["labels"].items()})
                        for h in baseline[key]]
            actual = [(h["id"], h["score"], h["labels"]) for h in replay[key]]
        else:
            expected, actual = baseline[key], replay[key]
        if expected != actual:
            raise ValueError(f"Unpropagated replay differs from the sealed map: {key}")
    return probability_free_maps(*args, propagation="cautious", **policy)


def main(root, original_out, out):
    lock, (cfg, _, original, prior, priors) = frozen(root, original_out)
    stamp_path = original_out/"actor_freeze.json"
    stamp = sealed(stamp_path)
    check(original_out/"selection.json", stamp["selection_sha256"])
    roles = sealed(original_out/"source_manifest.json")["roles"]
    actor_hashes = {}
    for role in ("calibration", "retrospective"):
        for sid in roles[role]:
            path = original_out/"actor"/f"{sid}.json"
            check(path, stamp["actors"][sid])
            archived = sealed(path)
            values = {}
            for arm in ARMS:
                inputs = archived[arm]
                values[arm] = {m: apply_propagation(inputs["descriptors"], inputs["rules"][m], prior, cfg, priors)
                               for m in METHODS}
            dest = out/"actor"/f"{sid}.json"
            receipt(dest, values)
            actor_hashes[sid] = file_sha256(dest)
            print("Actor sealed", role, sid, flush=True)
    receipt(out/"actor_freeze.json", {"actors": actor_hashes, "original_actor_freeze": file_sha256(stamp_path),
        "original_selection_sha256": stamp["selection_sha256"], "analysis_sha256": file_sha256(Path(__file__)),
        "methods": METHODS, "confidence_margin": cfg["comparison_margin"],
        "propagation": "cautious", "pair_evidence": "extent", "reselection": False})

    data = sealed(original_out/"retrospective.json")["cases"]
    masks = sealed(original_out/"oracle_masks_manifest.json")
    check(stamp_path, masks["actor_freeze_sha256"])
    reports = {}
    for role in ("calibration", "retrospective"):
        cases = {}
        for item in measured_scenes(root, original_out, role):
            sid = item[0]
            path = out/"actor"/f"{sid}.json"
            before = original_out/"actor"/f"{sid}.json"
            check(path, actor_hashes[sid])
            check(before, stamp["actors"][sid])
            old, new = sealed(before), sealed(path)
            _, _, ref, reference = score_case(item, original)
            by_arm = {}
            for arm in ARMS:
                actor = item[3][arm]
                oracle = perfect_mask(actor, ref)
                mask_path = original_out/"oracle_masks"/sid/f"{arm}.npz"
                check(mask_path, masks["sessions"][sid]["arms"][arm]["sha256"])
                with np.load(mask_path, allow_pickle=False) as cached:
                    if not np.array_equal(cached["vertex_index"], oracle.indices) or not np.array_equal(
                            cached["oracle_correct_mask"], oracle.mask):
                        raise ValueError(f"Frozen Oracle domain mismatch: {sid}/{arm}")
                base = cluster_score(actor, ref)
                by_arm[arm] = {}
                for m in METHODS:
                    after = score(actor, new[arm][m], ref, base, reference, oracle)
                    initial = data[role][sid][arm][m]
                    changes = preservation(actor, old[arm]["rules"][m], new[arm][m], ref, base,
                                           before_score=initial, after_score=after)
                    by_arm[arm][m] = {"before": initial, "after": after, "changes": changes}
            cases[sid] = by_arm
            print("Evaluated", role, sid, flush=True)

        reports[role] = {"cases": cases, "summary": {}}
        for arm in ARMS:
            reports[role]["summary"][arm] = {}
            for m in METHODS:
                records = {sid: row[arm][m] for sid, row in cases.items()}
                before = {sid: row["before"] for sid, row in records.items()}
                after = {sid: row["after"] for sid, row in records.items()}
                reports[role]["summary"][arm][m] = {
                    "before": summary(before), "after": summary(after),
                    "paired": paired_targets(after, before, **cfg["bootstrap"]),
                }
    receipt(out/"results.json", {"cohorts": reports, "original_selection": lock["method"],
            "actor_freeze_sha256": file_sha256(out/"actor_freeze.json")})


if __name__ == "__main__":
    main(*(Path(p) for p in sys.argv[1:]))
