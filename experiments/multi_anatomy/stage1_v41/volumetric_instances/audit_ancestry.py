"""Verify detector and semantic fit ancestry before B1.4 can use B2 candidates."""
import argparse
import json
from pathlib import Path

from experiments.multi_anatomy.stage1_v39.structure.archives import digest, sealed, verified
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write
from workflows.multi_anatomy.stage1_landmark_v163_reproduce import archived
from workflows.multi_anatomy.v36_surface import V17


def run(cache, historical, shared, out):
    actor_manifest = json.loads((cache / "actor_manifest.json").read_text())
    folds = json.loads((cache / "folds.json").read_text())
    verified(cache / "folds.json", actor_manifest["folds_sha256"])
    detector = {case: set(row["baseline_detector_fit"]) for case, row in actor_manifest["cases"].items()}
    stage = historical / V17
    plan_path = stage / "plan.json"
    plan = sealed(plan_path)
    semantic = plan["archived_jlong"]
    semantic_hash = verified(semantic["checkpoint"], semantic["checkpoint_sha256"])
    semantic_fit = set(semantic["training"])
    counts = []
    for fold in folds:
        source, test = set(fold["validation"]), set(fold["test"])
        counts.append({
            "fold": fold["fold"],
            "detector_ancestors_overlapping_candidate_source": {key: sum(bool(detector[c] & source) for c in fold[key])
                                                               for key in ("fit", "validation", "test")},
            "detector_ancestors_overlapping_outer_test": {key: sum(bool(detector[c] & test) for c in fold[key])
                                                         for key in ("fit", "validation", "test")},
        })
    final = folds[4]
    outer, source = set(final["test"]), set(final["validation"])
    ancestors = 0
    source_stages = set()
    for case in final["fit"] + final["validation"] + final["test"]:
        index, = (shared / "sonogym-v32/inventory").glob(f"*/{case}/E0-S1.json")
        with index.open() as stream:
            source_record = json.load(stream)["source"]
        actor = Path(source_record["source"]) / "actor.json"
        verified(actor, source_record["actor_hash"])
        data = json.loads(actor.read_text())
        if data["model_b"] != semantic_hash:
            raise ValueError("Actor semantic lineage differs from the verified J-Long receipt")
        source_stages.add(data["stage"])
        ancestors += 1
    relationship_fits = {}
    for name in sorted(source_stages):
        root, _ = archived(historical, name)
        path = root / "fitting.json"
        fitted = set(sealed(path)["fit"])
        relationship_fits[name] = {"receipt_sha256": digest(path), "fit": len(fitted),
                                   "overlap_candidate_source": len(fitted & source),
                                   "overlap_outer_test": len(fitted & outer)}
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, {
        "split_sha256": digest(cache / "folds.json"),
        "actor_manifest_sha256": digest(cache / "actor_manifest.json"),
        "historical_plan_sha256": digest(plan_path),
        "own_case_excluded_from_legacy_detector": sum(case not in fit for case, fit in detector.items()),
        "detector_overlap_by_fold": counts,
        "fold4_actors_with_verified_same_semantic_checkpoint": ancestors,
        "fold4_semantic_checkpoint_sha256": semantic_hash,
        "fold4_semantic_fit_anatomies": len(semantic_fit),
        "fold4_semantic_fit_overlaps_candidate_source": len(semantic_fit & source),
        "fold4_semantic_fit_overlaps_outer_test": len(semantic_fit & outer),
        "fold4_archived_actor_stages": sorted(source_stages),
        "fold4_legacy_e2_source_fits": relationship_fits,
        "B1_4_decision": "BLOCKED_INHERITED_SEMANTIC_FIT_INCLUDES_OUTER_TEST" if semantic_fit & outer else "REQUIRES_FURTHER_ANCESTRY_QUALIFICATION",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "historical", "shared", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    options = parser.parse_args()
    run(options.cache, options.historical, options.shared, options.out)
