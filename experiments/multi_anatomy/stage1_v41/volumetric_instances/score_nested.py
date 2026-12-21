"""Score prespecified fold-4 B2 maps conditionally on archived actor measurements."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.multi_anatomy.stage1_v39.structure.archives import arrays, score, verified, verified_arrays
from experiments.multi_anatomy.stage1_v40.global_vertebra.cache import write
from experiments.multi_anatomy.stage1_v40.global_vertebra.evaluate import write_csv
from workflows.multi_anatomy.v36_surface import V17
from .evaluate import actor_metadata, metric_row


def score_fold(cache, outputs, historical, public, private):
    raw = json.loads((outputs / "receipt.json").read_text())
    fold = raw["fold"]
    if fold["fold"] != 4 or raw["checkpoint_selection_reads"] != 0 or raw["source_and_test_labels_read"] is not False:
        raise ValueError("Expected one fixed-epoch fold4 candidate bank without source or test fitting")
    verified(outputs / "fixed_epoch.pt", raw["checkpoint_sha256"])
    rows = []
    for case in fold["test"]:
        source = raw["candidate_files"]["test"][case]
        path = outputs / "test" / f"{case}.npz"
        verified(path, source["candidate_sha256"])
        prediction = arrays(path)
        actor_path = cache / "actor" / f"{case}.npz"
        verified(actor_path, source["actor_sha256"])
        actor = actor_metadata(actor_path)
        ref, _ = verified_arrays(historical / V17 / "evaluation" / f"{case}.npz", "reference_sha256")
        np.testing.assert_array_equal(actor["vertex"], prediction["vertex"])
        np.testing.assert_array_equal(actor["vertex"], ref["E0_vertex_index"])
        incumbent = actor["incumbent_levels"]
        fix = ref["E0_fixed_index"]
        _, _, baseline = score(actor, incumbent, fix, ref)
        candidates = prediction["candidate_levels"]
        for name, level in (("legacy", incumbent), ("fixed_epoch_direct", candidates),
                            ("fixed_epoch_fallback", np.where(candidates > 0, candidates, incumbent))):
            group = np.where(incumbent > 0, incumbent.astype(int)-1, -1) if name == "legacy" else prediction["instance"]
            rows.append(metric_row(case, 4, "fold4", name, actor, group, level, ref, fix, baseline, 0.))
    private.mkdir(parents=True, exist_ok=True)
    write_csv(private / "fold4_per_anatomy.csv", rows)
    summary = {}
    for arm in sorted({row["arm"] for row in rows}):
        present = [row for row in rows if row["arm"] == arm]
        summary[arm] = {key: sum(row[key] for row in present) for key in (
            "lumbar_joint", "lumbar_den", "full_joint", "full_den", "v34_lumbar", "gained", "damaged",
            "matched_lumbar_abstained", "measured_fixed_seen_lumbar", "iou_50", "iou_75", "instance_reference",
        )}
    fields = ("architecture", "fixed_epoch", "initial_seed", "checkpoint_sha256", "successful_updates", "lr",
              "weight_decay", "cosine_horizon", "source_hashes", "smoke", "seconds")
    write(public, {**{key: raw[key] for key in fields}, "slurm_job": 56208993, "fold": 4,
                   "partition_counts": {key: len(fold[key]) for key in ("fit","validation","test")},
                   "qualification": "EXPLORATORY_CONDITIONAL_ON_LEGACY_ACTOR_NO_LEARNED_SELECTOR",
                   "scores": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "outputs", "historical", "public", "private"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    score_fold(args.cache, args.outputs, args.historical, args.public, args.private)
