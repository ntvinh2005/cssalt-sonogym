"""Join verified run diagnostics and render fitting and supervision comparisons."""

import argparse
import csv
from pathlib import Path

from PIL import Image

from workflows.mbb_direct_sonographic.prepare import digest, read_json, write_json
from .failure_figures import fit_figures

ARMS = {"M1", "S1_1", "S1_2", "S1_3", "S2_1", "S2_2", "S2_3"}
FIGURES = (
    "threshold_curves", "topk_and_oracle", "anatomical_confusion", "patient_confidence",
    "bmode_and_heatmap_examples", "fitting_and_training_curves", "supervision_and_loss",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results
    experimental = read_json(root / "evaluation_supervision.json")
    fitted = read_json(root / "fit_supervision.json")
    fit_metrics = read_json(root / "training_fit_audit.json")
    sweeps = read_json(root / "threshold_sweep.json")
    candidates = read_json(root / "ranked_candidates.json")
    if (set(experimental["arms"]) != ARMS or set(fitted["arms"]) != ARMS or set(sweeps) != ARMS
            or set(fit_metrics["arms"]) != ARMS or set(candidates["arms"]) != ARMS
            or len(set(candidates["frame_sha256"])) != 343 or not all(r["archive_parity"] for r in sweeps.values())):
        raise ValueError("Incomplete cohort or checkpoint coverage")
    with (root / "per_frame_failure_analysis.csv").open() as f:
        per_frame = list(csv.DictReader(f))
    if len({(r["arm"], r["image_sha256"]) for r in per_frame}) != 343 * len(ARMS):
        raise ValueError("Per-image taxonomy is missing predictions or has duplicate assessment rows")
    result = {"fit_scope": fitted["normalization"], "assessment_scope": experimental["scope"], "arms": {}}
    for arm in sweeps:
        item = fitted["arms"][arm]
        result["arms"][arm] = {
            "mean_frozen_checkpoint_loss_on_historical_selected_epoch_batches": item["mean_batch_loss"],
            "batches": item["batches"], "by_patient": item["patient_terms_and_pixels"],
            "development_assessment": experimental["arms"][arm],
        }
    write_json(root / "supervision_mask_audit.json", result)
    fit_figures(root)
    figures = {}
    for name in FIGURES:
        path = root / (name + ".png")
        with Image.open(path) as image:
            figures[name] = {"size_px": list(image.size), "sha256": digest(path)}
            image.verify()
    write_json(root / "review_figure_verification.json", figures)
    print("Verified", len(per_frame), "frame/model records and", len(figures), "PNG files")


if __name__ == "__main__":
    main()
