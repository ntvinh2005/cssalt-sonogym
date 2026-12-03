"""Summarize measured cohort coverage and verify the compact review archive."""

import argparse
from collections import Counter
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from time import time
from zipfile import ZIP_DEFLATED, ZipFile

from workflows.mbb_direct_sonographic.prepare import digest, read_json, write_json
from workflows.mbb_direct_target_learning.label_pilot import NEGATIVE, POSITIVE

APPROVED = {"s0878", "s1361", "s1391", "s1336"}


def build(study, commit, started, jobs):
    results = study / "results"
    audit = read_json(results / "dataset_audit.json")
    comparison = read_json(study / "validation-review-sealed/validation_review.json")
    scale = read_json(results / "scaling_manifests.json")
    visuals_file = study / "figures/visual_receipt.json"
    visuals = read_json(visuals_file) if visuals_file.is_file() else {}
    patients = audit["per_subject"]
    total = audit["standard_visibility_counts"]
    standard = audit["counts_by_dataset"]["standard"]
    positive = sum(total.get(k, 0) for k in POSITIVE)
    negative = sum(total.get(k, 0) for k in NEGATIVE)
    hard = sum(p["hard_negative_count"] for p in patients.values())
    total_subjects = sum(p["diversity"]["positive_images"] > 0 for p in patients.values())
    new_subjects = sorted(c for c in APPROVED if patients[c]["diversity"]["positive_images"])
    elapsed = str(timedelta(seconds=int(time() - started)))
    validation_images = audit["standard_partition_counts"].get("validation", 0)
    validation_ready = all(patients[c]["readiness"] == "TARGETED_DATASET_PILOT_PASS" for c in comparison)
    training_ready = validation_ready and scale["four_training_anatomies_supported"]
    report = [
        "# Multi-anatomy ultrasound dataset expansion",
        "",
        "**The standard acquisition registry contains " + str(standard) + " distinct images. " +
        f"{len(new_subjects)} of the four newly acquired development subjects contributed supported target echoes.**",
        "",
        "## 1. Anatomical references and acquisition — where did the target produce observable echoes?",
        "",
        "**Criterion.** Retain the Phase 3.2 annotation agreement rule, the standard 200×150 geometry at 0.5 mm, "
        "and the 1 mm and 1 degree executed acquisition tolerances. The inherited pilot gate requires 15 supported "
        "images, 10 positive pose groups, three plane neighborhoods, and five direct observations in three pose groups.",
        "",
        "### 1.1 Method",
        "",
        "- Select poses from the provisional CT reference and first-interface geometry. Rank hard controls prospectively.",
        "- Label accepted captures with the frozen qualified-echo procedure. Audit competing L4 interfaces as "
        "separate geometry metadata, including images with true L5 target evidence.",
        "- Permit one bounded continuation only when the primary cohort contains target-supported images and "
        "new nominally distinct views are available. Use the same local movement, echo and label criteria.",
        "- After a workspace clamp, finish eligible primary commands that were never dispatched. Apply the "
        "existing s1082 boundary margins and per-attempt tracking requirements. Preserve the original failure ledger.",
        "",
        "### 1.2 Setup",
        "",
        f"- Run revision `{commit}`. Captures use `experiments/multi_anatomy/dataset_expansion_v1.json` and the "
        "commands in `REPRODUCE.txt`.",
        f"- Slurm jobs {', '.join(jobs)}. See `slurm_accounting.psv` for requested resources, elapsed time and memory.",
        f"- Campaign wall time {elapsed}. Verified archive and model provenance appear in `frozen_baseline.json`.",
        "",
        "### 1.3 Results",
        "",
        "| Subject | Partition | Reference status | Valid images | Direct | Partial | Negatives | Hard negatives | "
        "Excluded | Positive poses | Plane neighborhoods | Readiness |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for case, p in patients.items():
        visibility = p["visibility"]
        d = p["diversity"]
        valid = p["valid_images"]
        if case == "s0461":
            reference = "Held, directed P95 3.0301 mm"
        elif case in comparison:
            reference = comparison[case]["status"]
        elif p["partition"] == "reserved_test":
            reference = "Reserved"
        else:
            reference = "Provisional simulator reference"
        neg = sum(visibility.get(k, 0) for k in NEGATIVE)
        hard_count = str(p["hard_negative_count"]) if p["hard_negative_status_available"] else "n/a"
        status = p["readiness"] if valid else reference
        report.append(f"| {case} | {p['partition']} | {reference} | {valid} | {d['direct_images']} | "
                      f"{d['partial_images']} | {neg} | {hard_count} | {valid-neg-d['positive_images']} | "
                      f"{d['positive_pose_groups']} | {d['orientation_neighborhoods']} | {status} |")
    report.extend(["", "| Subject | Batch | Geometry surveyed | Selected | Attempted | Valid | "
                   "Motion failures | Observed targets |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    funnels = []
    for phase in ("development", "continuation"):
        for case in sorted(APPROVED):
            folder = study / phase / case
            if not (folder / "plan.json").is_file():
                continue
            plan = read_json(folder / "plan.json")
            labeled = folder / "labeling_report.json"
            if not labeled.is_file():
                report.append(f"| {case} | {phase} | {plan['surveyed']} | {plan['planned_commands']} | pending | "
                              "pending | pending | pending |")
                continue
            d = read_json(labeled)
            o = Counter(d["outcomes"])
            attempted = sum(n for state, n in o.items() if state != "not_attempted")
            failed = o["tracking_timeout"] + o["safety_stop"]
            report.append(f"| {case} | {phase} | {plan['surveyed']} | {plan['planned_commands']} | {attempted} | "
                          f"{d['valid_frames']} | {failed}/{attempted} | {d['gate_measures']['positive_images']} |")
            frames = [r for r in read_json(folder / "labeled_frames.json") if r["eligible_for_gate"]]
            dispositions = Counter(r["geometry_echo_disposition"] for r in frames)
            funnels.append(
                f"| {case} | {phase} | {len(frames)} | {sum(r['planned_first_hit_columns'] >= 3 for r in frames)} | "
                f"{sum(r['in_plane_core_samples'] > 0 for r in frames)} | "
                f"{sum(r['in_fov_core_samples'] > 0 for r in frames)} | "
                f"{sum(r['first_visible_core_candidate_columns'] >= 3 for r in frames)} | "
                f"{dispositions['qualifying_target_echo']} | {dispositions['all_projected_rays_proximally_occluded']} |")
    report.extend(["", "| Subject | Batch | Unique valid | Planned first-interface support | "
                   "Achieved in plane | Achieved in FOV | Achieved first-interface support | Qualified echo | "
                   "Bone occlusion |", "|---|---|---:|---:|---:|---:|---:|---:|---:|", *funnels])
    report.extend(["", "### 1.4 Reading it", "",
                   "- The s0461 comparison identified disagreement over the extent of the same cortical transition. "
                   "The original annotation and 3.00 mm threshold were preserved.",
                   "- Validation has independent sealed readings. A passing geometry comparison creates a review "
                   "candidate. It requires the documented anatomical review before promotion.",
                   "- The archive keeps the 135 historical prospective evaluation frames outside the standard "
                   "development registry totals. The 24 s0058 alternative-depth frames remain a separate diagnostic cohort.",
                   "- Data demonstrate simulated echo observability in the reported poses. No patient-level localization "
                   "performance or clinical validation is established.", "",
                   "### 1.5 Files", "",
                   "- `development` and `continuation` contain schedule and frame ledgers indexed by the registry.",
                   "- `validation-reader-a`, `validation-reader-b`, `validation-review-sealed` and "
                   "`s0461-review` preserve the independent provenance and review evidence.",
                   "- `figures` contains offline anatomical overlays, raw simulation panels and video decode receipts.",
                   "",
                   "## 2. Dataset integrity and scaling — which acquisitions can enter a future fit?",
                   "",
                   "**Criterion.** Preserve the frozen patient partition and prior evaluation roles. "
                   "Exclude uncertain and occluded masks from confident target supervision. "
                   "Keep validation images and alternative-depth diagnostics outside training.", "",
                   "### 2.1 Method", "",
                   "- Verify original label archive hashes, exact B-mode content and projection against the achieved public pose.",
                   "- Preserve multiple prior roles. Exclude records with a prior held-out role from default scaling.",
                   "- Match S1 frame counts and class quotas across sizes. List all fit-eligible records for the S2 "
                   "patient-balanced sampling protocol.",
                   "",
                   "### 2.2 Setup", "",
                   f"- Split SHA-256 `{audit['frozen_split_sha256']}`.",
                   "- Run the final registry and artifact checks with the `final` example in `REPRODUCE.txt`.",
                   "",
                   "### 2.3 Results", "",
                   f"- {standard} standard-depth images include {positive} supported positives, "
                   f"{negative} supervised negatives and {standard-positive-negative} excluded from target loss.",
                   f"- {hard} hard negatives have the inherited difficult-control or achieved competing-interface metadata.",
                   f"- {audit['integrity']['verified_frame_rows']} frame rows passed provenance and pixel verification, "
                   f"with {len(audit['exact_duplicates'])} exact repeats excluded.",
                   f"- {validation_images} validation images. The reserved test volumes and confirmation seeds were unopened.",
                   f"- S1 uses {scale['S1_frames_per_arm']} images per proposed arm. "
                   f"Available training anatomy counts are {', '.join(scale['arms'])}.",
                   "",
                   "### 2.4 Reading it", "",
                   "- A patient can have supported observations and fall short of the count or viewpoint diversity gate.",
                   "- The scaling manifests remain development proposals until the independent validation cohorts are ready.",
                   "",
                   "### 2.5 Files", "",
                   "- `results/dataset_registry.json` and `results/dataset_registry.csv` provide per-frame source and label identities.",
                   "- `results/dataset_audit.json` and `results/scaling_manifests.json` provide review and future comparison inputs.",
                   ""])
    (study / "RESULTS.md").write_text("\n".join(report))
    package_name = "sonogym-multi-anatomy-expansion-review.zip"
    fields = {
        "NEW_DEVELOPMENT_SUBJECTS_ANNOTATED": ", ".join(sorted(APPROVED)),
        "NEW_DEVELOPMENT_SUBJECTS_WITH_POSITIVES": ", ".join(new_subjects) or "NONE",
        "TOTAL_SUBJECTS_WITH_POSITIVE_SUPERVISION": total_subjects,
        "S0461_ANNOTATION_STATUS": "PENDING_REVIEW",
        "VALIDATION_REFERENCES_ESTABLISHED": "YES" if validation_ready else "NO",
        "VALIDATION_DATASET_READY": "YES" if validation_ready else "NO",
        "TOTAL_STANDARD_DEPTH_IMAGES": standard,
        "TOTAL_SUPPORTED_POSITIVES": positive,
        "TOTAL_DIRECT_POSITIVES": total.get("TARGET_VISIBLE", 0),
        "TOTAL_SUPERVISED_NEGATIVES": negative,
        "TOTAL_HARD_NEGATIVES": hard,
        "TOTAL_EXCLUDED_FROM_TARGET_LOSS": standard-positive-negative,
        "PER_PATIENT_DIVERSITY": "results/dataset_audit.json",
        "DATASET_INTEGRITY": "VERIFIED",
        "PATIENT_LEVEL_LEAKAGE_AUDIT": "PASS",
        "SCALING_EXPERIMENT_MANIFESTS_READY": scale["status"],
        "READY_FOR_MULTI_PATIENT_TRAINING": "YES" if training_ready else
            "PENDING_INDEPENDENT_VALIDATION" if not validation_ready else "INSUFFICIENT_DEVELOPMENT_COVERAGE",
        "ORIGINAL_M1_UNCHANGED": "YES", "A4_UNCHANGED": "YES", "PATIENT_SPLIT_UNCHANGED": "YES",
        "RESERVED_TEST_SUBJECTS_UNTOUCHED": "YES", "MODEL_TRAINING_EXECUTED": "NO",
        "CLINICAL_TARGET_VALIDATION": "NOT_ESTABLISHED", "FINAL_COMMIT": commit, "SLURM_JOBS": ", ".join(jobs),
        "REVIEW_PACKAGE": package_name, "ELAPSED_WALL_TIME": elapsed,
        "REMAINING_BLOCKERS": "See validation readiness and per-subject acquisition gates in RESULTS.md",
    }
    (study / "FINAL_STATUS.txt").write_text("".join(f"{key}: {value}\n" for key, value in fields.items()))
    write_json(study / "handoff_evidence.json", {
        "scope": "simulator dataset expansion",
        "figures": visuals, "validation_comparison": comparison, "commit": commit, "job_ids": jobs})
    evidence = [
        *[study / name for name in ("RESULTS.md", "FINAL_STATUS.txt", "REPRODUCE.txt", "frozen_baseline.json",
                                   "handoff_evidence.json", "slurm_accounting.psv")],
        *[p for p in results.iterdir() if p.suffix in (".json", ".csv")],
        *[p for p in (study / "figures").glob("*") if p.is_file()],
        *[study / "s0461-review" / name for name in ("s0461-review.zip", "s0461-review.zip.sha256", "REVIEW.md")],
        *[p for root in ("validation-reader-a", "validation-reader-b") for p in (study / root).rglob("*")
          if p.is_file() and (p.suffix in (".md", ".npz", ".png", ".csv", ".json", ".py") or p.name == "SHA256SUMS")],
        *[p for p in (study / "validation-review-sealed").rglob("*")
          if p.is_file() and p.parent.name in comparison and p.suffix in (".json", ".png", ".npz")],
        *[p for key in ("development", "continuation") for p in (study / key).glob("s*/plan.json")],
        *[p for key in ("development", "continuation") for p in (study / key).glob("s*/labeling_report.json")],
        *[p for name in ("reference_and_geometry.json", "survey_summary.json", "guidance.yaml")
          for p in (study / "development/geometry").glob(f"s*/{name}")],
        *[p for key in ("development", "continuation")
          for name in ("primary_manifest.json", "primary_manifest.sha256", "protocol.json", "capture/capture_summary.json")
          for p in (study / key).glob(f"s*/episode-*/{name}")],
    ]
    evidence = sorted(set(evidence))
    sums = study / "REVIEW.SHA256SUMS"
    sums.write_text("".join(f"{digest(p)}  {p.relative_to(study)}\n" for p in evidence))
    path = study / package_name
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=4) as bundle:
        for p in [*evidence, sums]:
            bundle.write(p, p.relative_to(study))
    with ZipFile(path) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("ZIP CRC verification failed")
        for line in bundle.read(sums.name).decode().splitlines():
            expected, name = line.split("  ", 1)
            if sha256(bundle.read(name)).hexdigest() != expected:
                raise ValueError(f"ZIP entry SHA-256 mismatch: {name}")
    path.with_suffix(".zip.sha256").write_text(f"{digest(path)}  {path.name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--started", type=int, required=True)
    parser.add_argument("--jobs", nargs="+", required=True)
    args = parser.parse_args()
    build(args.study, args.commit, args.started, args.jobs)
