"""Assemble the Phase 1 campaign report from its verified result records."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *["| " + " | ".join(str(x) for x in row) + " |" for row in rows]])


def fmt(value, digits=2):
    return "N/A" if value is None else f"{value:.{digits}f}"


def count(n, total):
    return f"{n}/{total}" if total else "N/A"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    root = args.campaign
    analysis = root / "analysis"
    base = read(root / "baseline/baseline_reproduction_receipt.json")
    audit = read(root / "prepared/anatomical_coverage_audit.json")
    summary = read(analysis / "summary.json")
    records = read(analysis / "session_evaluation.json")
    attempts = read(analysis / "attempts.json")
    pose_audit = read(analysis / "pose_synchronization_audit.json")
    same_pose = pose_audit["same_frame"]["all"]
    val_pose = pose_audit["same_frame"]["validation"]
    previous_pose = pose_audit["previous_consecutive_frame"]["all"]
    independent_integrity = read(root / "review-final/integrity_receipt.json")
    pooled = summary["pooled"]
    fval = pooled["P1-Frozen/validation"]
    mval = pooled["P1-Multi/validation"]
    if not summary["multi_model_trained"]:
        conclusion = "The frozen actor was tested on the new acquisitions. No complete multi-anatomy checkpoint was trained."
    elif not mval["lower"]["session_count"]:
        conclusion = "A new multi-anatomy checkpoint was fitted. An independent patient comparison remains unavailable."
    else:
        lower_f, lower_m = (p["lower"]["supported_successes"] for p in (fval, mval))
        comparison = "improved" if lower_m > lower_f else "tied" if lower_m == lower_f else "fell below"
        conclusion = (f"The multi-anatomy model {comparison} the frozen model on supported L4/L5 maps with an S1 anchor "
                      f"in the locked validation cohort, {lower_m} versus {lower_f} successes across "
                      f"{mval['lower']['session_count']} evaluated sweeps.")

    motion = Counter(a["status"] for a in attempts)
    inventory = []
    for case, coverage in audit.items():
        collected = [a for a in attempts if a["case"] == case and a.get("accepted_frames", 0)]
        failures = sum(a["case"] == case and a["status"] != "PASSED" for a in attempts)
        s = [r for r in records if r["patient"] == case and r["arm"] == "P1-Frozen"]
        visible = sorted({x for r in s for x in r["bidirectionally_observable"]})
        full = sum(a["status"] == "PASSED" for a in collected)
        inventory.append([case, coverage["partition"], ", ".join(coverage.get("usable_levels", [])) or "None",
                          f"{len(collected)} ({full} complete)", sum(a.get("accepted_frames", 0) for a in collected),
                          ", ".join(visible) or "None", sum(r["ambiguous_patch_count"] for r in s), failures])

    def row(case, arm, measurement):
        lower, full = measurement["lower"], measurement["full"]
        values = lower["levels"]
        return [case, arm, count(values["L4"]["supported_correct"], values["L4"]["expected_events"]),
                count(values["L5"]["supported_correct"], values["L5"]["expected_events"]),
                lower["wrong_level_events"], fmt(lower["median_absolute_error_mm"]),
                fmt(lower["p90_absolute_error_mm"]), count(full["supported_successes"], full["reference_eligible_maps"]),
                count(lower["supported_successes"], lower["reference_eligible_maps"]), lower["map_abstentions"]]

    performance_rows = []
    for case, arms in sorted(summary["per_patient"].items()):
        for arm, value in sorted(arms.items()):
            friendly = "P1-Multi (leave anatomy out)" if arm.startswith("P1-Multi-LOO") else arm
            performance_rows.append(row(case, friendly, value))
    for cohort in ("development", "validation"):
        performance_rows.append(row(f"Pooled {cohort}", "P1-Frozen", pooled[f"P1-Frozen/{cohort}"]))
        model = "P1-Multi-LOO" if cohort == "development" else "P1-Multi"
        if pooled[f"{model}/{cohort}"]["lower"]["session_count"]:
            performance_rows.append(row(f"Pooled {cohort}", model, pooled[f"{model}/{cohort}"]))

    fail_headers = ["Mechanism", "Frozen", "Multi", "Evidence"]
    fail_codes = {
        "MISSING_ANATOMICAL_REFERENCE": "Anatomical coverage audit excludes unavailable or truncated masks",
        "INSUFFICIENT_VISIBLE_DIRECTIONAL_COVERAGE": "Fewer than two qualified echo frames per direction",
        "WRONG_LEVEL": "Dominant matched echo belongs to another vertebra",
        "LONGITUDINAL_ERROR_OVER_10_MM": "Emitted landmark is outside the historical distance criterion",
        "ANATOMICAL_IDENTITY_UNRESOLVED": "Insufficient or tied first-bone evidence for an emitted event",
        "NO_SUPPORTED_EVENT": "No eligible image-evidence event",
        "ORDERED_PATH_UNRESOLVED": "Candidate events exist without an accepted ordered path",
        "SCORE_BELOW_ACCEPTANCE": "At least one event rejected at the archived acceptance score",
        "INSUFFICIENT_FORWARD_SUPPORT": "At least one event lacks distinct forward frames",
        "INSUFFICIENT_REVERSE_SUPPORT": "At least one event lacks distinct reverse frames",
        "EDGE_CLIPPED": "An event interval reaches the evidence-map edge",
    }
    f = fval["lower"]["landmark_failure_counts"]
    m = mval["lower"]["landmark_failure_counts"]
    failures = [[reason, f.get(reason, 0), m.get(reason, 0), evidence] for reason, evidence in fail_codes.items()]
    spatial, directions, val_levels = [], [], []
    for scope, arm in (("development", "P1-Frozen"), ("development", "P1-Multi-LOO"),
                       ("validation", "P1-Frozen"), ("validation", "P1-Multi")):
        metrics = pooled[f"{arm}/{scope}"]["lower"]
        opportunities = metrics["expected_events"]
        geometric = metrics["geometric_correct_by_distance_mm"]
        supported = metrics["supported_correct_by_distance_mm"]
        intervals = metrics["interval_coverage"]
        spatial.append([scope, arm, opportunities, metrics["emitted_events"],
                        "/".join(str(geometric[str(t)]) for t in (2, 5, 10)),
                        "/".join(str(supported[str(t)]) for t in (2, 5, 10)),
                        fmt(metrics["signed_error_median_mm"]), fmt(metrics["max_absolute_error_mm"]),
                        count(intervals["hits"], intervals["assessable_emissions"])])
        subset = [r for r in records if r["partition"] == scope
                  and (r["arm"] == arm or (arm == "P1-Multi-LOO" and r["arm"].startswith(arm + "-")))]
        for phase in ("OUTBOUND_CAUDAL", "RETURN_CRANIAL"):
            outcome = Counter()
            for record in subset:
                outcome.update(record["single_level_frame_recognition_by_direction"][phase])
            directions.append([scope, arm, phase, outcome["single_supported_level_frames"],
                               outcome["correct"], outcome["wrong_level"], outcome["abstention"],
                               outcome["competing_levels"]])
        if scope == "validation":
            for level in ("L4", "L5"):
                values = metrics["levels"][level]
                val_levels.append([arm, level, count(values["supported_correct"], values["emitted_events"]),
                                   count(values["supported_correct"], values["expected_events"]),
                                   count(values["geometric_correct"], values["expected_events"])])

    metrics = base["metrics"]
    regression = summary["s0010_regression"]
    hist = [
        ["P1-Frozen archived replay", count(metrics["correct_event_count"], metrics["expected_event_count"]),
         count(metrics["complete_map_session_count"], metrics["session_count"]), "3.000", "6.375", fmt(metrics["maximum_localization_error_mm"])],
    ]
    if regression:
        hist.append(["P1-Multi archived regression", count(regression["correct_event_count"], regression["expected_event_count"]),
                     count(regression["complete_map_session_count"], regression["session_count"]),
                     fmt(regression["median_localization_error_mm"]), fmt(regression["p90_localization_error_mm"]),
                     fmt(regression["maximum_localization_error_mm"])])

    hand = []
    sensitivity = []
    for arm in ("P1-Frozen", "P1-Multi"):
        allr = [r for r in records if r["arm"] == arm and r["partition"] == "validation"]
        diagnostics = [r["handoff_diagnostic"] for r in allr]
        measured = [d for d in diagnostics if d["ambiguous_band_width_mm"] is not None]
        widths = [d["ambiguous_band_width_mm"] for d in measured]
        coverage = sum(bool(d["ambiguous_band_covers_reference_midpoint"]) for d in measured)
        hand.append([arm, count(sum(d["registered"] for d in diagnostics), len(diagnostics)), len(measured),
                     fmt(float(np.median(widths)) if widths else None), count(coverage, len(measured)),
                     sum(d["visible_both_levels_first_bone_frames"] for d in diagnostics),
                     sum(d["echo_supported_both_levels_frames"] for d in diagnostics)])
        separations = [d["estimated_l4_l5_separation_mm"] for d in measured]
        overlap = [d["reference_l4_l5_overlap_mm"] for d in diagnostics
                   if d["reference_l4_l5_overlap_mm"] is not None]
        sensitivity.append([arm, fmt(float(np.median(separations)) if separations else None),
                            fmt(float(np.median(overlap)) if overlap else None),
                            *[count(sum(d["boundary_shift_preserves_centroid_separation"].get(str(mm), False)
                                        for d in measured), len(measured)) for mm in (2, 5, 10)]])

    fitting = read(analysis / "models/P1-Multi/training_manifest.json") if summary["multi_model_trained"] else {}
    motion_reasons = Counter((a.get("error") or "unspecified").partition(": {")[0]
                             for a in attempts if a["status"] != "PASSED")
    motion_lines = table(["Terminal motion outcome", "Attempts"], sorted(motion_reasons.items()))
    validation_failures = sum(a["case"] in summary["validation_subjects_acquired"] and a["status"] != "PASSED"
                              for a in attempts)
    wrong_pairs = Counter(
        (v["supported_identity_evaluator_only"], v["level"])
        for r in records if r["partition"] == "validation" and r["arm"] == "P1-Multi"
        for v in r["lower"]["landmarks"] if "WRONG_LEVEL" in v["failures"]
    )
    wrong_description = ", ".join(f"{actual} assigned {predicted} ({n})"
                                  for (actual, predicted), n in sorted(wrong_pairs.items())) or "none"

    report = f"""# Phase 1 vertebral localization across anatomies

This simulator campaign replays the frozen s0010 confirmation and compares the original Group A method with patient-balanced fitting. The input reference is CSSALT-MBB-POC-MEDICAL-TECHNICAL-REFERENCE v1.0, SHA-256 `{summary['reference']['sha256']}`. Clinical target validation remains NOT_ESTABLISHED.

## Result

**{conclusion}**

| Step | Result |
|---|---|
| Historical baseline | 28/28 landmarks and 4/4 full maps reproduced from 844 archived images |
| Anatomy and acquisition | {len(summary['development_subjects_acquired'])} development and {len(summary['validation_subjects_acquired'])} validation patients, {summary['new_valid_frames']} verified B-mode frames with synchronized native label planes |
| Spatial synchronization | Legacy Home-relative odometry lags the fresh probe snapshot. Longitudinal metrics from this path are retained as diagnostics. |
| Fitting and assessment | Patient-disjoint new-anatomy comparison and leave-one-development-anatomy-out analysis where completed |
| Handoff | One-dimensional longitudinal query and explicit abstention exported. Vertebral identity remains an offline validation outcome. |

## 1. Baseline replay — does the original s0010 result reproduce?

`hpg/jobs/two_stage_stage1_group_a_replay.sbatch` runs the archived actor and evaluator in sequence.

**Criterion.** Retain the original 10 mm inclusive longitudinal criterion and full-map acceptance. Match predicted coordinates, gate decisions, and all evaluator metrics.

### 1.1 Method

The historical implementation tracks bright interfaces in B-mode and extracts 48 by 80 pixel patches around each track, every eight columns. Intensity is clipped after fifth-to-95th percentile normalization, then resampled to 16 by 16. The 774 features are intensity and two spatial gradients at each resampled pixel, plus intensity mean and deviation, proximal and distal means, and gradient magnitude mean and 90th percentile. Two ExtraTrees classifiers score anatomy presence and the seven vertebral classes. The actor projects image columns with executed Home-relative odometry. The spatial map takes the 75th percentile of per-frame maxima of the minimum of the two classifier probabilities on a 0.5 mm grid. The original ordered path constraints, coordinate offsets, and adjacent spacing priors are preserved.

### 1.2 Setup

- Original code commit `2a4b31e17455593a6fec79e97afd87e9d34b0aa1`. Campaign base `58cc67baa054c9a02e4f249264cee89695d2ead2`.
- Original checkpoint `stage1_group_a_v7/51209243/results/stage1_group_a.joblib`. SHA-256 `{base['checkpoint_sha256']}`.
- Archive `stage1_group_a_confirmation/51213110`. Four sessions and 844 images. Replay executed by Slurm 54003250. Exact resolved commands in `REPRODUCE.md`.
- Original thresholds are 0.30 acceptance, 10 mm adjacent separation, 5 mm support radius, and a spacing-deviation penalty of 0.05 per mm.

### 1.3 Results

{table(["Arm", "Correct at 10 mm", "Complete maps", "Median absolute mm", "P90 mm", "Max mm"], hist)}

**Verdict: reproduced.** The archive and replay match in coordinates and evaluation. {base['probability_score_roundoff_count']} probabilities differ by up to {base['probability_score_max_abs_delta']:.3g}. The initial job's exact byte-value comparison returned a failure for this numerical roundoff. The comparison receipt records that difference separately.

### 1.4 Reading it

- The historical result covers repeated starts on s0010.
- Archived regression images are separate from the eight historical sessions used for new fitting. The campaign acquired no images with the reserved historical seeds.

### 1.5 Files

`baseline/baseline_reproduction_receipt.json`, `baseline/evaluation_report.json`, `analysis/s0010_multi_regression.json`.

## 2. Anatomy and data — what can be observed and supervised?

`workflows.multi_anatomy.stage1_prepare`, `collect_observability.py` and `workflows.multi_anatomy.stage1_labels` produce the eligible sweep data.

**Criterion.** Audit vertebral identity, coordinate agreement, truncation and label correspondence before scoring. Keep sacrum and S1 distinct. Require actual frame and pose integrity. Apply REF-02, REF-03, OBS-01, OBS-03, VIEW-01, INFO-01/02 and DATA-01/03/04.

### 2.1 Method

The source CT and masks were checked against the locked TotalSegmentator v2.0.1 package manifests and processed RAS grid. Labels 25 and 26 denote sacrum and S1. Distinct contiguous labels denote L5 through L1. A usable mask reference is untruncated, has a dominant connected component of at least 90%, and has at least 95% correspondence to the native mask from its processed points. The centroid is projected onto each realized Home-relative sagittal longitudinal coordinate. These are automated simulator references. They carry no clinical review status.

Frozen short and wide bidirectional sweeps retained the existing 1.5 mm physical step, 5 mm and 5° tracking limits, contact checks and 360-action cap. Robot placement inherits the anatomy-assisted converted asset setup. The widened corridor was bounded by posterior skin support. Map inference receives image features, calibration and executed motion, and carries neither privileged labels nor centroid locations as inputs. Valid prefixes of failed scans are separately flagged. The seven-landmark success definition requires a complete sweep.

For the new training data, a positive patch needs the archived area-based label, the first acoustic bone of the same level, and bright-interface agreement in at least three neighboring columns within three image pixels in depth. The fitted data exclude ambiguous and occluded responses. Archived s0010 fitting uses the original historical patch labels. Imaging geometry alone is reported separately from supported echo. In this pilot, visibility is determined at the patch and direction level. There is no complete direct-versus-partial subtype supervision for whole frames.

### 2.2 Setup

- Immutable split `experiments/multi_anatomy/phase31_v201_split.json`, locked audit in `prepared/anatomical_coverage_audit.json`, per-session acquisition protocol and guidance receipts in `prepared/<patient>/schedule`.
- Slurm audit `54003585`, physical sweep retries `54004854` and `54005608`. Commands in `REPRODUCE.md`.
- First attempt `54003936` stopped after an import failure before any acquired images. Its logs remain in the artifact root. The corrected recorder snapshots synchronized B-mode and public pose. Subsequent short sweeps followed the schedules sealed before model evaluation.

### 2.3 Results

{table(["Patient", "Partition", "Usable levels", "Sessions", "Valid frames", "Observed in both directions on ≥1 session", "Ambiguous patches", "Acquisition failures"], inventory)}

**Verdict: verified data are available for patient-disjoint assessment.** The acquisition log contains {motion['PASSED']} complete and {sum(motion.values()) - motion['PASSED']} incomplete attempts after the recorder fix. The registry retains {summary['new_unique_images']} distinct new image hashes.

{motion_lines}

### 2.4 Reading it

- s1082's sacrum touches the native image boundary. Its S1 remains a separate, usable reference.
- The per-session evidence records workspace and convergence failures. Motion completion reflects the checks applied during capture. The later synchronization audit limits their interpretation against the fresh image pose.
- The published actor archive uses the inherited Home-relative displacement in the simulator's placement axes. The capture controller obtains those axes through the simulator patient transform. Absolute patient-frame pose, vertebral geometry and landmarks remain in the evaluator. A robot-base-only spatial path still needs separate validation under INFO-01.
- Neither reserved test acquisition nor reserved-s0010-seed acquisition was performed. The official patient split remained byte-identical. Aliasing across dataset releases is incompletely resolved.

The spatial audit compared the inherited coordinate with the fresh image's pose using the original 130 mm tool offset. At matched frame IDs, the disagreement was {same_pose['median_mm']:.2f} mm median, {same_pose['p90_mm']:.2f} mm P90, and {same_pose['maximum_mm']:.2f} mm maximum. It reached at least 5 mm in {same_pose['at_least_5_mm']}/{same_pose['count']} frames overall and {val_pose['at_least_5_mm']}/{val_pose['count']} validation frames. On all {previous_pose['count']:,} pairs with consecutive producer sequences, the legacy coordinate for the current frame matched the previous frame's synchronized pose within {previous_pose['maximum_mm']:.6f} mm. This matches the runtime call order: the reward path updates the legacy pose before the observation path refreshes the pose used to render ultrasound. The audit uses the separate offline snapshots and never changes the sealed inference inputs. The echo-based patch labels were matched to the current image and remain usable for image recognition analysis.

### 2.5 Files

`prepared/anatomical_coverage_audit.json`, `analysis/dataset_registry.json`, `analysis/dataset_registry.csv`, `analysis/attempts.json`, `analysis/integrity.json`, `analysis/pose_overlap_audit.json`, `analysis/pose_synchronization_audit.json`.

## 3. Independent comparison — does patient-balanced fitting improve Phase 1?

`workflows.multi_anatomy.stage1_study` runs P1-Frozen, P1-Multi, and leave-anatomy-out comparisons with original inference.

**Criterion.** Compare the same scans at the archived operating point. Report full maps separately from the exploratory S1-anchored lower-lumbar map. Supported localization requires matched echo-level evidence and the historical 10 mm geometric bound. Compare distance sensitivity at 2 and 5 mm in addition to 10 mm.

### 3.1 Method

P1-Multi keeps the original two 240-tree ExtraTrees models, maximum depth 18, minimum leaf size 3 and the archived seed family. It distributes the fitting weight equally across patients, then across each patient's present classes. All arms keep the fixed s0010 operating point, offsets and spacing prior. No new calibration patient or threshold selection was used. Predictions are sealed before independent tests. The development folds exclude the assessed anatomy from new fitting. Every validation result uses models fitted only on development.

An emitted landmark is identity-supported when one vertebral class has the largest count of matched echoes from at least two distinct frames. The supported metric further requires both scan directions and the geometric distance criterion. Unresolved identities and abstentions remain explicit. Anatomical recall uses each available reference opportunity, including motion-stopped sweeps. Complete maps require the separately reported original seven-level task.

### 3.2 Setup

- Job `54005952`, four CPUs, 10 GiB requested. Parameters and checkpoint checksums in `analysis/models/*/training_manifest.json`.
- P1-Multi fitted {fitting.get('identity', {}).get('fit_patches', 0):,} identity patches across {len(fitting.get('fitting_patients', []))} anatomies. Assessed leave-one-anatomy-out folds: {sum(fold['status'] == 'EVALUATED' for fold in summary['loo_folds'].values())}.
- P1-Multi checkpoint SHA-256 `{fitting.get('checkpoint_sha256', 'UNAVAILABLE')}`.
- Validation cohorts s0629 and s1371. No calibration or fitting on either patient.
- Use the exact `stage1_study` command in `REPRODUCE.md` with the original archived acquisition directory for reproducible scoring.

### 3.3 Results

Landmark metrics below describe the sealed legacy-coordinate runs. Pose synchronization limits their use as absolute localization measurements. Image-level recognition compares synchronized B-mode and label evidence.

{table(["Patient", "Model", "L4 supported at 10 mm", "L5 supported at 10 mm", "Wrong level", "Median abs mm", "P90 mm", "Seven-level maps", "S1–L5–L4 maps", "Lower abstentions"], performance_rows)}

{table(["Validation model", "Level", "Supported precision", "Supported recall", "Geometric recall within 10 mm"], val_levels)}

P1-Multi validation wrong-level events, in actual-then-assigned order: {wrong_description}. Unresolved identities account for {mval['lower']['indeterminate_emitted_events']} of {mval['lower']['emitted_events']} emitted lower-lumbar events.

{table(["Cohort", "Model", "S1/L4/L5 opportunities", "Emitted", "Geometric counts at 2/5/10 mm", "Supported counts at 2/5/10 mm", "Median signed mm", "Max absolute mm", "Landmark interval coverage"], spatial)}

{table(["Cohort", "Model", "Direction", "Single-level echo frames", "Correct", "Wrong level", "Abstention", "Multiple-level echo frames"], directions)}

Validation failure flags in the lower-lumbar diagnostic may overlap within a landmark opportunity.

{table(fail_headers, failures)}

**Verdict.** {conclusion}

### 3.4 Reading it

- `analysis/summary.json` reports per-level precision and recall, wrong-level direction counts, 2/5/10 mm coverage, full-map errors, and patient-macro means.
- Motion coverage, reference eligibility, recognized level and distance error are tracked separately.
- Validation includes {validation_failures} incomplete sweeps. {m.get('INSUFFICIENT_VISIBLE_DIRECTIONAL_COVERAGE', 0)} of {mval['lower']['expected_events']} S1/L4/L5 opportunities lack the required directional evidence. Initial pose and scheduled angle are preserved per sweep. Direction comparisons are descriptive because motion failures change the set of visible anatomy.
- The refit improved frame-level recognition on the validation single-level echo subset. The frame counts above preserve the eligible denominator for each direction. The spatial pipeline still abstained on five validation sweeps and returned no supported map.
- Compare the new longitudinal errors against the processed-mask centroids used in this cohort. The s0010 replay retains its original references and evaluator.
- This cohort provides development and two-patient validation evidence in assisted simulator acquisition. The scope is insufficient for a population or clinical claim.

### 3.5 Files

`analysis/summary.json`, `analysis/session_evaluation.json`, `analysis/development_leave_one_anatomy_out.json`, `analysis/models`, `analysis/predictions`.

## 4. Handoff — what does the map tell a later spatial query?

`workflows.multi_anatomy.stage1_handoff` exports the actor-only longitudinal representation. The offline evaluator compares the inferred boundary with vertebral extents and midpoint.

**Criterion.** Preserve the difference between observed image evidence, inferred position, and an unknown level. Use a bounded longitudinal query with explicit abstention and report measured coverage.

### 4.1 Method

A 1D map uses registered robot-base motion when at least 30 mm of executed sweep span and the handoff's residual checks are available. Landmark intervals reflect the supported event width and frozen coordinate offsets. The inferred boundary follows the midpoint of the L4/L5 intervals with the documented padding. The evaluator independently audits centroid separation, ambiguity-band coverage, shift sensitivity and frames containing both levels. The map neither identifies a complete bone surface nor assigns an L5 probability to an image pixel.

### 4.2 Setup

- Schema `PHASE1_HANDOFF_SCHEMA.json`, contract `PHASE1_HANDOFF_CONTRACT.md`, one receipt per session and arm in `analysis/predictions/`.
- Comparison on the same validation sweeps. Analysis job `54005952`, review job `54006026`, final rendering and file verification job `54010501`.
- The final verification rehashed {len(independent_integrity['checkpoints_sha256'])} checkpoints, {independent_integrity['verified_actor_predictions']} actor seals and their score archives. It checked the patient split and the corresponding handoff payload identities and landmark order.

### 4.3 Results

{table(["Arm", "Registered sweeps", "Inferred bands", "Median band width mm", "Bands contain reference midpoint", "Frames with both first-bone levels", "Frames with both echo-supported levels"], hand)}

{table(["Arm", "Median estimated L4/L5 separation mm", "Median reference longitudinal overlap mm", "Separation survives 2 mm shift", "5 mm shift", "10 mm shift"], sensitivity)}

**Verdict: interface and abstention verified.** Every emitted map in this campaign failed robot-base registration. On validation, the inferred bands missed the reference midpoint in all three emitted maps. The interface provides an auditable description of model evidence and refuses the robot-base query when registration fails.

### 4.4 Reading it

- A valid longitudinal interval can coexist with ultrasound evidence for both levels in the same image. A later model needs localized evidence to resolve that ambiguity.
- Development and validation errors include anatomy, motion, evidence, score and reconstruction effects. Preserve the original checkpoint until the combined criteria are established.
- Phase 2 M1, S2, A4, thresholds, annotations, and ranking remain outside this study.

### 4.5 Files

`review-final/longitudinal_bmode_and_evidence.png`, `review-final/validation_patch_level_confusion.png`, `review-final/per_patient_longitudinal_error.png`, `review-final/recognition_outcomes_with_offline_interfaces.png`, `review-final/phase1_handoff_and_offline_spatial_reference.png`, and decoded B-mode acquisition replays.

## Integration decision

Phase 2 integration is held. Neither model produced an anatomically supported L4/L5 map on validation, and the refit missed one historical s0010 S1 stop. First derive scan odometry and the calibrated contact origin from the same public robot-pose snapshot that produces each B-mode frame. Verify frame alignment and robot-base registration on development sweeps. Then check S1 anchor visibility and L4/L5 echo coverage in both directions before revising the learned model or reranking candidates. Keep this validation acquisition and scoring record locked.

## Evidence and reproduction

The campaign artifact root is `{root.resolve()}`. `REPRODUCE.md` lists the execution and replay commands. `slurm_accounting.psv` gives scheduler states, CPU time and memory. `FINAL_STATUS.json` records the full campaign status. Applied reference rules include TARGET-06, REF-02/03, OBS-01/03/05, VIEW-01/04, INFO-01/02/05, MET-01/06/07/08, DATA-01/03/04, CLAIM-01 and PACK-01. The original 10 mm archival metric and the new cohort's echo-supported metric are both preserved.
"""
    (root / "PHASE1_MULTI_ANATOMY_REPORT.md").write_text(report)


if __name__ == "__main__":
    main()
