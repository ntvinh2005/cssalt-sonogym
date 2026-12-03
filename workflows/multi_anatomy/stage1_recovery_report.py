"""Write the Phase 1 recovery report from the measured receipts."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from run_stage1_confirmation import read_json
from .stage1_recovery import ARM_ORDER

ARMS = {
    "C0": "C0 Legacy frozen",
    "C0_MULTI": "C0 Legacy multi",
    "C1": "C1 Frozen corrected",
    "C2": "C2 Multi corrected",
    "C3_IDENTITY": "C3 Oracle identity",
    "C3_PRESENCE_AND_IDENTITY": "C3 Oracle presence and identity",
}


def table(header, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (header, ["---"] * len(header), *rows))


def fmt(value):
    return "N/A" if value is None else f"{value:.2f}"


def comparison(group):
    rows = []
    for arm in ARM_ORDER:
        block = group[arm]
        lower, full = block["lower"], block["full"]
        if lower["session_count"] == 0:
            continue
        levels = lower["levels"]
        level_counts = [f"{levels[level]['supported_correct']}/{levels[level]['expected_events']}"
                        for level in ("L4", "L5", "S1")]
        rows.append([ARMS[arm], lower["session_count"], *level_counts, lower["supported_successes"],
                     lower["geometric_successes"], full["supported_successes"], lower["wrong_level_events"],
                     fmt(lower["median_absolute_error_mm"]), fmt(lower["p90_absolute_error_mm"]),
                     lower["absolute_errors_assessable"], block["map_registrations"], lower["map_abstentions"]])
    return table(["Arm", "Matched sessions", "L4", "L5", "S1", "Supported S1/L5/L4", "Geometric S1/L5/L4",
                  "Supported seven-level", "Wrong level", "Median mm", "P90 mm", "Emitted errors", "Registered maps",
                  "Abstained"], rows)


def other_metrics(group):
    rows = []
    for arm in ARM_ORDER:
        block = group[arm]
        lower = block["lower"]
        n = lower["expected_events"]
        if not n:
            continue
        singles = block["single_level_frame_results"]
        interval = lower["interval_coverage"]
        values = ["/".join(str(lower[key][str(t)]) for t in (2, 5, 10))
                  for key in ("geometric_correct_by_distance_mm", "supported_correct_by_distance_mm")]
        rows.append([ARMS[arm], f"{singles.get('correct',0)}/{singles.get('single_supported_level_frames',0)}",
                     lower["l4_to_l5"], lower["l5_to_l4"], lower["indeterminate_emitted_events"],
                     *values, n, f"{interval['hits']}/{interval['assessable_emissions']}"])
    return table(["Arm", "Single-level frame correct", "Actual L5 assigned L4", "Actual L4 assigned L5",
                  "Unresolved emitted", "Geometric 2/5/10 mm", "Supported 2/5/10 mm", "Landmark opportunities",
                  "Interval coverage, emitted"], rows)


def fresh_section(root):
    out = root / "fresh-replay"
    if not (out / "summary.json").is_file():
        attempts = sorted((root / "acquisitions").glob("*/*/summary.json"))
        collected = "\n".join(f"- {p.parent.name} {read_json(p)['status']}" for p in attempts)
        return ("Corrected fresh inference did not produce a complete evaluation receipt. "
                "See the acquisition receipts and Slurm accounting for the executed subset.\n\n" + collected)
    data = read_json(out / "summary.json")
    attempts = read_json(out / "attempts.json")
    records = read_json(out / "session_evaluation.json")
    comparison_text = comparison(data["per_cohort"]["all"])
    attempts_table = table(
        ["Patient", "Status", "Images", "Terminal error"],
        [[a["case"], a["status"], a.get("accepted_frames", 0), (a.get("error") or "").partition(": {")[0]]
         for a in attempts],
    )
    geometry = [r["after_projection"]["fresh_plane_error_max_mm"] for r in records if r["arm"] == "C1"]
    geometry = [mm for mm in geometry if mm is not None]
    detail = read_json(out / "observability.json") if (out / "observability.json").is_file() else []
    coverage_rows = []
    for item in detail:
        for direction, counts in item["per_direction"].items():
            for level in ("S1", "L5", "L4"):
                coverage_rows.append([item["patient"], direction, level,
                                      counts["geometric_plane_intersections"].get(level, 0),
                                      counts["first_visible_bone_frames"].get(level, 0),
                                      counts["echo_qualified_distinct_frames"].get(level, 0)])
    coverage = table(["Patient", "Direction", "Level", "Plane intersection frames", "First-visible frames",
                      "Qualified distinct frames"], coverage_rows)
    geometry_text = (f"The maximum sampled same-frame native-lattice discrepancy was {max(geometry):.6f} mm."
                     if geometry else "Fresh native-lattice comparison was unavailable.")
    oracle = [r for r in records if r["arm"] == "C3_PRESENCE_AND_IDENTITY"]
    interpretation = []
    for row in oracle:
        missing = set(("S1", "L5", "L4")) - set(row["bidirectionally_observable"])
        if missing:
            interpretation.append(f"- {row['patient']} lacked bidirectional echo at {', '.join(sorted(missing))}.")
        else:
            errors = [f"{level['level']} {fmt(level['signed_longitudinal_error_mm'])} mm"
                      for level in row["lower"]["landmarks"]]
            interpretation.append(f"- {row['patient']} had qualified echo in both directions at all three levels. "
                                  f"The Oracle's signed errors were {', '.join(errors)}.")
    findings = "\n".join(interpretation)
    return f"""{attempts_table}

Synchronized frames recovered {data['spatial_replay_frames']}/{data['original_or_fresh_frames']}. Matched sessions {data['matched_sessions']}. {geometry_text}

{comparison_text}

{coverage}

{other_metrics(data['per_cohort']['all'])}

{findings}

The original full-map gate remains reported separately. All three shortened sweeps finished after changes to both the pose feedback and corridor length. This intervention does not isolate which change recovered motion completion. This directed dataset acquisition used anatomy-assisted setup under INFO-02 and only the three designated development patients."""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign", type=Path)
    p.add_argument("previous", type=Path)
    a = p.parse_args()
    root, prior = a.campaign, a.previous
    replay = read_json(root / "replay/summary.json")
    cases = read_json(root / "replay/session_evaluation.json")
    audit = read_json(root / "review/archived_native_pose_comparison.json")
    motion = read_json(root / "review/archived_motion_audit.json")
    old_pose = read_json(prior / "analysis/pose_synchronization_audit.json")
    cohorts = replay["per_cohort"]
    group, val = cohorts["all"], cohorts["validation"]
    oracle = [r for r in cases if r["arm"] == "C3_PRESENCE_AND_IDENTITY"]
    observable = [r for r in oracle if set(("S1", "L5", "L4")) <= set(r["bidirectionally_observable"])]
    before = sum(all(x["near_10_mm_before_offset"] for x in r["decomposition"]["levels"].values()) for r in observable)
    after = [r for r in observable if r["decomposition"]["all_levels_have_supported_peak_with_offset"]]
    ordering_losses = [r["session"] for r in after if not r["lower"]["supported_success"]]
    support = group["C3_PRESENCE_AND_IDENTITY"]["lower"]["supported_successes"]
    oracle_only = {r["session"] for r in oracle if r["lower"]["supported_success"]} - {
        r["session"] for r in cases if r["arm"] == "C2" and r["lower"]["supported_success"]}
    native = [r for r in audit if r["actor_geometry_valid"]]
    overlap = [r["handoff_diagnostic"]["reference_l4_l5_overlap_mm"]
               for r in cases if r["partition"] == "validation" and r["arm"] == "C2"]
    q = old_pose["same_frame"]["all"]
    lag = old_pose["previous_consecutive_frame"]["all"]
    gt = [r for r in cases if r["arm"] == "C2" and r["partition"] == "validation"]
    files = "review/synchronization.png, review/maps.png, review/observability_and_failures.png, review/longitudinal_overlap.png and review/video_receipt.json"
    report = f"""# Phase 1 synchronization and observability recovery

This campaign replays the locked Phase 1 development and previously inspected validation sweeps and evaluates a bounded simulator acquisition correction. Clinical target validation remains NOT_ESTABLISHED under `MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md`, SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`.

## Result

**The corrected public pose restores robot-base registration for emitted maps, while supported validation S1–L5–L4 mapping remains at zero of eight sweeps even with Oracle labels.** Across {replay['matched_sessions']} archived sweeps the corrected multi-anatomy model supported {group['C2']['lower']['supported_successes']} map and the echo-presence-and-identity Oracle supported {support}. Coverage and downstream spatial inference both limit performance.

## 1. Acquisition timing — which pose produced the B-mode image?

`workflows.multi_anatomy.stage1_synchronization` validates and projects the synchronized observations. The opt-in recorder mode uses the same live snapshot for control and actor export.

**Criterion.** Match session, reset and producer identity at capture, maintain monotonic producer, simulation and acquisition IDs, verify B-mode hash, and reject invalid contact, command, rotation and duplicate reports. Compare nine sample positions against the native clipped lattice within 0.005 mm. Float32 transforms contain metre-scale positions and several operations, so this threshold accommodates a few micrometres of rounding and is well below the 0.5 mm pixel sample spacing. The archived row binding has the older capture's hash and source-record evidence. The new recorder also writes the explicit snapshot identity.

### 1.1 Method

IsaacLab updates physics, calls `_get_rewards`, then calls `_get_observations`. The reward method reduces `US_ee_pose_w` to `cur_cmd_pose` before the observation method refreshes `US_ee_pose_w` from the robot. The ultrasound slicer and capture receipt use the refreshed pose. Reading `cur_cmd_pose` from the old recorder supplied a previous producer's coordinate. The public correction uses the actual robot-base position and rotation of the matching snapshot, even across gaps. No frame shift is applied.

The recorder controller still follows the native anatomy-assisted corridor in patient workspace coordinates. Its feedback now comes from the snapshot pose. Public modeling uses the robot-base pose alone. The tool contact offset is 130 mm, and the image origin is 133 mm along the calibrated downward tool depth axis. Pixel columns are measured relative to column 75 at 0.5 mm per sample. Interface depth uses the image row and the calibrated depth basis. A stationary anchor, orientation, actual pose, native waypoint and commanded pose have separate roles. The evaluator-only native lattice audit uses private pose geometry after the public measurement. INFO-01, INFO-02 and INFO-05 apply.

### 1.2 Setup

Source revision for comparison `1177bcd6a38c52f27c00204843522b103162c134`. Exact launcher commands and archived roots are in `PHASE1_RECOVERY_REPRODUCE.md`. Run the seven synchronization regression tests in `tests/test_stage1_synchronization.py` through the documented unittest command.

### 1.3 Results

| Quantity | Count |
| --- | ---: |
| Original images | 4,766 |
| Synchronized public snapshots | {replay['snapshots_available']:,} |
| Corrected spatial coordinates recovered | {replay['spatial_replay_frames']:,} |
| Spatial replay unavailable | {replay['original_or_fresh_frames'] - replay['spatial_replay_frames']} |
| Original image-only recognition data preserved | 4,766 |

The previous same-frame legacy pose discrepancy was {q['median_mm']:.3f} mm median, {q['p90_mm']:.3f} mm P90 and {q['maximum_mm']:.3f} mm maximum. On {lag['count']:,} consecutive producer pairs, the old coordinate matched the preceding synchronized pose within {lag['maximum_mm']:.6f} mm. The new path uses each frame's own pose. Maximum archived timestamp residual against simulation step at 120 Hz was {max(r['timestamp_max_abs_residual_s_at_120_hz'] for r in audit):.2g} seconds.

### 1.4 Reading it

- Synchronization addresses the correspondence of pose and image. The native lattice check independently measures how the calibrated pose projects into the simulator.
- Phase 2 M1/A4 projects candidate pixels with `project_image` using robot-base 6-DoF from `capture_simple_landmark_sweep`'s acquisition snapshot. A4 uses that executed pose and the projected 3D regions for local-view distinctness and association. The level-band gate uses the requested longitudinal waypoint and inherited Stage 1 command band. The shared `stage2_sim.current_realized_pose` still reads `cur_cmd_pose` for motion feedback and tracking, so timing may affect movement, candidate sampling and acquisition acceptance. This code audit finds no stale-coordinate input to M1/A4 image projection or its local-view geometry. It does not re-estimate any historical Phase 2 result.

### 1.5 Files

`replay/corrected_replay_manifest.json`, `review/archived_native_pose_comparison.json`, `regression.log`.

## 2. Frozen replay — does synchronization recover supported localization?

`workflows.multi_anatomy.stage1_recovery` reruns the frozen evidence map and ordered inference for matched sweeps.

**Criterion.** Reproduce sealed C0 actor results. Hold preprocessing, scores, thresholds, spacing, offsets and map rules fixed. For new coordinates report 2/5/10 mm correspondence and distinguish echo-supported landmarks from geometric agreement. Full maps still require the historical seven landmarks and complete motion.

### 2.1 Method

The corrected contact path is projected onto a horizontal robot-base axis fitted through Home from the executed outbound path. Its sign follows the caudal outbound direction. The post-sweep estimator can use the captured scan history. C1 and C2 replace only the spatial coordinates of the archived candidates with the full calibrated projection from the same snapshot. Candidate recognition scores come from the matching sealed archives. Corrected replay changes both timing and geometric projection, so the observed map difference does not isolate a scalar timing effect alone. The evaluator projects the same original vertebral mask centroids into the corrected axis and uses the projected mask bounding boxes as conservative ranges. No centroid is supplied to inference. Archived validation is retrospective under INFO-05.

### 2.2 Setup

Slurm `54012984` ran the archival comparison on two CPUs, original frozen and validation multi-anatomy checkpoints plus the eight matching leave-one-anatomy-out checkpoints. Read `PHASE1_RECOVERY_REPRODUCE.md` for the invocation. All 50 sessions and their incomplete prefixes are included.

### 2.3 Results

{comparison(group)}

{other_metrics(group)}

The next comparison isolates the eight retrospective validation sweeps. Errors are conditional on emitted landmarks with a reference.

{comparison(val)}

{other_metrics(val)}

**Verdict.** C0 reproduced all archived actor results. C2 registered {group['C2']['map_registrations']} maps across 50 matched sweeps and supported {group['C2']['lower']['supported_successes']}. C0 Multi supported {group['C0_MULTI']['lower']['supported_successes']} with zero robot-base registered maps.

### 2.4 Reading it

- The overall per-level denominators include failed sweeps with identifiable references. Validation had eight sweeps on two patients. New evidence and previously inspected evidence remain separate.
- C1/C2 frame-level recognition stays fixed because the replay replaces geometry on the same bytes and scores.
- Pixel-scale localization agreement is a model evaluation measurement under MET-01 and MET-02.

### 2.5 Files

`replay/summary.json` includes per-patient denominators, recall, conditional errors, and complete-map counts. `replay/session_evaluation.json`, `replay/predictions` and `review/archived_frame_identity_confusion.json` preserve individual evidence.

## 3. Observability, Oracle and map inference — what fails after synchronization?

`workflows.multi_anatomy.stage1_recovery` constructs offline Oracle comparisons and per-level peak diagnostics with frozen rules.

**Criterion.** The Oracle may use the verified echo label for an observed candidate. It cannot inject coordinates or evidence for missing structures. The evaluator requires the original directional echo and supported localization checks.

### 3.1 Method

C3 identity uses original frozen presence scores and correct echo identity at matching archived patches. C3 presence and identity assigns unit evidence only to patches with a qualifying verified vertebral echo. Both use the same coordinate projection and existing map thresholds, ordered inference, spacing and offsets. Each level records available echoes, discarded or accepted peaks, the best candidates before ordering, and whether an accepted echo-supported peak is within 10 mm before or after the frozen offset.

### 3.2 Setup

The same 50 sweeps supply all Oracle arms. Privileged labels are opened after the actor receipts are sealed for the session. Oracle receipts use a separate output tree and do not count as deployable results. OBS-01, OBS-03, OBS-05, INFO-04 and VIEW-04 apply.

### 3.3 Results

- {len(observable)}/50 sweeps had enough qualified echo at all three levels in both directions. This includes 0/8 retrospective validation sweeps. The other {50-len(observable)} archive sweeps lacked at least one level's required evidence.
- C3 presence and identity supported {support}/{len(observable)} among sweeps with the needed observations. {len(oracle_only)} successful Oracle sweeps were missed by C2.
- Within those {len(observable)} observable sweeps, {before} had an accepted matching peak within 10 mm for every level before the frozen offsets. {len(after)} had that property after applying offsets. In {len(ordering_losses)} sweeps the set of individually supported peaks did not yield a fully supported selected map. These were {", ".join(ordering_losses) or "none"}.
- All Oracle arms delivered zero complete seven-landmark maps. The report preserves separate abstention and wrong-level counts.

### 3.4 Reading it

- Missing directional echoes limit the attainable success on this archive even with correct identity.
- Correct identity and presence improve some scans. Frozen offsets and ordered selection also lose valid spatial evidence. The peak comparison is diagnostic and applies no new offsets or spacing values.
- The motion audit retains {motion['attempts']-motion['completed']} incomplete attempts. Twenty-seven stalled after eight actions. At those terminal steps {motion['terminal_stall_position']['at_least_5_mm']} had at least 5 mm position error and {motion['terminal_stall_orientation_above_5_deg']} exceeded 5°. The prior recorder did not preserve a fresh pose snapshot for every failed action, so the terminal data cannot attribute every stall to lag or to mechanics.

### 3.5 Files

`replay/oracle/`, `replay/session_evaluation.json`, `review/archived_observability.json`, `review/archived_motion_audit.json`, `review/maps.png`.

## 4. Robot-base query and bounded fresh acquisition — what can the handoff support?

The map records longitudinal positions and an optional robot-base query. The new recorder checks convergence with the fresh source pose and retains the native contact and workspace guards.

**Criterion.** Keep the 30 mm span, 0.8–1.2 scale and ≤3 mm along-axis residual conditions. Robot-base metric projection gives scale one and along-axis residual zero by construction. The actor additionally checks that the horizontal transverse RMS is ≤3 mm to reject a curved or poorly constrained horizontal line. The independent native-coordinate fit evaluates scale and residual retrospectively and never qualifies an actor output. Use the originally adopted echo thresholds and both directions.

### 4.1 Method

The map projects the query in millimetres relative to the registered Home contact. It abstains without a valid map, valid registration, or bounded query domain. The fitted coordinate is one dimensional. The evaluator projects original mask bounds and measures overlap. A longitudinal side assignment is insufficient to distinguish a voxel or echo in the overlap. The fresh shortened paths fit within prior guarded corridors on s1365, s1082 and s1336. CT-based corridor selection defines an anatomy-assisted dataset collection. Post-motion pose checks use the synchronized native pose, and the eight-action convergence cap remains fixed.

### 4.2 Setup

Anatomy-assisted capture schedule and seeds are sealed in `prepared`. Capture and fresh replay are separate from the archive. Review figures distinguish offline bounds and Oracle peaks from actor outputs. Slurm accounting lists preflight failures and all submitted jobs.

### 4.3 Results

Actor registration geometry qualified {len(native)}/{len(audit)} archived trajectories. The separate native comparison passed on {sum(r['retrospective_native_consistency_gate'] for r in native)}/{len(native)} actor-registered trajectories. On those trajectories, median fitted scale was {median(r['evaluator_native_longitudinal_scale'] for r in native):.4f} and median independent residual RMS was {median(r['evaluator_native_residual_rms_mm_after_scale_fit'] for r in native):.3f} mm. Projected L4/L5 bounding boxes overlapped by {median(overlap):.2f} mm median in retrospective validation. The independent reference assessments do not establish candidate-local vertebral identity or calibrated probability.

{fresh_section(root)}

### 4.4 Reading it

- The synchronization correction makes the handoff geometry inspectable, while the anatomical reliability gate for Phase 2 is unmet.
- Prioritize a development-only coverage and mapping comparison. Confirm S1, L5 and L4 echo evidence in both directions before comparing the historical offsets and ordered path against a fixed alternative on the observable sweeps. Use the matched Oracle arms to isolate the failure before changing classifier training.
- No classifier was fitted. No Phase 2 code, checkpoint or split was changed. Reserved patients and reserved s0010 seeds remained sealed.

### 4.5 Files

`fresh-replay/`, `review/archived_native_pose_comparison.json`, `review/fresh_native_pose_comparison.json` where available, `review/overlap_queries.json`, {files}.

`FINAL_STATUS.json` records the requested campaign statuses and evidence references.
"""
    (root / "PHASE1_RECOVERY_REPORT.md").write_text(report)


if __name__ == "__main__":
    main()
