# Phase 1 synchronization and observability recovery

This campaign replays the locked Phase 1 development and previously inspected validation sweeps and evaluates a bounded simulator acquisition correction. Clinical target validation remains NOT_ESTABLISHED under `MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md`, SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`.

## Result

**The corrected public pose restores robot-base registration for emitted maps, while supported validation S1–L5–L4 mapping remains at zero of eight sweeps even with Oracle labels.** Across 50 archived sweeps the corrected multi-anatomy model supported 1 map and the echo-presence-and-identity Oracle supported 3. Coverage and downstream spatial inference both limit performance.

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
| Synchronized public snapshots | 4,766 |
| Corrected spatial coordinates recovered | 4,766 |
| Spatial replay unavailable | 0 |
| Original image-only recognition data preserved | 4,766 |

The previous same-frame legacy pose discrepancy was 1.434 mm median, 3.962 mm P90 and 18.278 mm maximum. On 3,747 consecutive producer pairs, the old coordinate matched the preceding synchronized pose within 0.000054 mm. The new path uses each frame's own pose. Maximum archived timestamp residual against simulation step at 120 Hz was 8.9e-16 seconds.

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

| Arm | Matched sessions | L4 | L5 | S1 | Supported S1/L5/L4 | Geometric S1/L5/L4 | Supported seven-level | Wrong level | Median mm | P90 mm | Emitted errors | Registered maps | Abstained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 Legacy frozen | 50 | 0/50 | 0/50 | 2/50 | 0 | 0 | 0 | 6 | 31.70 | 45.25 | 15 | 0 | 45 |
| C0 Legacy multi | 50 | 3/50 | 4/50 | 2/50 | 1 | 4 | 0 | 19 | 20.37 | 44.30 | 51 | 0 | 33 |
| C1 Frozen corrected | 50 | 0/50 | 0/50 | 3/50 | 0 | 1 | 0 | 14 | 23.67 | 47.46 | 33 | 11 | 39 |
| C2 Multi corrected | 50 | 2/50 | 4/50 | 2/50 | 1 | 1 | 0 | 17 | 22.63 | 44.95 | 48 | 16 | 34 |
| C3 Oracle identity | 50 | 4/50 | 2/50 | 5/50 | 2 | 2 | 0 | 0 | 13.13 | 24.12 | 30 | 10 | 40 |
| C3 Oracle presence and identity | 50 | 6/50 | 3/50 | 8/50 | 3 | 3 | 0 | 0 | 9.60 | 21.36 | 33 | 11 | 39 |

| Arm | Single-level frame correct | Actual L5 assigned L4 | Actual L4 assigned L5 | Unresolved emitted | Geometric 2/5/10 mm | Supported 2/5/10 mm | Landmark opportunities | Interval coverage, emitted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 Legacy frozen | 338/2165 | 2 | 0 | 7 | 0/1/3 | 0/1/2 | 150 | 0/15 |
| C0 Legacy multi | 736/2165 | 6 | 1 | 19 | 1/7/16 | 1/5/9 | 150 | 1/51 |
| C1 Frozen corrected | 338/2165 | 5 | 2 | 13 | 2/3/9 | 0/0/3 | 150 | 0/33 |
| C2 Multi corrected | 736/2165 | 5 | 1 | 16 | 0/3/10 | 0/2/8 | 150 | 0/48 |
| C3 Oracle identity | 2010/2165 | 0 | 0 | 0 | 2/4/11 | 2/4/11 | 150 | 0/30 |
| C3 Oracle presence and identity | 2165/2165 | 0 | 0 | 0 | 3/7/17 | 3/7/17 | 150 | 0/33 |

The next comparison isolates the eight retrospective validation sweeps. Errors are conditional on emitted landmarks with a reference.

| Arm | Matched sessions | L4 | L5 | S1 | Supported S1/L5/L4 | Geometric S1/L5/L4 | Supported seven-level | Wrong level | Median mm | P90 mm | Emitted errors | Registered maps | Abstained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 Legacy frozen | 8 | 0/8 | 0/8 | 0/8 | 0 | 0 | 0 | 0 | N/A | N/A | 0 | 0 | 8 |
| C0 Legacy multi | 8 | 1/8 | 0/8 | 0/8 | 0 | 1 | 0 | 2 | 8.39 | 17.88 | 9 | 0 | 5 |
| C1 Frozen corrected | 8 | 0/8 | 0/8 | 0/8 | 0 | 0 | 0 | 0 | 13.28 | 13.51 | 3 | 1 | 7 |
| C2 Multi corrected | 8 | 0/8 | 0/8 | 0/8 | 0 | 0 | 0 | 2 | 13.63 | 19.64 | 3 | 1 | 7 |
| C3 Oracle identity | 8 | 0/8 | 0/8 | 0/8 | 0 | 0 | 0 | 0 | N/A | N/A | 0 | 0 | 8 |
| C3 Oracle presence and identity | 8 | 0/8 | 0/8 | 0/8 | 0 | 0 | 0 | 0 | N/A | N/A | 0 | 0 | 8 |

| Arm | Single-level frame correct | Actual L5 assigned L4 | Actual L4 assigned L5 | Unresolved emitted | Geometric 2/5/10 mm | Supported 2/5/10 mm | Landmark opportunities | Interval coverage, emitted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C0 Legacy frozen | 17/206 | 0 | 0 | 0 | 0/0/0 | 0/0/0 | 24 | 0/0 |
| C0 Legacy multi | 70/206 | 0 | 1 | 6 | 0/2/6 | 0/1/1 | 24 | 0/9 |
| C1 Frozen corrected | 17/206 | 0 | 0 | 2 | 0/0/1 | 0/0/0 | 24 | 0/3 |
| C2 Multi corrected | 70/206 | 0 | 1 | 1 | 0/0/1 | 0/0/0 | 24 | 0/3 |
| C3 Oracle identity | 190/206 | 0 | 0 | 0 | 0/0/0 | 0/0/0 | 24 | 0/0 |
| C3 Oracle presence and identity | 206/206 | 0 | 0 | 0 | 0/0/0 | 0/0/0 | 24 | 0/0 |

**Verdict.** C0 reproduced all archived actor results. C2 registered 16 maps across 50 matched sweeps and supported 1. C0 Multi supported 1 with zero robot-base registered maps.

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

- 15/50 sweeps had enough qualified echo at all three levels in both directions. This includes 0/8 retrospective validation sweeps. The other 35 archive sweeps lacked at least one level's required evidence.
- C3 presence and identity supported 3/15 among sweeps with the needed observations. 3 successful Oracle sweeps were missed by C2.
- Within those 15 observable sweeps, 9 had an accepted matching peak within 10 mm for every level before the frozen offsets. 5 had that property after applying offsets. In 2 sweeps the set of individually supported peaks did not yield a fully supported selected map. These were p1_05_0_wide, p1_05_1_wide.
- All Oracle arms delivered zero complete seven-landmark maps. The report preserves separate abstention and wrong-level counts.

### 3.4 Reading it

- Missing directional echoes limit the attainable success on this archive even with correct identity.
- Correct identity and presence improve some scans. Frozen offsets and ordered selection also lose valid spatial evidence. The peak comparison is diagnostic and applies no new offsets or spacing values.
- The motion audit retains 30 incomplete attempts. Twenty-seven stalled after eight actions. At those terminal steps 23 had at least 5 mm position error and 4 exceeded 5°. The prior recorder did not preserve a fresh pose snapshot for every failed action, so the terminal data cannot attribute every stall to lag or to mechanics.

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

Actor registration geometry qualified 41/50 archived trajectories. The separate native comparison passed on 41/41 actor-registered trajectories. On those trajectories, median fitted scale was 1.0000 and median independent residual RMS was 0.004 mm. Projected L4/L5 bounding boxes overlapped by 26.10 mm median in retrospective validation. The independent reference assessments do not establish candidate-local vertebral identity or calibrated probability.

| Patient | Status | Images | Terminal error |
| --- | --- | --- | --- |
| s1082 | PASSED | 99 |  |
| s1365 | PASSED | 103 |  |
| s1336 | PASSED | 109 |  |

Synchronized frames recovered 311/311. Matched sessions 3. The maximum sampled same-frame native-lattice discrepancy was 0.000076 mm.

| Arm | Matched sessions | L4 | L5 | S1 | Supported S1/L5/L4 | Geometric S1/L5/L4 | Supported seven-level | Wrong level | Median mm | P90 mm | Emitted errors | Registered maps | Abstained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1 Frozen corrected | 3 | 0/3 | 1/3 | 1/3 | 0 | 1 | 0 | 2 | 18.89 | 48.67 | 6 | 1 | 2 |
| C2 Multi corrected | 3 | 1/3 | 1/3 | 0/3 | 0 | 0 | 0 | 1 | 20.64 | 27.34 | 9 | 3 | 0 |
| C3 Oracle identity | 3 | 1/3 | 0/3 | 0/3 | 0 | 0 | 0 | 0 | 13.74 | 14.34 | 3 | 1 | 2 |
| C3 Oracle presence and identity | 3 | 1/3 | 0/3 | 0/3 | 0 | 0 | 0 | 0 | 14.49 | 15.09 | 3 | 1 | 2 |

| Patient | Direction | Level | Plane intersection frames | First-visible frames | Qualified distinct frames |
| --- | --- | --- | --- | --- | --- |
| s1082 | OUTBOUND_CAUDAL | S1 | 33 | 24 | 0 |
| s1082 | OUTBOUND_CAUDAL | L5 | 27 | 27 | 10 |
| s1082 | OUTBOUND_CAUDAL | L4 | 13 | 13 | 5 |
| s1082 | RETURN_CRANIAL | S1 | 31 | 19 | 4 |
| s1082 | RETURN_CRANIAL | L5 | 24 | 24 | 10 |
| s1082 | RETURN_CRANIAL | L4 | 13 | 13 | 2 |
| s1365 | OUTBOUND_CAUDAL | S1 | 34 | 23 | 17 |
| s1365 | OUTBOUND_CAUDAL | L5 | 48 | 37 | 21 |
| s1365 | OUTBOUND_CAUDAL | L4 | 29 | 29 | 17 |
| s1365 | RETURN_CRANIAL | S1 | 37 | 28 | 15 |
| s1365 | RETURN_CRANIAL | L5 | 44 | 43 | 25 |
| s1365 | RETURN_CRANIAL | L4 | 25 | 25 | 5 |
| s1336 | OUTBOUND_CAUDAL | S1 | 47 | 45 | 16 |
| s1336 | OUTBOUND_CAUDAL | L5 | 48 | 46 | 30 |
| s1336 | OUTBOUND_CAUDAL | L4 | 9 | 9 | 0 |
| s1336 | RETURN_CRANIAL | S1 | 41 | 39 | 15 |
| s1336 | RETURN_CRANIAL | L5 | 53 | 45 | 32 |
| s1336 | RETURN_CRANIAL | L4 | 15 | 15 | 1 |

| Arm | Single-level frame correct | Actual L5 assigned L4 | Actual L4 assigned L5 | Unresolved emitted | Geometric 2/5/10 mm | Supported 2/5/10 mm | Landmark opportunities | Interval coverage, emitted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C1 Frozen corrected | 36/165 | 1 | 0 | 2 | 0/2/3 | 0/2/2 | 9 | 0/6 |
| C2 Multi corrected | 79/165 | 1 | 0 | 4 | 0/2/2 | 0/2/2 | 9 | 0/9 |
| C3 Oracle identity | 154/165 | 0 | 0 | 0 | 0/0/1 | 0/0/1 | 9 | 0/3 |
| C3 Oracle presence and identity | 165/165 | 0 | 0 | 0 | 0/0/1 | 0/0/1 | 9 | 0/3 |

- s1082 lacked bidirectional echo at S1.
- s1365 had qualified echo in both directions at all three levels. The Oracle's signed errors were S1 -15.24 mm, L5 -14.49 mm, L4 -9.34 mm.
- s1336 lacked bidirectional echo at L4.

The original full-map gate remains reported separately. All three shortened sweeps finished after changes to both the pose feedback and corridor length. This intervention does not isolate which change recovered motion completion. This directed dataset acquisition used anatomy-assisted setup under INFO-02 and only the three designated development patients.

### 4.4 Reading it

- The synchronization correction makes the handoff geometry inspectable, while the anatomical reliability gate for Phase 2 is unmet.
- Prioritize a development-only coverage and mapping comparison. Confirm S1, L5 and L4 echo evidence in both directions before comparing the historical offsets and ordered path against a fixed alternative on the observable sweeps. Use the matched Oracle arms to isolate the failure before changing classifier training.
- No classifier was fitted. No Phase 2 code, checkpoint or split was changed. Reserved patients and reserved s0010 seeds remained sealed.

### 4.5 Files

`fresh-replay/`, `review/archived_native_pose_comparison.json`, `review/fresh_native_pose_comparison.json` where available, `review/overlap_queries.json`, review/synchronization.png, review/maps.png, review/observability_and_failures.png, review/longitudinal_overlap.png and review/video_receipt.json.

`FINAL_STATUS.json` records the requested campaign statuses and evidence references.
