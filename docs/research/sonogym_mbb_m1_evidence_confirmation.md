# Separate M1 proposals from echo-confirmed observations

The A3 verifier separates the proposal that triggers local acquisition from the observations that can contribute to a released region. The frozen replay still contains one release with insufficient independent anatomical echo evidence. The fresh-execution gate blocked both new Stage 2 sessions.

## Result

**Local echo qualification retained both A2 replay releases. One remained unsupported under the frozen first-visible L5 echo evaluator.**

| Metric | A0 | A1 | A2 | A3 |
|---|---:|---:|---:|---:|
| Releases in chronological replay | 0 | 1 | 2 | 2 |
| Independently supported releases | 0 | 0 | 1 | 1 |
| Unsupported releases | 0 | 1 | 1 | 1 |
| Proposal-only observations on all 252 images | — | — | — | 1 |
| Confirmation-eligible observations on all 252 images | — | — | — | 23 |
| Rejections for independently supported competing hypotheses | — | — | 0 | 0 |
| Replay gate | Historical abstention | Diagnostic only | Fail | Fail |

A1 recorded 12 accepting prefixes in job 53660199. Its first causal release is counted once. A0 reproduced 48 local checks ending in `LONGITUDINAL_CONTEXT_NOT_SUPPORTED`. A1 recorded 30 global-contradiction prefixes. A2 and A3 each retained four completed source attempts. These two recordings and both diagnostic cohorts are previously inspected s0010 development evidence.

## 1. Chronological replay — do independently confirmed views remove unsupported proposals from the release?

`workflows.mbb_target_verification.evidence_verifier` implements A3. Replay and `EvidenceTarget` use the same image-only echo and association implementations.

**Criterion.** A release requires two echo-eligible confirmations, including a fresh local observation acquired for that source. Local confirming observations must be physically distinct from the proposal and all other confirming observations. The frozen inter-region limit is 2 mm, and the joint region diameter limit is 6 mm. A proposal-only observation contributes zero vertices, supporting views or confirmation confidence. An unresolved ambiguous assignment or independently supported incompatible hypothesis blocks release. Release is evaluated only after the existing acquisition attempt finishes.

### 1.1 Method

- A3 uses `echo_fields()` without changing intensity, proximal contrast or distal contrast thresholds. Candidate pixels are extracted from the frozen M1 component. Qualified peaks are matched on the same image column at a maximum absolute difference of two depth pixels. Each column contributes one count regardless of the number of matches. At least three matched columns are required, and the Euclidean distance from the predicted center to the nearest matched peak must be at most 2 mm at 0.5 mm per pixel.
- Matching uses original image coordinates and the unpadded `echo_fields()` depth domain, rows 5 through height minus 10 inclusive. Out-of-bounds or nonfinite data cannot qualify. Empty candidates and candidates without matched echoes produce explicit failure reasons. No coordinates are extrapolated. Nearby unmatched peaks in the figure come from the component bounding box extended by two pixels.
- A qualifying M1 observation in the public Stage 1 L5 command band can trigger an attempt even if its echo check fails. The source remains the spatial anchor. Confirmers must agree with the anchor and every existing confirmer. Incompatible hypotheses stay separate and proposal-only observations never enter the confirming set. The 102-command Stage 2 scan, existing local policy, budget of 24 local attempts, source/attempt provenance, and competing-hypothesis handling are unchanged.
- Re-inference reproduced the sealed A0, A1 and A2 decisions exactly across all 252 ordered images. A3 operated on the same candidate geometry and the original achieved poses. The A3 association and diagnostic evidence were sealed before opening anatomical labels. A compatibility adapter supplies only A3 confirming frames and their final region to the original evaluator without editing it.
- The original historical Stage 1 context is `cf7_00`. The live integration is conditioned Stage 2. It sees only raw B-mode, M1 output, public executed robot-base pose, acquisition validity and public Stage 1 command routing.

### 1.2 Setup

| Input | Value |
|---|---|
| Base commit | `f13b2d4e92bb98cdec08af7c8b6c8d7819a0292c` |
| Pre-replay rules freeze | `cb1c101447e79f81a0ac770dd1d44719c412c4c5` |
| Protocol | `experiments/unity_two_stage_transfer/mbb_m1_evidence_confirmation_v1.json` |
| M1 SHA-256 | `b7070702569154ec76d2e0cbbed6a65d246c330738fab5fd8413666cde5d41ff` |
| Confidence | `0.6232048869132996` |
| Historical jobs | `53660199` and `53660335`, 126 valid images each |
| Fresh conditional seeds | `2026122508` and `2026122509`, unused by this experiment |
| Review runtime | CPU replay and analysis, no new GPU or Slurm jobs |

```bash
cd /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-evidence-confirmation-174909/checkout
bash /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-evidence-confirmation-174909/REPRODUCE.sh /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-evidence-confirmation-174909/new-offline-replay
```

### 1.3 Results

| Job | Source | Source role | Local supporters | End-of-attempt decision |
|---|---:|---|---|---|
| 53660199 | 1 | Confirmation eligible | 6, 8 | Release |
| 53660199 | 18 | Confirmation eligible | None | Insufficient distinct confirmation |
| 53660335 | 1 | Confirmation eligible | None | Insufficient distinct confirmation |
| 53660335 | 18 | Confirmation eligible | 24 | Release |

| Job and frame | Online matched columns | Center to matched online echo (mm) | Independent category |
|---|---:|---:|---|
| 53660199:1 | 5 | 0.047 | Uncertain |
| 53660199:6 | 8 | 0.234 | Direct |
| 53660199:8 | 4 | 0.325 | Partial |
| 53660335:18 | 8 | 1.285 | Partial |
| 53660335:24 | 6 | 0.179 | Direct |

Session 1 local frames 6 and 8 were distinct from the source and from one another. Their mutual achieved-pose separation was 19.442 mm and 6.385°. Their mutual P95 region disagreement was 1.320 mm, with a 4.950 mm joint diameter. Both passed the online echo rule and the offline echo checks. The actual A3 release still contains frame 1, which the online test classified as eligible.

### 1.4 Reading it

- In session 2, frame 8 remained ambiguous in the first attempt and supported neither hypothesis. Frame 25 stayed an incompatible singleton in the second attempt.
- Across the 252 frames, A3 found one proposal-only observation, session 1 frame 91, and 23 confirmation-eligible observations. The 23 eligible observations include three images with the target outside the plane, five uncertain images and one occluded image under the independent labeler.
- Source exclusion works in the live-mode regression test when the source actually fails the echo check. In the archived attempts, all four discovery sources passed it.
- The historical verifier and anatomical evaluator implementations are unchanged.

### 1.5 Files

| File | Contents |
|---|---|
| `historical/REPLAY_DECISIONS.json` and seal | Reproduced A0, A1 and A2 |
| `replay/A3_DECISIONS.json` and seal | Every observation role, spatial comparison, ambiguity and decision |
| `review/A3_FRAME_ROLES.csv` | Per-image role and independent visibility on all 252 frames |
| `review/A3_ASSOCIATIONS.csv` | Per-local-attempt association log |
| `review/RELEASE_ECHO_GEOMETRY_AUDIT.json` | Achieved-pose distances and matched echo locations |
| `tests-final.log` | 59 passing focused and historical multi-view tests |

## 2. Independent evaluation — do B-mode echoes identify the anatomical target?

The original offline evaluator checks first-visible L5 target support and distance to the provisional reference. The diagnostic cohorts expose how the generic same-column rule behaves on already inspected frames.

**Criterion.** Every accepted frame must satisfy the frozen direct or partial visibility and center-to-target-echo conditions. Both the median point-to-core and median vertex-to-core distances must be at most 2 mm. A3 needs at least one independently supported release and zero unsupported releases before fresh execution.

### 2.1 Method

The A3 seal is verified before opening the historical visibility records or CT geometry. All releases are evaluated. The diagnostic cohorts use the original M1 confidence decision as the denominator. Retention by echo alone is kept separate from retention after also applying the existing 6 mm extent constraint.

### 2.2 Setup

| Input | Value |
|---|---|
| Anatomical reference SHA-256 | `79044102231592d14a14263dd37774e55faf17d988eb1903750c4c976441d14e` |
| Cohorts | 39 and 96 previously inspected images from the prior experiments |
| Command | `REPRODUCE.sh` executes actor-side decisions first, then evaluation and figures |

### 2.3 Results

| A3 replay release | Max disagreement (mm) | Diameter (mm) | Point → core (mm) | Median region → core (mm) | Independent result |
|---|---:|---:|---:|---:|---|
| 53660199 frames 1, 6, 8 | 1.919 | 5.052 | 0.299 | 0.417 | Echo evidence failed |
| 53660335 frames 18, 24 | 1.634 | 4.950 | 0.262 | 0.321 | Pass |

| Offline category | 39 total | 39 M1 detected | 39 retained by echo | 96 total | 96 M1 detected | 96 retained by echo |
|---|---:|---:|---:|---:|---:|---:|
| Direct positives | 6 | 6 | 6 | 29 | 29 | 29 |
| Partial positives | 8 | 5 | 5 | 22 | 20 | 20 |
| Supervised negatives | 18 | 2 | 2 | 28 | 1 | 1 |
| Occluded | 2 | 0 | 0 | 4 | 0 | 0 |
| Uncertain | 5 | 4 | 3 | 13 | 5 | 5 |

The echo rule rejected 0/11 and 0/49 detected positives. Applying the unchanged extent limit additionally retained 10/11 and 44/49 detected positives. The three false detections still passed both checks.

| Fresh result | Seed 2026122508 | Seed 2026122509 |
|---|---|---|
| Job, valid images, proposals and local acquisitions | Not run | Not run |
| Independently confirming views and accepted regions | Not measured | Not measured |
| Agreement, diameter and distance to core | Not measured | Not measured |
| Reason | Frozen A3 replay gate failed | Frozen A3 replay gate failed |

### 2.4 Reading it

- For the unsupported release, A3's five matched echoes in frame 1 occupied columns 112–116. The frozen offline target evidence was in columns 109 and 110. The matched pixels had **zero overlap**. The center was 4.070 mm from the nearest qualified offline target echo.
- Separating proposal and confirmation roles prevents a failed echo check from counting toward release. The present generic echo proxy cannot distinguish target echoes from other nearby qualified responses in the demonstrated failure case.
- The 59 tests and historical parity checks passed. One unsupported A3 replay release remains a failed gate, so no acquisition jobs were submitted and no final live region exists.
- The original readiness stays `NOT_READY`. Clinical target validation remains unestablished.

### 2.5 Files

| File | Contents |
|---|---|
| `replay/A3_EVALUATION.json` | Frozen independent replay gate and anatomical distances |
| `diagnostic/DIAGNOSTIC_DECISIONS.json` and seal | Image-only decisions before access to cohort labels |
| `diagnostic/DIAGNOSTIC_EVALUATION.json` | Retention counts, including extent-qualified counts |
| `review/*echo-evidence.png` | Raw B-mode, M1 components, echo matches and separately labeled anatomical overlays |
| `review/A3_replay_regions.png` | Replay regions and independent reference in robot-base coordinates |
| `review/*historical-active-simulator.mp4` | Original videos of previous A0 executions, 126 decoded frames each |
