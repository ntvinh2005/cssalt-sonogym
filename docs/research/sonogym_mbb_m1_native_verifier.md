# Source-aware verification of frozen M1 proposals

The experiment replaced the TP-dependent verification path for M1 with source-aware association and replayed two previously collected active Stage 2 sessions in chronological order. The original readiness result stays `NOT_READY`.

## Result

**A2 verified one region that passed the independent checks and accepted one region whose source image lacked adequate target echo evidence. The frozen replay gate blocked fresh execution.**

| Configuration | Job 53660199 | Job 53660335 |
|---|---|---|
| A0, original legacy verifier | 0 releases, 24 TP-context rejections | 0 releases, 24 TP-context rejections |
| A1, no TP context, original global contradiction rule | 1 unsupported first release, after frame 6 | 0 releases |
| A2, source-aware M1 verifier | 1 unsupported release, after frame 17 | 1 independently supported release, after frame 26 |

“Release” in this table is the decision the corresponding configuration would have made during replay. The archived simulator executions used A0 and abstained. Positive and negative replay results are development evidence on s0010. Clinical target validation remains unestablished.

## 1. Chronological replay — does source-aware association improve on the legacy verifier?

`workflows.mbb_target_verification.native_replay` re-infers frozen M1 on archived B-mode and seals the chronological decisions.

**Criterion.** Under A2, the original candidate and at least one local observation dispatched for that source must support the released hypothesis. A fresh image hash and a distinct actual viewpoint are required between all supporting views. Distinctness uses the existing 2 mm translation or 1° full-rotation rule. Every pair of supporting regions must satisfy bidirectional nearest-point P95 at most 2 mm and the combined region diameter must be at most 6 mm.

### 1.1 Method

- Each local observation is compared in arrival order to every independent supporter of each existing hypothesis within its source attempt. A compatible but pose-redundant view is logged separately. An observation compatible with more than one hypothesis is recorded as ambiguous and contributes to none. The source hypothesis cannot release with unresolved ambiguous assignments.
- A single incompatible observation starts a separate hypothesis. It remains visible in the audit log. An incompatible hypothesis with at least two mutually distinct observations and an extent no greater than 6 mm vetoes release. This applies within the attempt and to previously supported incompatible hypotheses. Earlier isolated scan candidates stay outside the current source hypothesis.
- The decision uses only observations available after all planned commands for that attempt finish. The live mode stops on the first release or resumes the original scan while its 24-command local budget remains. The 102-command Stage 2 trajectory, acquisition controller, and 16-offset local bank remain unchanged.
- The native verifier receives public image and acquisition IDs, executed robot-base poses, and M1 regions. Stage 1 routing uses the established L5 command band. Longitudinal TP support is preserved in diagnostic metadata and has no acceptance role in A2. The live mode uses historical actor-visible Stage 1 `cf7_00`. Anatomy identity is scored independently after decision sealing.
- A0 uses the historical legacy verifier on every local acquisition prefix. A1 bypasses only the original TP-context precondition for diagnosis. The full replay retains all chronological prefixes and all completed A2 windows. Subsequent windows after a configuration's first virtual release are diagnostic continuation.
- The first replay invocation stopped on a CPU heatmap round-off assertion. The rerun checks exact equality of candidate classification, extent, and projected region vertices for every frame, and reports maximum raw heatmap differences instead. The frozen association and stopping rules were identical in both invocations.

### 1.2 Setup

| Input | Value |
|---|---|
| Reference revision | `a941701942421991ce27500e9da2aad2863807ee` |
| Pre-replay protocol and verifier commit | `584a3bc5a4d08b24b4dc866d8b6fb49221dc64c8` |
| Frozen configuration | `experiments/unity_two_stage_transfer/mbb_m1_native_verifier_v1.json` |
| M1 SHA-256 | `b7070702569154ec76d2e0cbbed6a65d246c330738fab5fd8413666cde5d41ff` |
| Confidence threshold | `0.6232048869132996` |
| Historical acquisitions | Jobs `53660199` and `53660335`, 126 images each |
| Fresh seeds declared before replay | `2026122508` and `2026122509`, unused |

```bash
cd /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-native-verifier-172845/checkout
bash /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-native-verifier-172845/REPRODUCE.sh /blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/mbb-m1-native-verifier-172845/new-offline-replay
```

| Accounting | Images |
|---|---:|
| Replayed in chronological order | 252 |
| Missing or failed acquisition | 0 |
| Recomputed classifications or projected candidate regions that changed | 0 |
| Local images examined per configuration | 48 |
| A2 completed source attempts | 4 |

### 1.3 Results

A0 reproduced the 48 historical `LONGITUDINAL_CONTEXT_NOT_SUPPORTED` decisions. A1 had 12 accepting prefixes in job 53660199, equivalent to one first virtual release. Its second session had global contradictions on 22 of 24 prefixes, with zero releases.

| Job | Source → supporting frames | Last observed frame | A2 result | Max disagreement (mm) | Diameter (mm) |
|---|---|---:|---|---:|---:|
| 53660199 | 1 → 6, 8 | 17 | Replay release | 1.919 | 5.052 |
| 53660199 | 18 → none | 26 | Insufficient distinct local support | — | — |
| 53660335 | 1 → none | 17 | Insufficient distinct local support | — | — |
| 53660335 | 18 → 24 | 26 | Replay release | 1.634 | 4.950 |

The first attempt in job 53660335 kept four separate hypotheses. Frame 8 fit both the source group (0.407 mm) and a second group (1.663 mm), so it supported neither. In the second attempt, frame 25 remained an incompatible singleton with 2.545 mm disagreement from the source. The independently agreeing source and frame 24 did not absorb it.

### 1.4 Reading it

- The replay retained all contradictions, including seven pair comparisons above 2 mm in the first attempt of job 53660335 and one in its second attempt.
- No competing group in the accepted attempt had the required independent support. The focused regression tests exercise the independent-competition veto.
- Recomputed raw heatmaps differed from the archived GPU-run host inference by at most `9.84e-7` and `3.15e-5` in the two sessions. Candidate classifications, extents, and projected vertices matched exactly in all 252 images.
- The original legacy verifier file is byte-identical to the base revision. The A1 bypass is confined to the diagnostic replay code.

### 1.5 Files

| File | Contents |
|---|---|
| `replay/REPLAY_DECISIONS.json` and SHA-256 seal | A0/A1 chronological prefixes and A2 completed windows |
| `review/A2_ASSOCIATIONS.csv` | Per-local-frame association, confidence, ambiguity and region differences |
| `review/A2_HYPOTHESES.csv` | Supporting views and extent for each hypothesis |
| `review/REPLAY_FRAMES.csv` | All 252 archived images with public pose provenance and evaluator visibility |
| `tests-final.log` | Regression and existing perception / multi-view test results |

## 2. Independent evaluation — did geometry and target echo evidence both pass?

The evaluation opens the frozen reference and checksum-verified archived labels only after checking the new replay-decision seal. The frozen labeler uses the first-visible L5 cortical intersection and same-ray qualifying echoes.

**Criterion.** All releasing views need direct or partial target support, with each prediction center within 2 mm of a qualifying echo. The provisional region's coordinate-median point and the median distance across its vertices must be within 2 mm of the frozen reference core. Fresh execution requires at least one correct A2 acceptance and zero unsupported A2 acceptances across both recordings.

### 2.1 Method

The evaluator joins by frame and acquisition hash, transforms the candidate region with the achieved pose, and evaluates the resulting region against the frozen core and envelope. The provisional reference coordinates and the label-map affine stay outside the actor. All accepted windows, including diagnostic continuation, are scored.

### 2.2 Setup

| Input | Value |
|---|---|
| Provisional right L5 reference SHA-256 | `79044102231592d14a14263dd37774e55faf17d988eb1903750c4c976441d14e` |
| Evidence | Sealed archived labels from the fixed first-visible L5 echo labeler |
| Anatomical verification | Frozen label categories and target-region correspondence |
| New Slurm jobs | None, independent replay stopped progression |

Replay and independent scoring run in successive processes through `REPRODUCE.sh`.

### 2.3 Results

| Job | Accepted A2 observations | Echo support | Point → core (mm) | Median region → core (mm) | Independent result |
|---|---|---|---:|---:|---|
| 53660199 | 1, 6, 8 | Uncertain, direct, partial | 0.299 | 0.417 | Fail |
| 53660335 | 18, 24 | Partial, direct | 0.262 | 0.321 | Pass |

**Verdict.** One A2 release passed and one A2 release lacked the required echo support. Both fresh sessions were blocked before any job submission.

### 2.4 Reading it

- In job 53660199 the source image had two qualified echo columns, below the frozen minimum of three, and its prediction center was 4.070 mm from the nearest qualified target echo. Spatial agreement and a region close to the reference core were insufficient to validate that release.
- Job 53660335 frames 18 and 24 are the known development example. Their independently supported replay result demonstrates that A2 can retain a plausible source hypothesis in the presence of an isolated contradictory candidate. This establishes no fresh-run performance.
- The decisive remaining problem is identifying when a geometrically consistent M1 source lacks enough target echo evidence. No model retraining, threshold changes or new acquisitions were performed.
- The two MP4s are unmodified records of the archived simulator runs. The new PNG panels show independent replay evidence.

### 2.5 Files

| File | Contents |
|---|---|
| `replay/REPLAY_EVALUATION.json` | Independent evidence for every virtual release and the frozen fresh-execution gate |
| `review/*supported_release.png` | B-mode, M1 heatmaps and separately identified evaluator overlays |
| `review/*historical-active-simulator.mp4` | Verified recordings of actual historical execution |
| `review/ARCHIVED_VIDEO_VERIFICATION.json` | Historical video digest and decoded-frame audit |
