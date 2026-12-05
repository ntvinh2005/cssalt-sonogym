# Model B V7.2 primary sequence counting on measured ultrasound surfaces

This CPU study tests direct identification of measured TP, SAP, SP and sacral surfaces. It preserves the frozen acquisitions, Model A reconstruction, V5.1 semantic checkpoints and existing reference masks.

## Result

**P3 reduced duplicate relative positions and recovered some absolute identities, but failed the lumbar calibration gate. Phase 1 remains incomplete.**

| Step | Criterion or comparison | Measured | Verdict |
|---|---|---|---|
| Historical reproduction | Exact V7.1 arrays | 12 arms × 10 sessions | Pass |
| Combined legacy repair | Improve A0 with V7 laterality fixed | A3 400/1,244 (32.2%) vs A0 4/1,244 (0.3%) on s1365 | Improved, below gate |
| Primary sequence counting | ≥50% all calibration points and ≥80% assigned, ≥4 levels, confirmed L5 start | P3 392/1,244 (31.5%), 392/700 (56.0%), 4 levels, L5 confirmed on s1365 | Fail |
| Right targets | Exact part, level and side on the same 285 points | P3 157/285 (55.1%) vs A3 221/285 (77.5%) and A0 157/285 (55.1%) | No SAP recovery in P3 |

Clinical validation remains **NOT_ESTABLISHED**. Retrospective sessions cover two previously examined anatomies. Phase 2 was outside the study.

## 1. Reproduction and legacy controls — do anchor and width repairs combine with fixed laterality?

`stage1_landmark_v72_controls` reproduces sealed V7.1 arrays and scores the legacy controls on development data before the direct-counting experiment.

**Criterion.** Exact historical arrays and identical pointwise side decisions. Compare absolute identification against A0.

### 1.0 Quantities

| Quantity | Definition | Source |
|---|---|---|
| A0–A3, P0–P3 | Matched legacy and direct-counting comparisons | [Notation](../notation.md#model-b-v72-primary-sequence-comparisons) |
| Lumbar joint accuracy | Exact part, level and side with abstentions counted against all joint-reference points | [Notation](../notation.md#measured-anatomical-identity-accuracy) |
| Relative position | Ordered measured position, V1 onward, before absolute numbering | [Notation](../notation.md#relative-vertebral-position) |
| Duplicate and missing positions | Verified-majority ownership audit of measured positions | [Notation](../notation.md#duplicate-and-missing-relative-positions) |

### 1.1 Method

A0 uses V7 R2-C3. A1 uses the V7.1 robust E1 edge, E1 fitting-only anchor-relative positions and the retained starting check. A2 adds legacy soft width weighting. A3 permits whole regions regardless of width. The original V7 midline and side decisions remain fixed throughout. Region eligibility and anchor-relative priors are the controlled changes.

### 1.2 Setup

| Item | Value |
|---|---|
| Base | `12c349eff018be53295edd1efa42fd03de2c9c0e` |
| Acquisition partition | Fit s0010, s0461, s0058, s0878, s1361, s1391. Calibration s1365. Retrospective s1336 and both s1082 sessions. |
| Frozen inputs | Sealed measured clouds and V6 ownership, sealed V7 R2-61 and E1-61 probability arrays, V7.1 fitting estimates and predictions |
| Resources | HiPerGator job 54349657, `anest-dept`, `hpg-default`, 4 CPUs, 12 GB, no GPU |
| Source audit | `MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md`, SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71` |

From the V7.2 checkout, set the archived inputs and an empty output directory. The existing result directory is `$art/stage1-model-b-v7-2-20261205`.

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
art="$root/artifacts"
rt="${root}-runtime"
source="$art/stage1-3d-landmark-detection-20261204"
v51="$art/stage1-model-b-v5-1-20261204"
v6="$art/stage1-model-b-v6-20261204"
old="$art/stage1-model-b-v7-20261205"
parent="$art/stage1-model-b-v7-1-20261205"
out="$art/stage1-model-b-v7-2-reproduction"
mkdir -p "$out"
control_job=$(sbatch --parsable --job-name=sg-v72-controls --account=anest-dept \
  --qos=anest-dept-b --partition=hpg-default --cpus-per-task=4 --mem=12G \
  --time=00:08:00 --output="$out/controls-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$rt" -m workflows.multi_anatomy.stage1_landmark_v72_controls "$source" "$v6" "$old" "$parent" "$out")
```

All 10 sessions and 107,125 measured vertices were retained. The first control run read matching labels only for the six fitting sessions and s1365.

### 1.3 Results

| Arm | s1365 joint | s1365 joint among assigned | Calibration level only, all verified lumbar | Retrospective joint | Retro joint among assigned |
|---|---:|---:|---:|---:|---:|
| A0 | 4/1,244 | 4/147 | 182/4,643 | 686/2,667 | 686/694 |
| A1 | 184/1,244 | 184/185 | 1,191/4,643 | 756/2,667 | 756/765 |
| A2 | 172/1,244 | 172/188 | 1,297/4,643 | 865/2,667 | 865/1,042 |
| A3 | 400/1,244 | 400/704 | 1,535/4,643 | 891/2,667 | 891/1,125 |

**Verdict: reproduction passes, combined recovery stays below the calibration gate.** Exact reproduction covers point-level part, level, side, three confidence arrays, region and relative-position index for each of the 12 V7.1 arms in every session.

### 1.4 Reading it

- Eligible s1365 sides remain 768/1,244 under all A arms. The signed cranial-edge error is +56.54 mm for the historical component and +17.24 mm for the robust E1 estimate. Robust R2 and consensus both give +42.23 mm. The observed edge marks measured sacral returns.
- A3 improves numbering and joint coverage with laterality held fixed. Among assigned calibration points the wider eligibility reduces accuracy from 184/185 (99.5%) in A1 to 400/704 (56.8%) in A3.
- A3 recovers 64/64 L4 right SAP and misnumbers 48/48 L5 right SAP reference points. Permitting the whole region is useful when a single identity dominates and can hurt a truly mixed observation.

### 1.5 Files

| File | Contents |
|---|---|
| `controls.json`, `controls.sha256` | Per-session exact reproduction and fitting/calibration control results |
| `evaluation.json` | Retrospective A0–A3 diagnostic scores from the sealed study |

## 2. Primary sequence counting — do complementary observations recover reliable lumbar identities?

`stage1_landmark_v72_study` freezes the selected algorithm on fitting and calibration evidence before scoring retrospective references.

**Criterion.** Joint calibration accuracy at least 50% over all lumbar joint-reference points and 80% among assigned, at least four levels with six correct joint points each, and supported L5 with at least six verified L5 vertices and at least 80% L5 among numbered-as-L5 verified lumbar vertices.

### 2.1 Method

| Arm | Increment over preceding method |
|---|---|
| P0 | Initialize exclusively from a fixed TP sequence, then match available complementary observations |
| P1 | Select the strongest observed sequence across TP-R, TP-L, SAP-R, SAP-L and SP |
| P2 | Allow evidence-supported insertion after monotone matching to the primary sequence |
| P3 | Preserve position list, conditionally subdivide broad SAP proposals and permit supported whole-region assignment afterwards |
| P3-R2, P3-consensus | Controlled alternatives for the longitudinal anchor, with V7 lateral reference held fixed |

- Use robot-base millimetres with `−X` cranial, `+Y` patient right and `+Z` posterior. The local origin follows the V7 measured-frame rule. Correct the measured cranial position by subtracting the fitting-only offsets in that basis. TP is +4.47 mm, SAP −0.79 mm and SP −5.15 mm. Keep the inherited part uncertainty. The 31.14 mm fitted spacing controls compatibility only.
- Before sequencing, assess each region against retained measured sacral support. A 6 mm nearest-support distance, depth of 0.35 fitted spacing, and 55% deep nearby overlap exclude a region from counting. At least 75% deep with weaker support withholds it. Near-edge regions remain eligible. Measured vertices and semantic labels survive exclusion.
- Consolidate plausible fragments within each sequence. Unknown-side observations supply one supplementary sequence per part. Score each eligible primary chain using reliable distinct observations, observed spacing, coverage and complementary support. The primary chain seeds every initial position. Other sequences match monotonically with skips.
- To insert, test existing matches, order, neighbouring spacing and conflicting evidence. A new internal position requires a gap of at least 1.55 fitted spacings and 0.63 spacing clearance. Terminal spacing range is 0.72–1.40. Evidence can be a strong compact observation or independent compatible observations. P3 permits a whole-region assignment within 12 mm if at least 65% of measured points support the best position and margin to the alternative is at least 0.20. A child inherits the original lateral coordinate reference.
- Evaluate plausible starts only after relative alignment. The anchor-specific fitted distance distribution and at least two independent observations must support L5. Competing interpretations and gaps can withhold downstream levels. Absolute numbering in P0–P3 uses no list of five fitted positions. H3 was not run.
- Rank only P2 and P3 by calibration gate, correct joint count, conditional accuracy, fewer duplicated positions and fewer missing owners. P3 was frozen before joining retrospective labels.

### 2.2 Setup

| Item | Value |
|---|---|
| Jobs | 54349657 controls, 54350190 direct counting and retrospective diagnostics |
| Runtime | `$rt/envs/sonogym/bin/python` Python 3.10 with archived `$rt/envs/stage1-python`, four allocated CPUs, single-threaded math, 12 GB, no GPU. NumPy 1.26.4, SciPy 1.15.3, PyTorch 2.5.1+cu121 and Matplotlib 3.10.9 |
| Method | `experiments/multi_anatomy/stage1_model_b_v7_2/protocol.json` and sealed V7.1 fitting estimates |
| References | V6 dataset mask, original 285 retrospectively evaluable right-target vertices, and V7 region matching definition |
| Sample accounting | 10 sessions, 107,125 input and output vertices, zero dropped. 4,643 calibration lumbar points with verified ownership, 1,244 with joint references. Retrospective 9,242 and 2,667 respectively. |

Run the eight examples before the measured study, then run scoring from the sealed actor outputs.

```bash
PYTHONPATH="$rt/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation" \
  OPENBLAS_NUM_THREADS=1 "$rt/envs/sonogym/bin/python" -m unittest -v tests.test_stage1_landmark_v72
study_job=$(sbatch --parsable --dependency=afterok:"$control_job" --job-name=sg-v72-study \
  --account=anest-dept --qos=anest-dept-b --partition=hpg-default --cpus-per-task=4 \
  --mem=12G --time=00:12:00 --output="$out/study-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$rt" -m workflows.multi_anatomy.stage1_landmark_v72_study "$source" "$v51" "$v6" "$old" "$parent" "$out")
```

### 2.3 Results

| Arm | s1365 joint | s1365 joint among assigned | s1365 correct levels ≥6 | Confirmed L5 on s1365 | Retrospective joint | Retro among assigned |
|---|---:|---:|---:|:---:|---:|---:|
| V7.1 B4-E1 | 0/1,244 | 0/0 | 0 | No | 0/2,667 | 0/0 |
| P0 | 0/1,244 | 0/0 | 0 | No | 731/2,667 | 731/898 |
| P1 | 335/1,244 | 335/628 | 3 | Yes | 626/2,667 | 626/911 |
| P2 | 335/1,244 | 335/628 | 3 | Yes | 626/2,667 | 626/911 |
| **P3** | **392/1,244** | **392/700** | **4** | **Yes** | **636/2,667** | **636/921** |
| P3-R2 | 0/1,244 | 0/0 | 0 | No | 794/2,667 | 794/1,092 |
| P3-consensus | 0/1,244 | 0/0 | 0 | No | 636/2,667 | 636/921 |

**Verdict: P3 fails both joint-accuracy requirements at 392/1,244 (31.5%) and 392/700 (56.0%).** Its calibration level-only accuracy is 1,342/4,643 (28.9%) overall and 1,342/2,071 (64.8%) among numbered. Semantic accuracy is 2,782/2,975 (93.5%), laterality is 768/1,244 (61.7%) and sacral recall is 1,652/1,698 (97.3%). The L5 start is supported on s1365, with 132/132 numbered-as-L5 verified lumbar points owned by L5. Conditional level accuracy, complete-identity accuracy and sacral recall measure distinct outcomes.

| Session | P3 primary and initial count | Complement matches | Inserted | Rejected candidate observations, primary / complementary | Caudal excluded regions | B4-E1 → P3 positions | Verified duplicate positions, old → new | Missing owners in P3 | Correct order pairs | Same-level cross-sequence pairs correct | P3 absolute joint |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| s0010 | SP 7 | 28 | 0 | 30 / 41 | 1 | 8 → 7 | 2 → 1 | none | 1,136/1,149 | 43/61 | 0/1,364 |
| s0058 | SP 8 | 25 | 0 | 16 / 26 | 0 | 9 → 8 | 1 → 1 | L2 | 83/91 | 4/9 | 0/861 |
| s0461 | SP 7 | 26 | 1 | 29 / 44 | 0 | 9 → 8 | 4 → 2 | none | 801/821 | 27/48 | 224/959 |
| s0878 | SP 7 | 25 | 0 | 16 / 26 | 7 | 12 → 7 | 2 → 2 | none | 414/422 | 31/42 | 0/1,189 |
| s1361 | SP 5 | 13 | 0 | 9 / 15 | 4 | 8 → 5 | 1 → 0 | none | 179/185 | 18/21 | 372/1,580 |
| s1391 | SP 6 | 11 | 0 | 15 / 21 | 1 | 7 → 6 | 2 → 1 | none | 137/143 | 4/6 | 394/865 |
| s1365 | SP 6 | 20 | 0 | 13 / 23 | 3 | 9 → 6 | 3 → 1 | none | 326/341 | 18/32 | 392/1,244 |
| s1082 original | SP 6 | 7 | 0 | 5 / 6 | 2 | 7 → 6 | 1 → 1 | L2, L3 | 15/15 | 4/6 | 0/366 |
| s1082 recovery | SP 7 | 22 | 0 | 20 / 30 | 5 | 11 → 7 | 3 → 2 | none | 254/271 | 12/31 | 0/1,032 |
| s1336 | SP 8 | 22 | 0 | 19 / 26 | 3 | 10 → 8 | 2 → 2 | none | 483/504 | 32/44 | 636/1,269 |

P3 clearly excluded 26 caudal regions (1,025 vertices) and withheld another 38 regions. Both groups contain zero verified lumbar vertices. Eleven excluded points have verified sacral ownership. Unlabelled points provide no additional verification. At scoring, duplicate positions fell from 21 to 13 across all sessions and from six to five retrospectively. All position counts fell from 90 to 68. Unresolved-owner positions fell from 21 to eight. Rejected candidate observations in the table are actor decisions and may include competing or weak observations. The offline duplicate count measures actual extra positions mapped to the same verified owner.

| Reference part | P3 calibration joint | P3 retrospective joint |
|---|---:|---:|
| TP | 120/417 | 353/1,304 |
| SAP | 0/180 | 31/395 |
| SP | 272/647 | 252/968 |

| Retrospective identity | Part correct | Side correct | Level correct | P3 exact | Wrong level | Unassigned level | A3 exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| L4_TP_R | 112/115 | 112/115 | 100/115 | 100/115 | 0/115 | 15/115 | 100/115 |
| L4_SAP_R | 64/64 | 64/64 | 0/64 | 0/64 | 0/64 | 64/64 | 64/64 |
| L5_TP_R | 57/58 | 57/58 | 57/58 | 57/58 | 0/58 | 1/58 | 57/58 |
| L5_SAP_R | 48/48 | 48/48 | 0/48 | 0/48 | 0/48 | 48/48 | 0/48 |
| Combined | 281/285 | 281/285 | 157/285 | 157/285 | 0/285 | 128/285 | 221/285 |

P3 produces 636/2,667 (23.8%) exact retrospective lumbar point identities and 10/47 (21.3%) correct dominant lumbar regions. The remaining evaluated lumbar regions include five wrong and 32 unresolved. Calibration has 5/17 correct dominant lumbar regions. Retrospective level-only accuracy is 1,438/9,242 (15.6%) and 1,438/2,361 (60.9%) among numbered. Laterality is 1,394/2,667 (52.3%), semantic accuracy 7,877/8,385 (93.9%) and sacral recall 5,321/5,586 (95.3%). Across all ten sessions P3 identifies 2,018/10,729 (18.8%) lumbar joint-reference points. This aggregate includes fitting and calibration sessions. P3 leaves 12,923/30,936 (41.8%) retrospective measured points without a complete identity and 43,639/107,125 (40.7%) across all sessions. These counts include measured surfaces without identity references.

| Perturbation, P3 | s1336 retained numbered | Changed to another level | Lost level | Exact joint after perturbation |
|---|---:|---:|---:|---:|
| Remove one TP proposal | 2,555 | 0 | 367 | 530/1,269 |
| Remove one SAP proposal | 2,555 | 0 | 265 | 605/1,269 |
| Incomplete cranial sacral returns | 2,555 | 7 | 653 | 270/1,261 |
| Missing longitudinal band | 2,292 | 0 | 2,292 | 0/1,131 |

Proposal removal reruns counting on the unchanged measured cloud. Missing-band and sacral perturbations rerun both frozen encoders and the complete actor from retained measurements. Across retrospective sessions, missing-band switched 340/3,326 retained previously numbered vertices to another level and made another 2,780/3,326 unresolved. V7 changed or withdrew numbering on 2,804/3,955 in its reported missing-band run. The baseline numbered populations differ. Recovery s1082 starts with no absolute coverage, and s1082 original accounts for all 340 changed assignments.

### 2.4 Reading it

- The synthetic tests confirm that TP or SAP can seed the complete sequence, that complementary parts can fill the missing position without creating a duplicate, and that offset, fragment, caudal, entire-gap and fixed-side cases follow the requested behavior. In the measured cohort P3 selected SP every time. Measured evidence therefore supports adaptive selection away from fixed TP, with no demonstrated SAP-primary measured success.
- P2/P3 added one position in s0461. Calibration and retrospective paths added none. P3 divided four measured SAP parents, in s0058, s0461, s1361 and s1365. On s1365, later matching/subdivision adds 57 joint-correct points over P2, while the SAP joint result remains zero.
- s1365 recovers a supported first lumbar position yet still assigns two positions predominantly to L1. Its neighboring aligned groups overlap verified owners. s1336 starts counting at its second position despite an earlier mostly-L5 position, so its L5 decision fails the evaluator check. Its broad SAP R29 remains unresolved. s1082 recovery keeps the mostly-L4 SAP R32 whole and finds a relative match, but its E1 transition does not support absolute numbering. Original s1082 has little supported side evidence and yields no complete correct lumbar identity despite a confirmed L5 start.
- Numbered unknown tissue remains an error risk. P3 assigns levels to 1,360 unlabelled retrospective points and 66 verified S1 points. The actor has no validated S1 identity cue. These assignments are failed or unverified extrapolations. The measured support test alone cannot resolve transition identity.
- The next bounded experiment is to inspect why individual SP observations pass chain selection twice for one owner, and why caudal L5 evidence competes with another position. Use fitting and calibration observation-level references and the existing measured lateral sequences to test per-structure consolidation and a stronger transition check. Separately test whether the remaining SAP supports are sufficient to distinguish neighboring levels. This study does not establish a need for new acquisition.

### 2.5 Files

| File | Contents |
|---|---|
| `calibration.json`, `predictions.json`, `evaluation.json` and seals | Frozen selection and point, region, position, transition, robustness and target evaluations |
| `actor/<session>.npz`, `actor/<session>.json` | Intermediate per-arm arrays and evidence, stored on HiPerGator |
| `experiments/multi_anatomy/stage1_model_b_v7_2/protocol.json` | Resolved study configuration |

## 3. Measured map — can the recovered evidence be inspected and retrieved?

`stage1_landmark_v72_review` exports the V7.2 study into the existing WebGL review infrastructure.

**Criterion.** Preserve all ten original vertex arrays and indices, separate actor and evaluator data physically, verify native Chromium WebGL interactions and validate the archive and SHA-256.

### 3.1 Method

Reuse the V7 camera, semantic colors and measured frame/lane filters. Show the primary chain, complementary matches, insertion and rejected candidates, relative and absolute identifiers, caudal exclusions and competing starts. The A3 and original V7 comparisons use separate color modes. The offline layer shows the qualified reference and identification errors. Four detailed profile panels compare the frozen B4-E1 positions with initial and final P3 positions.

### 3.2 Setup

```bash
review_job=$(sbatch --parsable --dependency=afterok:"$study_job" --output="$out/review-%j.log" \
  hpg/jobs/stage1_landmark_v72_review.sbatch "$rt" "$source" "$v6" "$old" "$parent" "$out")
```

HiPerGator review job 54350245 rendered the maps and ran 24 regressions. The initial drag check failed. Browser check 54351528 used an unobstructed canvas input target. Its pixel comparison still failed when it read the non-preserved framebuffer between draws. Job 54351999 verifies the same HTML after capturing the framebuffer during a redraw. The launch uses archived Chromium headless shell and Node from the V7 browser runtime. To create the archive, run the following from the implementation commit after placing `START_HERE.md` and the Slurm accounting table in the artifact directory.

```bash
"$rt/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v72_package "$source" "$v6" "$out"
(cd "$out" && sha256sum -c MODEL_B_V7_2_REVIEW.zip.sha256)
```

### 3.3 Results

**Verdict: engineering checks pass.** The review maps preserve original XYZ and indices for all 107,125 measured vertices in 10 sessions. All 24 regressions passed. Job 54351999 verified both HTML files in actual Chromium WebGL 1.0 with the ANGLE SwiftShader software renderer. It checked rotation, pan, zoom, 3D label selection in all ten scenes, frame and lane filtering and the evaluator and blind controls. The archive contains the browser receipt, screenshot and file checksums.

### 3.4 Reading it

- `anatomical_spine_map_actor.html` displays P3 research outputs. In the evaluator file, choose **Offline evaluator** to inspect the reference and error layers.
- The identity index returns measured region indices for the predicted name. Inspect assignment evidence and alternatives before interpreting a returned identity as correct.

### 3.5 Files

| File | Contents |
|---|---|
| `anatomical_spine_map_actor.html`, `anatomical_spine_map.html` | Standalone interactive measured point clouds |
| `maps/<session>/` | CSV, NPZ, colored binary PLY, anatomical region manifest and identity index |
| `*_before_after.png`, `*_anchor_sequences.png` | Measured comparisons, including all retrospective sessions |
| `regression.txt`, `viewer_test.json`, `native_webgl_review.png` | Regression and browser evidence |
| `MODEL_B_V7_2_REVIEW.zip`, `MODEL_B_V7_2_REVIEW.zip.sha256` | Review package and detached integrity digest |
