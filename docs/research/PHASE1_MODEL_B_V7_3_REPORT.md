# Model B V7.3 systematic failure investigation and anatomical counting repair

This CPU-only study isolates errors in direct anatomical counting on existing measured ultrasound surfaces. Acquisitions, reconstruction, coordinates, vertex indices, evaluator masks and both V5.1 semantic checkpoints are frozen.

## Result

**The reference-guided investigations recover substantial calibration headroom, but no actor repair passes the unchanged engineering gate. Q0 remains the selected direct-counting method.**

| Comparison | Calibration lumbar joint | Among assigned | Verdict |
|---|---:|---:|---|
| Q0, unchanged P3 | 392/1,244 (31.5%) | 392/700 (56.0%) | Fails both accuracy criteria |
| A3 legacy comparator | 400/1,244 (32.2%) | 400/704 (56.8%) | Stronger numerical comparator, below the gate |
| Q-All actor repair | 0/1,244 (0.0%) | 0 assigned | Fails to establish L5 |
| Reference subdivision with frozen sides | 657/1,244 (52.8%) | 657/763 (86.1%) | Evaluator-only intervention, four levels and a confirmed L5 |

Clinical validation remains **NOT_ESTABLISHED**. Retrospective results cover two previously examined anatomies. No independent confirmation or Phase 2 execution is included.

## 1. Failure investigation — which suspected mechanisms affect the measured outputs?

`stage1_landmark_v73_investigation` reproduces point arrays before isolating H1–H7. Reference interventions run on fitting and calibration only. The [notation](../notation.md#model-b-v73-failure-investigations-and-repair-comparisons) defines the H and Q comparisons.

**Criterion.** Exact reproduction on all ten sessions. A hypothesis requires a change in a matched diagnostic to attribute any measured error to it.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| Lumbar joint | [Measured anatomical identity accuracy](../notation.md#measured-anatomical-identity-accuracy), excluding Sacrum |
| Position duplication and unresolved ownership | [Duplicate and missing relative positions](../notation.md#duplicate-and-missing-relative-positions) |
| Relative correctness on right-target vertices | [Observed relative correspondence](../notation.md#observed-relative-correspondence) |

### 1.1 Method

Reproduce A0–A3 and P3 from frozen R2-61 and E1-61 probabilities and archived Model A clouds. Require exact XYZ and exact part, level, side, confidence, region and relative-position arrays against the sealed V7.2 prediction artifacts. No retrospective reference joins in this step.

For H1, combine observations with at least six verified joint references for the same part, side and owner and at least 80% owner purity. A separate reference split partitions verified owner groups with at least six points and at least 18% of qualified ownership. Points outside those groups remain a separate measured patch. The initial split also reran lateral inference. The follow-up `fixed_side_subdivision.json` fixes the original lateral reference, inherits the original per-parent lateral evidence during counting and holds the measured P3 side array fixed when scoring. H4 tests SAP-only subdivision in both forms.

Force each available sequence separately for H2. Log the actual additive observation term, complementary contribution, spacing penalty, agreement and coverage. H3 records the actual source observation ID at each support call and compares monotone exclusive matches at the fixed relative locations. Its rank test replaces the complementary term on each existing candidate chain, then reselects the chain. It does not search the space of all exclusive chains.

H4 tests changing SAP associations alone to a slot with the verified owner, numbering alone to the current slot's dominant verified owner, and both. A valid associated slot must exist. H5 holds relative positions fixed, compares existing starts, a full-chain score including skipped positions and unnumbered tail, exclusive start votes, reference edge with its fitting-only offset distribution and an evaluator-selected observed L5. H6 substitutes reference laterality with part and level unchanged. H7 contrasts measured distributions with the previous regression fixtures.

### 1.2 Setup

| Item | Value |
|---|---|
| Base commit | `8d5150af233ca36736b3169a59c016e1ae3e625d` |
| Fit | s0010, s0878, s0461, s1361, s0058, s1391 |
| Calibration | s1365 only |
| Retrospective | s1336, s1082 original, s1082 recovery |
| Diagnostic run | 54384120, `anest-dept`, four allocated CPUs, 12 GB, CPU-only |
| Anatomical reference | `MBB_POC_MEDICAL_TECHNICAL_REFERENCE_v1.0.md`, SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71` |

From the checked-out implementation commit, set the archived paths and use a new output directory.

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
art="$root/artifacts"
rt="${root}-runtime"
source="$art/stage1-3d-landmark-detection-20261204"
v51="$art/stage1-model-b-v5-1-20261204"
v6="$art/stage1-model-b-v6-20261204"
old="$art/stage1-model-b-v7-20261205"
parent="$art/stage1-model-b-v7-1-20261205"
prior="$art/stage1-model-b-v7-2-20261205"
out="$art/stage1-model-b-v7-3-reproduction"
mkdir -p "$out"
sbatch --parsable --job-name=sg-v73-investigate --qos=anest-dept-b --cpus-per-task=4 --mem=12G \
  --time=00:12:00 --output="$out/investigate-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$rt" -m workflows.multi_anatomy.stage1_landmark_v73_investigation "$source" "$v6" "$old" "$parent" "$prior" "$out"
```

All 107,125 vertices across ten sessions are retained. The label-bearing diagnostic includes seven development sessions.

### 1.3 Results

| Reproduced prediction | s1365 calibration | Retrospective, scored against the preserved masks in V7.2 |
|---|---:|---:|
| A0 | 4/1,244 | 686/2,667 |
| A1 | 184/1,244 | 756/2,667 |
| A2 | 172/1,244 | 865/2,667 |
| A3 | 400/1,244 | 891/2,667 |
| P3 | 392/1,244 | 636/2,667 |

| Hypothesis | Diagnostic result | Verdict and response |
|---|---|---|
| H1 | Reference fragment grouping at calibration raised 392 to 457 correct and cross-sequence correspondence from 18/32 to 25/36. The verified duplicate count remained one. | Partially supported. Test geometry-based consolidation and an independently matched pre-count subdivision. |
| H2 | s1365 SP scored 6.47 from six observations with two distinct verified owners in the primary observations. TP-L scored 3.37 from three distinct verified owners. Forcing TP-L cut duplicates from one to zero but reduced calibration joint from 392 to 371. In fitting, forced TP-L recovered 997 exact points in s0010 and TP-R recovered 711 in s0878, where P3 had zero. | Supported that selection depends on observation quantity and can pick the weaker anatomical chain. No universal best part. Test bilateral TP/SAP with SP as support. |
| H3 | 663 repeated evaluations at different provisional positions in primary scoring and two during insertion. Zero above-threshold reused votes on fixed final positions across seven sessions. Exclusive rescoring changed no exact joint counts. | Code-level reuse confirmed. Its effect on accepted duplicates is unsupported in this cohort. Defer Q3. |
| H4 | On s1365 SAP points, fixing association lifts correct levels to 163/180 and joint to 19/180. Fixing numbering alone yields 0/180 correct levels and joint points. Together gives 163/180 and 19/180. | Association is a bottleneck. Laterality caps the joint gain. Test downstream labeling without changing counting or relaxing all cutoffs. |
| H5 | Full-chain and exclusive-start controls unchanged on all seven joint totals. A verified L5 start improves s0010 from 0 to 562, s0058 from 0 to 143 and s0878 from 0 to 216. Reference edge makes s1365 fall from 392 to 0 when positions are fixed. | Transition uncertainty matters. The tested shorter-suffix explanation did not produce a causal improvement. Defer Q5. |
| H6 | Oracle side raises s1365 from 392 to 512, with part and level fixed. The baseline assigns 768/1,244 side decisions, all correct. | Supported. Test a separate conservative geometric overlay. |
| H7 | Measured SAP width reaches 69.1 mm, whereas the earlier synthetic width was 7 mm. Same-owner fragments are separated by up to 26.0 mm for TP, 40.6 mm for SAP and 38.9 mm for SP. Between-owner distances overlap those ranges. | Supported. Retain the historical tests and add measured-scale fixtures. |

| Part | Raw regions | After geometric consolidation and eligibility | Verified-owner observations | Substantially mixed | Same-owner distance median / max mm |
|---|---:|---:|---:|---:|---:|
| TP | 187 | 163 | 131 | 0 | 7.6 / 26.0 |
| SAP | 83 | 73 | 50 | 29 | 26.9 / 40.6 |
| SP | 219 | 180 | 111 | 12 | 10.4 / 38.9 |

The matched all-part reference subdivision recovers **657/1,244 (52.8%)** joint identities and **657/763 (86.1%)** among assigned. It reaches four levels with six correct joint points and confirms L5. Its duplicate count increases from one to two. Holding the frozen side array removes 53 changes that the earlier prototype could have used at s1365. The SAP-only reference subdivision leaves the total at **392/1,244**. The gain requires changing which observations drive the order. It cannot be attributed to SAP splitting or to reducing duplicates alone.

**Verdict: reproduction passes.** H1, H2, H4, H6 and H7 justify bounded tests. H3 and H5 provide no measured basis for standalone actor changes under these interventions.

### 1.4 Reading it

- The H1 consolidation effect comes with no reduction in the calibration duplicate count. It changes cross-sequence matches and correct level counts, so fragmentation explains part of the failure.
- The s1365 R2 and E1 measured-edge errors are +42.23 mm and +17.24 mm. The failure of the reference-edge control illustrates that better measured-edge accuracy does not assure an adequate L5 transition for the existing positions and assumptions.
- H4 compares the same qualified SAP denominators. Its per-point reference intervention can recover points from mixed proposals and is an upper-bound diagnostic, not a region-label algorithm.
- H3 logs repetition across competing provisional positions. Such repetition is separate from giving one supporting observation two votes in an accepted sequence.

### 1.5 Files

| File | Contents |
|---|---|
| `investigation.json` and seal | H1–H7 evidence and implementation decisions |
| `diagnostic_evidence.json` and seal | Per-anatomy raw observations, candidate-score decomposition, repeated votes, SAP pathways and starting hypotheses |
| `fixed_side_subdivision.json` and seal | Matched reference-split confirmation with fixed side decisions |

## 2. Repair comparisons — which changes improve calibration?

`stage1_landmark_v73_study` evaluates each change on the fixed measured cohort, performs calibration robustness and seals configurations before accessing retrospective references.

**Criterion.** The unchanged engineering gate requires 50% lumbar joint accuracy overall, 80% among assigned, at least four levels with six correct joint points each and an evaluator-confirmed L5 start.

### 2.1 Method

| Arm | Controlled change |
|---|---|
| Q0 | Exact P3 |
| A3 | Robust E1 anchor and open whole regions with legacy positions |
| Q1 | Merge close fragments only when an independent part supports both and no independent sequence supports separate positions. Bound the complete longitudinal span to 0.70 fitted spacing and lateral spread to 10 mm. |
| Q1-split | Use P3's existing selective measured subdivisions before counting. Freeze their final proposal membership and lateral assignments. |
| Q2 | Align left/right TP and SAP separately with monotone pairing within 0.53 fitted spacing. Rank the resulting chains by coherent evidence, coverage and measured support. SP confirms existing levels and can support the start, with no SP-only position insertion in this arm. |
| Q4 | Keep geometry and relative positions fixed. For previously unassigned confident SAP, label a measured region when it has unique measured support and an existing numbered TP/SP corroborates the position. Use radius `hypot(12 mm, fitted SAP spread)`, share ≥0.52, winning margin ≥0.23 and semantic confidence ≥0.76. |
| Q6 | Keep numbering fixed. Fill only unknown sides using multiple nearby independent SP or bilateral TP/SAP midline supports. Radius is 1.10 fitted spacings, with local lateral MAD ≤3 mm and existing side clearance. |
| Q-All | Combine Q1, Q1-split, Q2 and Q4 with the original side array. |
| Q-All-no-Q2 | Omit bilateral primary selection from Q-All to test the interaction. |
| Q-All-side | Apply the Q6 overlay to Q-All as a separate evaluation. |

No new measured point is added or dropped. All numbering arms preserve the original P3 pointwise part and side. Rank direct-numbering arms by unchanged gate, number of correct joint points, conditional joint accuracy and fewer duplicates on s1365. A3 and side-changing arms are comparators. Actor input has only measured geometry, frozen semantic outputs, permitted orientation and frozen fitting priors. The evaluator joins references after sealing per-arm predictions.

### 2.2 Setup

Use the archived CPU runtime (Python 3.10, NumPy 1.26.4, SciPy 1.15.3 and the original PyTorch environment). Copy the checked investigation receipt into the new output directory after confirming the diagnostic evidence digest.

```bash
cp experiments/multi_anatomy/stage1_model_b_v7_3/investigation.json "$out/investigation.json"
(cd "$out" && sha256sum investigation.json > investigation.sha256)
PYTHONPATH="$rt/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation" \
  OPENBLAS_NUM_THREADS=1 "$rt/envs/sonogym/bin/python" -m unittest -v tests.test_stage1_landmark_v73
study_job=$(sbatch --parsable --job-name=sg-v73-study --qos=anest-dept-b --cpus-per-task=4 --mem=12G \
  --time=00:12:00 --output="$out/study-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$rt" -m workflows.multi_anatomy.stage1_landmark_v73_study "$source" "$v51" "$v6" "$old" "$parent" "$prior" "$out")
```

Study job 54385488 uses the 1,244 calibration joint-reference points and the same 2,667 retrospective joint-reference points. Level-only scores include 4,643 and 9,242 verified lumbar points respectively. The engineering selection and all arm configurations are sealed before retrospective scoring. Job 54384677 stopped during actor verification when it compared A3 side decisions with P3. The successful rerun checks each historical comparator against its own archived output and confirms the unchanged P3 side array for all principal repair arms.

### 2.3 Results

| Arm | Calibration lumbar joint | Among assigned | Correct levels ≥6 | L5 confirmed | Fitting joint | Retrospective joint | All-session positions / duplicates |
|---|---:|---:|---:|:---:|---:|---:|---:|
| A3 | 400/1,244 | 400/704 | 4 | Yes | 2,338/6,818 | 891/2,667 | 49 / 1 |
| Q0 | 392/1,244 | 392/700 | 4 | Yes | 990/6,818 | 636/2,667 | 68 / 13 |
| Q1 | 390/1,244 | 390/763 | 4 | Yes | 1,552/6,818 | 676/2,667 | 66 / 11 |
| Q1-split | 392/1,244 | 392/700 | 4 | Yes | 990/6,818 | 636/2,667 | 68 / 13 |
| Q2 | 0/1,244 | — (0 assigned) | 0 | No | 2,179/6,818 | 971/2,667 | 44 / 4 |
| Q4 | 392/1,244 | 392/700 | 4 | Yes | 990/6,818 | 636/2,667 | 68 / 13 |
| Q6 | 392/1,244 | 392/700 | 4 | Yes | 1,299/6,818 | 636/2,667 | 68 / 13 |
| Q-All | 0/1,244 | — (0 assigned) | 0 | No | 2,378/6,818 | 830/2,667 | 44 / 5 |
| Q-All-no-Q2 | 392/1,244 | 392/700 | 4 | Yes | 1,575/6,818 | 676/2,667 | 66 / 11 |
| Q-All-side | 0/1,244 | — (0 assigned) | 0 | No | 2,588/6,818 | 830/2,667 | 44 / 5 |

**Verdict: no actor arm passes.** Q0 remains selected under the calibration ranking. Q-All abstains on all complete lumbar calibration identities. Dropping Q2 restores 392 correct calibration identities, while reducing Q-All’s retrospective joint count from 830 to 676. The geometry-only side overlay does not recover an absolute number where transition evidence fails.

The Q2 and Q-All first observed calibration position is −2.5 mm, 35.3 mm cranial to the measured E1 edge. The Q0 first position is −20.7 mm, 17.1 mm cranial to that edge. Q0 receives verified L5 support. Q2 picks SAP-R and misses that early position even though SP can support it as primary in Q0. No retrospective ranking was used to alter this choice.

### 2.4 Reading it

- Q2 produces the largest individual fitting gain, 2,179 versus 990 correct Q0 joint points. It gains 335 points retrospectively and still fails calibration. Q-All gains fewer retrospective points and reduces measured duplicate positions from 13 to five across all sessions. Its duplicate reduction did not fix numbering.
- Q1 gains 562 fitting points and 40 retrospective points, with two fewer correct calibration points. Moving the existing P3 subdivisions earlier leaves joint totals unchanged. This leaves a gap between geometry-based proposal handling and reference-informed subdivision.
- Q4's downstream SAP rule changes no complete joint results on the matched cohort. Q1 and Q-All recover 26 right L4 SAP points when the underlying associations change, and number all 48 right L5 SAP points incorrectly. A3 remains more accurate on the 285 right-target points.
- Q6 adds 290 correct side decisions on fitting s1361 and 61 on s1391, with no new verified side errors in those cases. It adds no verified side coverage on the P3 calibration or retrospective masks. Q-All-side recovers 75 correctly sided calibration vertices, from 768/1,244 to 843/1,244, and remains unable to establish an absolute start.

### 2.5 Files

| File | Contents |
|---|---|
| `calibration.json`, `predictions.json`, `evaluation.json` | Frozen configuration, per-arm prediction hashes and matched per-session scores |
| `actor/<session>.npz`, `actor/<session>.json` | Full per-arm measured predictions and region traces on HiPerGator |
| `protocol.json` | Resolved selection and repair parameters |

## 3. Remaining errors — what limits absolute identification and robustness?

`stage1_landmark_v73_evaluation` joins measured ownership only during scoring. The output gives a mutually exclusive first failure for each joint-reference point and overlapping secondary evidence.

**Criterion.** Preserve the 285-point right-target denominator, distinguish observed association from absolute naming, and evaluate retained geometry through real perturbation reruns.

### 3.1 Method

First check exact joint correctness. For failures, inspect missing proposal, part error, caudal exclusion, missing verified slot, mixed consolidation, absent association, verified wrong slot, unsupported or unconfirmed transition, duplication, numbering ambiguity and laterality in that order. These labels classify where the observed decision first fails. Shared or unknown ownership and laterality can still contribute later in the decision chain. A missing reference or a failed decoder decision does not demonstrate missing anatomical information.

### 3.2 Setup

Calibrate robustness on s1365 with P3, Q-All and the selected numbering arm. Remove the largest TP, SAP or SP proposal separately while keeping the measured cloud. For missing longitudinal band and incomplete cranial sacral returns, rerun both frozen semantic encoders and geometry on the retained vertices. Measure changed absolute labels separately from lost labels and relative alignment on the same measured indices.

### 3.3 Results

| Selected Q0 metric | Calibration | Retrospective |
|---|---:|---:|
| Exact part, level and side | 392/1,244 | 636/2,667 |
| Correct absolute level | 1,342/4,643 | 1,438/9,242 |
| Correct part including Sacrum | 2,782/2,975 | 7,877/8,385 |
| Correct side / complete side reference | 768/1,244 | 1,394/2,667 |
| Correct sacral reference vertices | 1,652/1,698 | 5,321/5,586 |

Q0 correct dominant lumbar regions on s1365 were 5/17, with two wrong and ten unresolved. Retrospective results were 10/47, with five wrong and 32 unresolved. Correct joint counts across L1–L5 were 2, 54, 22, 292 and 22 on calibration and 0, 0, 171, 236 and 229 on retrospective data. The complete machine-readable scores preserve denominators per level, part, anatomy and sequence.

| Part | s1365 Q0 joint | Retrospective Q0 joint | Retrospective Q-All joint |
|---|---:|---:|---:|
| TP | 120/417 | 353/1,304 | 458/1,304 |
| SAP | 0/180 | 31/395 | 57/395 |
| SP | 272/647 | 252/968 | 315/968 |

| Primary decision on a jointly evaluable Q0 point | s1365 | Retrospective |
|---|---:|---:|
| correct | 392 | 636 |
| ambiguous or incorrect count | 0 | 93 |
| duplicate relative position | 0 | 26 |
| failed downstream region assignment | 279 | 639 |
| incorrect cross-sequence association | 339 | 316 |
| incorrect semantic part | 87 | 67 |
| missing anatomical observation | 27 | 44 |
| missing or incorrect laterality | 120 | 25 |
| missing relative position | 0 | 198 |
| unconfirmed absolute starting level | 0 | 230 |
| unsupported sacral transition | 0 | 393 |

| Target | Correct part / side | Q0 relative / level / joint | Q0 wrong / unassigned level | Q-All relative / level / joint | Q-All wrong / unassigned level | A3 exact |
|---|---:|---:|---:|---:|---:|---:|
| L4_TP_R (n=115) | 112 / 112 | 112 / 100 / 100 | 0 / 15 | 112 / 112 / 112 | 0 / 3 | 100 |
| L4_SAP_R (n=64) | 64 / 64 | 0 / 0 / 0 | 0 / 64 | 26 / 26 / 26 | 38 / 0 | 64 |
| L5_TP_R (n=58) | 57 / 57 | 57 / 57 / 57 | 0 / 1 | 57 / 57 / 57 | 0 / 1 | 57 |
| L5_SAP_R (n=48) | 48 / 48 | 0 / 0 / 0 | 0 / 48 | 0 / 0 / 0 | 48 / 0 | 0 |

| Calibration perturbation | Q0 exact lumbar joint | Q0 changed / lost among retained numbered | Q-All exact lumbar joint |
|---|---:|---:|---:|
| incomplete sacral edge | 0/1,244 | 0 / 2794 of 2,794 | 0/1,244 |
| missing band | 22/952 | 182 / 547 of 2,341 | 0/952 |
| remove SAP | 392/1,244 | 0 / 0 of 2,794 | 0/1,244 |
| remove SP | 176/1,244 | 0 / 813 of 2,794 | 0/1,244 |
| remove TP | 392/1,244 | 0 / 0 of 2,794 | 0/1,244 |

| Session | Q0 → Q-All observed positions | Missing verified owners, Q0 → Q-All | Correct distinct-owner order, Q0 → Q-All | Correct same-owner cross-sequence association, Q0 → Q-All |
|---|---:|---|---:|---:|
| s1365 | 6 → 4 | none → L4 | 326/341 → 140/171 | 18/32 → 7/15 |
| s1336 | 8 → 6 | none → none | 483/504 → 390/404 | 32/44 → 33/34 |
| s1082 original | 6 → 1 | L2, L3 → L1, L2, L3, L5 | 15/15 → no evaluable pair | 4/6 → 1/1 |
| s1082 recovery | 7 → 5 | none → L1 | 254/271 → 262/274 | 12/31 → 11/18 |

**Verdict: association and absolute starting evidence remain the main bottlenecks.** Q0 retains 68 positions with 13 verified duplicates and eight unresolved-owner positions across ten sessions. Q-All has 44 positions, five duplicates and no supported calibration start. The single remaining s1082-original position illustrates the trade-off between eliminating duplicates and dropping needed positions. Missing-band and sacral-edge perturbations preserve some relative geometry while degrading absolute identity.

### 3.4 Reading it

- Retrospective Q0 right SAP failures start with association. The 112 points have correct parts and sides. Seventy-three lack a downstream assignment and 39 are associated to a wrong dominant-owner position. The latter include the s1082 recovery proposal whose absolute transition also remains unresolved. A single coverage threshold cannot explain both cases.
- Q0 leaves 43,639/107,125 (40.7%) measured points without complete identity. That count includes points without reference labels. There are 923 wrong level assignments among 2,361 numbered retrospective points with verified lumbar ownership. There are also 66 numbered verified S1 points and 1,360 numbered unlabelled points.
- The fixed-side all-part reference subdivision passes the numerical calibration gate using these measurements, so the current observations have demonstrable headroom. The actor did not reliably identify the same structure boundaries and L5 support. The results do not establish identifiability for every unresolved patch or a requirement for new acquisition.
- Stop at V7.3. The most specific remaining investigation is differentiating the repeated and mixed TP/SP observations that make the nearer L5 position visible to Q0 and disappear from Q2. Use fitting and calibration reference evidence and preserve the direct counting formulation.

### 3.5 Files

| File | Contents |
|---|---|
| `evaluation.json` | Per-part, level, dominant region, target and failure decomposition |
| `robustness.json` | Calibration robustness with retained denominators |
| `regression.txt` | Historical and fitting-derived regression results |

## 4. Measured 3D atlas — can the evidence and original vertices be inspected?

`stage1_landmark_v73_review` reuses the V7.2 map pipeline and the V7 Chromium runtime.

**Criterion.** Original coordinates and indices in all formats, exactly ten scenes, physical reference isolation, native WebGL interactions, a valid ZIP and verified SHA-256.

### 4.1 Method

Export the selected direct-counting method and compare it against unmodified P3, A3 and Q-All. Preserve the semantic colors. The viewer shows independent lateral and SP sequences, monotone complementary matches, source fragments, selected primary observations, rejected positions, alternative starts, caudal observations and changed identities. The evaluator HTML alone embeds reference arrays. Static figures use measured predictions.

### 4.2 Setup

```bash
sbatch --parsable --dependency=afterok:"$study_job" --output="$out/review-%j.log" \
  hpg/jobs/stage1_landmark_v73_review.sbatch "$rt" "$source" "$v6" "$old" "$prior" "$out"
PYTHONPATH="$rt/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation" \
  "$rt/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v73_review "$source" "$v6" "$old" "$prior" "$out" --package
(cd "$out" && sha256sum -c MODEL_B_V7_3_REVIEW.zip.sha256)
```

Set up `START_HERE.md` and `slurm_accounting.psv` from the archived commands and completed jobs before packaging. The established artifact root for the executed study is `$art/stage1-model-b-v7-3-20261205`.

### 4.3 Results

**Verdict: the engineering checks pass.** Review job 54385494 passed all 35 regression tests, including 11 new measured-scale cases, and verified both HTML files in actual Chromium WebGL 1.0 using ANGLE SwiftShader. The run exercised all ten scenes, label selection, rotation, pan, zoom, frame and lane filtering, Q-All comparison rendering, exclusive evidence and the evaluator and blind modes. There were zero WebGL errors.

Independent export verification checked original coordinates and vertex indices across CSV, NPZ and PLY on all 107,125 points. The review includes actor and evaluator scenes, a screenshot, the diagnostic receipts and real Q0 versus Q-All comparison figures. The archive builder tests the ZIP and rehashes every payload against the file manifest.

### 4.4 Reading it

- Open `anatomical_spine_map_actor.html` and select a 3D label or measured point to see why an identity was assigned or withheld.
- Enable **Offline evaluator** in the separate evaluator HTML to inspect reference identities and discrepancies.

### 4.5 Files

| File | Contents |
|---|---|
| `anatomical_spine_map_actor.html`, `anatomical_spine_map.html` | Standalone interactive measured atlas |
| `maps/<session>/` | CSV, NPZ, colored binary PLY and region/sequence manifest |
| `*_before_after.png`, `*_anchor_sequences.png` | Measured surface and sequence comparisons |
| `viewer_test.json`, `native_webgl_review.png` | Browser verification and screenshot |
| `MODEL_B_V7_3_REVIEW.zip`, `MODEL_B_V7_3_REVIEW.zip.sha256` | Review package and detached integrity digest |
