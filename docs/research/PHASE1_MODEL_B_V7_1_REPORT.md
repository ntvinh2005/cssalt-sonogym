# Model B V7.1 anatomical counting recovery on measured ultrasound surfaces

V7.1 separates the observed sacral edge, relative anatomical order and absolute numbering on the frozen V7 measured cohort. The R2-61 and E1-61 weights, Model A, reconstructions and evaluator reference masks come from the sealed parent experiments. Clinical validation remains NOT_ESTABLISHED.

## Result

**V7.1 recovers a measurable subset of discarded SAP identities in the width-only arm. The combined observed-sequence method fails the absolute numbering gate.** B2-E1 is the calibration-selected research comparator with 385/1,244 (30.9%) total lumbar joint accuracy. It reaches 422/2,667 (15.8%) retrospectively. The combined B4-E1 map retains observed relative order and abstains from absolute numbering in the three retrospective sessions. The anatomies in these sessions have informed earlier development.

| Check | Evidence | Decision |
|---|---|---|
| Original V7 verified | Exact vertex assignments on ten sessions and 112 right target SAP points excluded by width | Reproduced |
| Width eligibility | B1-whole recovers 64/64 L4 right SAP and misnumbers 48/48 L5 right SAP within the target references | Partial recovery with significant errors |
| Observed relative order | V7.1 builds independent sequences and uses observations for positions | Over-segmentation of candidate positions remains |
| Lumbar calibration gate | Best arm 385/1,244 (30.9%), required 50% | Fail |

## 1. Reproduction and sacral support — why did the original start fail?

`stage1_landmark_v71_study reproduce` verifies the exact C3 vertex assignments. `calibrate` scores the measured sacral support on fitting and calibration data before any V7.1 retrospective scoring.

**Criterion.** Reproduce all V7 arrays on 10 sessions and confirm the 26 mm exclusions and s1365 edge displacement. Assess observed-edge error independently of the consistency of the starting identity.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| B0–B4 | [V7.1 repair comparisons](../notation.md#model-b-v71-repair-comparisons) |
| V1, V2, … | [Relative vertebral position](../notation.md#relative-vertebral-position) |
| Joint identity | [Measured anatomical identity accuracy](../notation.md#measured-anatomical-identity-accuracy), restricted to lumbar jointly evaluable points in the V7.1 gate |
| Dominant owner | [Observed proposal ownership purity](../notation.md#observed-proposal-ownership-purity) |

### 1.1 Method

- Verify the V7 ZIP SHA-256, prior study seals, authorized data partition, Model A dependency receipt, semantic checkpoints and public V4 orientation. Use cranial −X, lateral +Y and posterior +Z with the measured cloud mean as origin. The medical-technical reference SHA-256 is `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. Model A and both frozen semantic predictions are reused. Perturbed views rerun both frozen semantic encoders on CPU.
- Compare the full V7 component chosen by span times square root of count with a broad continuous support profile. On each 4 mm connected candidate with Sacrum probability ≥0.75, sample 5 mm steps with 8 mm local windows. Require three consecutive adequate windows, each with width ≥15 mm, width ≥55% of its component's 80th percentile width, and support ≥55% of its component's 80th percentile local count, with a 12-point floor. Rank runs by capped count and measured confidence. Estimate the edge from the 95th percentile *within the selected run*. Record rejected vertices, including verified Sacrum lost and unknown observations. The main change is selection of continuous broad support before percentile estimation.
- Compare robust R2 and E1 edges as well as their midpoint when they agree within 12 mm. E1 variants change anchor evidence only. R2 part probabilities remain the input in every arm. Report signed error as predicted minus reference cranial coordinate. The reference is the V7 edge statistic on qualified measured sacral support and does not define the anatomical transition.
- Separate midline and side from the absolute numbering gate. A measured sacral anchor coordinate may support midline estimation even when transition validation fails. Preserve unresolved S1 in the reference.

### 1.2 Setup

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
rt="$root-runtime"
src="$root/artifacts/stage1-3d-landmark-detection-20261204"
v51="$root/artifacts/stage1-model-b-v5-1-20261204"
v6="$root/artifacts/stage1-model-b-v6-20261204"
v62="$root/artifacts/stage1-model-b-v6-2-20261205"
old="$root/artifacts/stage1-model-b-v7-20261205"
campaign="$root/artifacts/stage1-model-b-v7-1-20261205"
out="$(mktemp -d "$root/artifacts/stage1-model-b-v7-1-replay.XXXXXX")"
cd "$campaign/checkout"
rep=$(sbatch --parsable --job-name=sg-v71-reproduce --qos=anest-dept-b --cpus-per-task=4 \
  --mem=12G --time=00:10:00 --output="$out/reproduce-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$rt" -m workflows.multi_anatomy.stage1_landmark_v71_study "$src" "$v51" "$v6" "$v62" "$old" "$out" reproduce)
```

The executed reproduction was a direct Python check in the pinned Stage 1 runtime before editing the actor. It verified the same parent arrays and wrote `v7_reproduction.json`. Reproduction cases contain 107,125 original measured vertices with zero drops.

### 1.3 Results

| Session | Original R2 | Robust R2 | Robust E1 | R2/E1 agreement |
|---|---:|---:|---:|---:|
| s0010 | +8.40 | +5.42 | +1.50 | +3.46 |
| s0058 | +3.33 | -3.44 | -3.44 | -3.44 |
| s0461 | +9.59 | +6.97 | +3.82 | +5.39 |
| s0878 | +17.39 | +12.49 | +8.45 | +10.47 |
| s1082 | -2.63 | -3.55 | -8.07 | -5.81 |
| s1082_recovery | +17.45 | -3.64 | -6.97 | -5.30 |
| s1336 | +33.37 | +25.98 | +16.82 | +21.40 |
| s1361 | +16.48 | +11.70 | +2.59 | +7.14 |
| s1365 | +56.54 | +42.23 | +17.24 | withheld |
| s1391 | +43.70 | +8.70 | +9.00 | +8.85 |

Values are signed observed-edge errors in mm. The V7.1 fitting median absolute error is 13.03 mm / 7.83 mm / 3.63 mm / 6.27 mm for original R2 / robust R2 / robust E1 / agreement, respectively.

On s1365 robust R2 retains 394 definite lumbar and 1,201 definite sacral vertices in its support core. Robust E1 retains zero definite lumbar and 1,226 definite sacral vertices. It excludes 428 verified sacral returns alongside 666 verified lumbar returns. The estimated R2 and E1 edges differ by 25.0 mm and the agreement arm withholds its edge. These counts include only verified labels.

**Verdict: the V7 failure reproduced exactly. Robust E1 improves the measured edge on calibration and leaves positive residual bias.**

### 1.4 Reading it

- On s1365 the old rule preferred a 2,870-point, 157.1 mm component and put the edge at +1.48 mm versus −55.06 mm. The part of that component cranial to the reference edge contains 563 verified lumbar, 192 verified Sacrum, 241 unresolved S1 and 450 unlabelled vertices. Verified lumbar contamination and the length-biased rank explain why high Sacrum recall did not protect the edge. Unlabelled vertices carry no adjudicated class.
- Robust support reduces extension bias without proving that the remaining edge is the lumbosacral transition. Agreement between model anchors can fail on a genuinely difficult scan.

### 1.5 Files

`v7_reproduction.json`, `calibration.json`, `evaluation.json` and the anchor/sequence panels.

## 2. Controlled comparisons — does repaired sequence evidence recover absolute identities?

`stage1_landmark_v71_study study` runs fitting and calibration, seals code and selection, writes label-free predictions, then joins the evaluator.

**Criterion.** On s1365, require ≥50% total lumbar joint accuracy, ≥80% conditional lumbar joint accuracy, at least four numbered levels with ≥6 correct points each and consistent evidence for the L5 start. The evaluator checks starting support with at least six verified points and at least 80% verified L5 among observed lumbar vertices numbered L5. Retain the historical V7 metrics separately.

### 2.1 Method

- Freeze the historical six fitting anatomies and use s1365 alone for calibration. Select within B2 and B4 anchor families, then among B1, B2, B3 and B4 by passing the gate, lumbar joint count, assigned accuracy, correct level points and ordered pairs, in that order. Seal model code and fitted statistics before scoring s1336 and both s1082 sessions. Fitting and calibration mixed-region audits are evaluator-only. Retrospective labels verify the frozen experiment and previously reported examples.
- Use B0 to reproduce V7 C3. B1-soft uses inverse square-root attenuation by 26 mm span. B1-whole fully restores width eligibility. B1 adds candidate-conditioned SAP subdivision while using the V7 aligner. A broad SAP can be split only if it covers two or more independently supported non-SAP positions and each proposed child has ≥12 vertices, ≥18% of its parent and a median residual within 0.36 fitted spacing. Retain the whole proposal otherwise. Children retain all original vertices and a source-region ID.
- B2 retains the historical position-template aligner, refits its fitting-only edge-relative locations for its anchor representation, and checks the old proposed start against the observed evidence. Compare R2, E1 and consensus. B3 evaluates observed relative alignment with the original Sacrum anchor and hard width weights. B4 combines the repairs. The frozen R2-anchor B4-fixed-TP comparison reruns the actual alignment from a TP choice on the same decomposition.
- Construct independent TP and SAP left/right sequences and SP. Unknown-side observations contribute through one down-weighted sequence for their part. Consolidate V7-compatible fragments and apply the V6.2 offsets in the same signed −X coordinate by subtraction. The six fitting anatomies contribute a median observed separation of **31.14 mm**. Use it as a soft spacing cue and for potential skipped intervals. Each available primary produces a candidate chain from observed proposal positions, followed by monotone alignment, matched-position refinement and a common agreement/spacing comparison. The selected primary's geometry and assignments are adopted together. Output counts may differ from five. Large plausible gaps retain alternative numbering steps. No template of absolute positions enters B3 or B4.
- Compare competing L5, L4 and L3 starts with a fitting-only distribution of the distance from measured edge to observed L5 support. Require a valid edge, two independent matching sequence cues, compatible first-position distance and a margin between starts. Preserve unresolved positions or missing intervals. Report confident alternatives as scores and conditional hypotheses. Propagate numbers to compatible observed proposals subject to unambiguous position and coverage evidence.
- Score all jointly evaluable lumbar vertices, abstentions included in the denominator. Separately score legacy absolute level, part, side, dominant-region identity, wrong levels and coverage. Relative order uses anatomically verified dominant region owners crossing different levels. Cross-sequence agreement tests matched relative IDs for different sequences with the same verified owner. Keep support counts. Evaluate all 285 historical right-target points independently of instance matching.
- Run offline interventions on the fitting/calibration data only. Substitute the reference edge with and without refitting its expected first distance. Where an observed position is near measured reference L5, supply its starting identity directly. Diagnose reference SAP decomposition, laterality and relative association with fixed numbering. Values are marginal. The intervention changing association is inactive when the numbering gate closes.
- Test isolated TP/SAP removal when another part supports the same relative position, a fragment split, small measured contamination, the archived missing band and reduced cranial sacral support. Cloud perturbations rerun both frozen semantic models. Report absolute changes and points left unnumbered, plus overlap-matched relative correspondence on retained vertices. A zero change with no original numbers is abstention.

### 2.2 Setup

```bash
study=$(sbatch --parsable --dependency="afterok:$rep" --job-name=sg-v71-study --qos=anest-dept-b \
  --cpus-per-task=4 --mem=12G --time=00:20:00 --output="$out/study-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$rt" -m workflows.multi_anatomy.stage1_landmark_v71_study "$src" "$v51" "$v6" "$v62" "$old" "$out" study)
```

Job 54307243 produced the frozen comparison. The earlier job 54307111 exited before producing calibration due to a missing evaluator import. One s1365 calibration anatomy and three retrospective sessions from two previously investigated anatomies. Report s1082 original and recovery separately. No independent confirmation cohort was accessed.

### 2.3 Results

| Arm | s1365 lumbar joint overall | s1365 among assigned | Correct calibration levels | Verified start on s1365 | Retrospective lumbar joint overall | Wrong level points (retro) |
|---|---:|---:|---:|---|---:|---:|
| B0 | 4/1,244 (0.3%) | 4/147 (2.7%) | 0/5 | False | 686/2,667 (25.7%) | 601 |
| B1 | 122/1,244 (9.8%) | 122/662 (18.4%) | 2/5 | False | 891/2,667 (33.4%) | 1,327 |
| B1-soft | 122/1,244 (9.8%) | 122/646 (18.9%) | 2/5 | False | 865/2,667 (32.4%) | 982 |
| B1-whole | 122/1,244 (9.8%) | 122/662 (18.4%) | 2/5 | False | 891/2,667 (33.4%) | 1,327 |
| B2-E1 | 385/1,244 (30.9%) | 385/443 (86.9%) | 4/5 | True | 422/2,667 (15.8%) | 102 |
| B2-R2 | 0/1,244 (0.0%) | 0/0 | 0/5 | False | 501/2,667 (18.8%) | 124 |
| B2-consensus | 0/1,244 (0.0%) | 0/0 | 0/5 | False | 471/2,667 (17.7%) | 109 |
| B3 | 0/1,244 (0.0%) | 0/0 | 0/5 | False | 0/2,667 (0.0%) | 0 |
| B4 | 0/1,244 (0.0%) | 0/0 | 0/5 | False | 0/2,667 (0.0%) | 0 |
| B4-E1 | 0/1,244 (0.0%) | 0/0 | 0/5 | False | 0/2,667 (0.0%) | 0 |
| B4-consensus | 0/1,244 (0.0%) | 0/0 | 0/5 | False | 0/2,667 (0.0%) | 0 |
| B4-fixed-TP | 0/1,244 (0.0%) | 0/0 | 0/5 | False | 0/2,667 (0.0%) | 0 |

**Calibration rank** B2-E1, B1, B4-E1, B3. The controlling failure is total lumbar accuracy. B2-E1 achieves 385/443 (86.9%) among assigned calibration points and verifies L5 with 96 supported level points, but reaches only 30.9% on the full lumbar joint mask. The historical total-joint measure in B0 remains 1,656/2,942 (56.3%) on s1365.

| Arm · retrospective | Correct level (all / assigned) | Part accuracy | Side accuracy | Correct dominant regions | All measured without complete identity |
|---|---:|---:|---:|---:|---:|
| B0 | 1,986/9,242 (21.5%) / 1,986/2,587 (76.8%) | 7,877/8,385 (93.9%) | 1,394/2,667 (52.3%) | 26/63 (41.3%) | 13,266/30,936 (42.9%) |
| B1-soft | 2,458/9,242 (26.6%) / 2,458/3,440 (71.5%) | 7,877/8,385 (93.9%) | 1,394/2,667 (52.3%) | 27/63 (42.9%) | 12,198/30,936 (39.4%) |
| B1 | 2,694/9,242 (29.1%) / 2,694/4,021 (67.0%) | 7,877/8,385 (93.9%) | 1,394/2,667 (52.3%) | 27/63 (42.9%) | 11,477/30,936 (37.1%) |
| B2-E1 | 2,738/9,242 (29.6%) / 2,738/2,840 (96.4%) | 7,877/8,385 (93.9%) | 592/2,667 (22.2%) | 21/63 (33.3%) | 14,212/30,936 (45.9%) |
| B4-E1 | 0/9,242 (0.0%) / 0/0 | 7,877/8,385 (93.9%) | 592/2,667 (22.2%) | 11/63 (17.5%) | 15,623/30,936 (50.5%) |

| Arm · retrospective | TP joint | SAP joint | SP joint | Assigned wrong level / all assigned verified lumbar |
|---|---:|---:|---:|---:|
| B0 | 507/1,304 (38.9%) | 86/395 (21.8%) | 93/968 (9.6%) | 601/2,587 (23.2%) |
| B1-soft | 507/1,304 (38.9%) | 124/395 (31.4%) | 234/968 (24.2%) | 982/3,440 (28.5%) |
| B1 | 507/1,304 (38.9%) | 150/395 (38.0%) | 234/968 (24.2%) | 1,327/4,021 (33.0%) |
| B2-E1 | 399/1,304 (30.6%) | 23/395 (5.8%) | 0/968 (0.0%) | 102/2,840 (3.6%) |
| B4-E1 | 0/1,304 (0.0%) | 0/395 (0.0%) | 0/968 (0.0%) | 0/0 |

| Target · retrospective | Arm | Correct part | Correct side | Correct level | Exact identity | Wrong identity | Unassigned |
|---|---|---:|---:|---:|---:|---:|---:|
| L4_TP_R | B0 | 112/115 | 112/115 | 100/115 | 100/115 | 0/115 | 15/115 |
| L4_TP_R | B1-soft | 112/115 | 112/115 | 100/115 | 100/115 | 0/115 | 15/115 |
| L4_TP_R | B1 | 112/115 | 112/115 | 100/115 | 100/115 | 0/115 | 15/115 |
| L4_TP_R | B2-E1 | 112/115 | 112/115 | 100/115 | 100/115 | 0/115 | 15/115 |
| L4_TP_R | B4-E1 | 112/115 | 112/115 | 0/115 | 0/115 | 0/115 | 115/115 |
| L4_SAP_R | B0 | 64/64 | 64/64 | 0/64 | 0/64 | 0/64 | 64/64 |
| L4_SAP_R | B1-soft | 64/64 | 64/64 | 38/64 | 38/64 | 0/64 | 26/64 |
| L4_SAP_R | B1 | 64/64 | 64/64 | 64/64 | 64/64 | 0/64 | 0/64 |
| L4_SAP_R | B2-E1 | 64/64 | 64/64 | 0/64 | 0/64 | 0/64 | 64/64 |
| L4_SAP_R | B4-E1 | 64/64 | 64/64 | 0/64 | 0/64 | 0/64 | 64/64 |
| L5_TP_R | B0 | 57/58 | 57/58 | 57/58 | 57/58 | 0/58 | 1/58 |
| L5_TP_R | B1-soft | 57/58 | 57/58 | 57/58 | 57/58 | 0/58 | 1/58 |
| L5_TP_R | B1 | 57/58 | 57/58 | 57/58 | 57/58 | 0/58 | 1/58 |
| L5_TP_R | B2-E1 | 57/58 | 57/58 | 57/58 | 57/58 | 0/58 | 1/58 |
| L5_TP_R | B4-E1 | 57/58 | 57/58 | 0/58 | 0/58 | 0/58 | 58/58 |
| L5_SAP_R | B0 | 48/48 | 48/48 | 0/48 | 0/48 | 0/48 | 48/48 |
| L5_SAP_R | B1-soft | 48/48 | 48/48 | 0/48 | 0/48 | 1/48 | 47/48 |
| L5_SAP_R | B1 | 48/48 | 48/48 | 0/48 | 0/48 | 48/48 | 0/48 |
| L5_SAP_R | B2-E1 | 48/48 | 48/48 | 0/48 | 0/48 | 0/48 | 48/48 |
| L5_SAP_R | B4-E1 | 48/48 | 48/48 | 0/48 | 0/48 | 0/48 | 48/48 |

| Session | V7 lumbar joint | Calibration-selected lumbar joint | Combined lumbar joint | Combined measured points with a relative position |
|---|---:|---:|---:|---:|
| s0010 | 632/1364 | 118/1364 | 313/1364 | 3960/12141 |
| s0058 | 189/861 | 347/861 | 0/861 | 2340/7665 |
| s0461 | 194/959 | 246/959 | 0/959 | 3641/12198 |
| s0878 | 464/1189 | 464/1189 | 0/1189 | 4223/14002 |
| s1082 | 2/366 | 0/366 | 0/366 | 1475/5395 |
| s1082_recovery | 120/1032 | 120/1032 | 0/1032 | 5064/14540 |
| s1336 | 564/1269 | 302/1269 | 0/1269 | 2977/11001 |
| s1361 | 324/1580 | 705/1580 | 0/1580 | 3661/11420 |
| s1365 | 4/1244 | 385/1244 | 0/1244 | 2968/9710 |
| s1391 | 67/865 | 0/865 | 0/865 | 1895/9053 |

The per-session and per-identity counts include every supported level, class and side in the evaluator. Conditional counts assess complete assigned predictions on the fixed verified reference mask.

| Session | Arm | Primary | Observed slots | Ordered distinct-owner pairs | Cross-sequence same-owner correspondence | First candidate relative to sacral edge |
|---|---|---|---:|---:|---:|---:|
| s1365 | B4 | TP_R | 9 | 453/463 (97.8%) | 27/52 (51.9%) | -43.1 mm |
| s1365 | B4-fixed-TP | TP_R | 9 | 453/463 (97.8%) | 27/52 (51.9%) | -43.1 mm |
| s1365 | B4-E1 | SAP_L | 9 | 545/557 (97.8%) | 35/67 (52.2%) | -18.0 mm |
| s1336 | B4 | SP | 10 | 384/396 (97.0%) | 28/39 (71.8%) | -85.1 mm |
| s1336 | B4-fixed-TP | TP_R | 9 | 467/479 (97.5%) | 29/40 (72.5%) | -33.9 mm |
| s1336 | B4-E1 | SP | 10 | 448/471 (95.1%) | 27/43 (62.8%) | -75.9 mm |
| s1082 | B4 | SP | 7 | 16/16 (100.0%) | 2/4 (50.0%) | -64.5 mm |
| s1082 | B4-fixed-TP | SP | 7 | 16/16 (100.0%) | 2/4 (50.0%) | -64.5 mm |
| s1082 | B4-E1 | SP | 7 | 16/16 (100.0%) | 2/4 (50.0%) | -60.0 mm |
| s1082_recovery | B4 | TP_L | 10 | 422/445 (94.8%) | 18/55 (32.7%) | -39.4 mm |
| s1082_recovery | B4-fixed-TP | TP_R | 9 | 361/384 (94.0%) | 21/52 (40.4%) | -39.4 mm |
| s1082_recovery | B4-E1 | SP | 11 | 422/445 (94.8%) | 18/55 (32.7%) | -51.8 mm |

| s1365 offline intervention on combined R2 inputs | Correct lumbar joint | Correct absolute level points |
|---|---:|---:|
| reference SAP decomposition | 0/1,244 (0.0%) | 0 |
| reference edge fixed first distance | 181/1,244 (14.5%) | 244 |
| reference edge refitted first distance | 0/1,244 (0.0%) | 0 |
| reference laterality | 0/1,244 (0.0%) | 0 |
| reference relative association fixed numbering | 0/1,244 (0.0%) | 0 |
| verified L5 start | 44/1,244 (3.5%) | 986 |

| Perturbation (retrospective) | Arm | Sessions | Previously numbered retained | Number changed / lost | Same relative position after ID alignment |
|---|---|---:|---:|---:|---:|
| fragment | B2-E1 | 3 | 4,560 | 0 / 0 | 4,560/4,560 (100.0%) |
| fragment | B4-E1 | 3 | 0 | 0 / 0 | 9,092/9,516 (95.5%) |
| incomplete cranial sacrum | B2-E1 | 3 | 4,560 | 0 / 917 | 4,021/4,560 (88.2%) |
| incomplete cranial sacrum | B4-E1 | 3 | 0 | 0 / 0 | 8,085/9,516 (85.0%) |
| minor contamination | B2-E1 | 3 | 4,560 | 0 / 62 | 4,498/4,560 (98.6%) |
| minor contamination | B4-E1 | 3 | 0 | 0 / 0 | 9,454/9,516 (99.3%) |
| missing band | B2-E1 | 3 | 3,837 | 443 / 2,186 | 1,651/3,837 (43.0%) |
| missing band | B4-E1 | 3 | 0 | 0 / 0 | 6,401/8,125 (78.8%) |
| remove SAP | B2-E1 | 3 | 4,560 | 0 / 0 | 4,560/4,560 (100.0%) |
| remove SAP | B4-E1 | 3 | 0 | 0 / 0 | 8,601/9,516 (90.4%) |
| remove TP | B2-E1 | 3 | 4,560 | 0 / 760 | 3,800/4,560 (83.3%) |
| remove TP | B4-E1 | 3 | 0 | 0 / 0 | 8,484/9,516 (89.2%) |

**Verdict: the repairs expose usable regional evidence and do not meet the lumbar-only calibration gate.**

### 2.4 Reading it

- A long region could have one predominant verified owner or several. In s1082 recovery, original R32 contained 38 L4-right-SAP references and one L5 reference, with 477 vertices lacking complete joint references. B1-soft recovers the 38 L4 points and assigns the L5 reference incorrectly. In s1336, original R29 spans 68.4 mm and covers verified L5, L4 and L3 SAP. B1 assigns the full right target patch to L4, adding 26 correct L4 points and 47 incorrect L5 points. Those references warrant testing subdivision for s1336 and retaining a whole-region option for recovery.
- Actor subdivision executes on two fitting proposals. s1361 R20 produces contrasting L5 and L4 dominant children. s0058 R33 yields one L4-dominant and two L3-dominant children, while L2 remains mixed. Neither of the large right target SAP regions was split by the frozen rule. Independent non-SAP support at multiple usable positions was insufficient. Improvements in B1 on the retrospective scans are therefore due to width eligibility. B1 increases wrong-level lumbar assignments from 601 to 1,327. The result does not justify accepting long SAP regions indiscriminately.
- The new alignment computes a variable number of positions directly from observations. Changing the primary changes actual alignment in the synthetic regression and in the matched s1336 and s1082 recovery comparisons. In s1336 B4 increases the positions from 9 to 10 and yields worse same-owner correspondence per evaluable pair than the fixed TP run. There is no consistent benefit from adaptation on these scans. Multiple slots can represent one owner or caudal anatomy. At s1365, B4-E1 yields 9 slots and its first putative lumbar position is 18 mm caudal to even the improved measured edge. The retrospective B4-E1 earliest positions are 52–76 mm caudal to the estimated edge. The most important practical issue is rejecting caudal look-alike observations and duplicate slots while retaining supported lumbar data.
- Across matched retrospective clouds, the calibration-selected B2-E1 preserves both correct right TP results and none of the right SAP results. It raises level-only correct points from 1,986 to 2,738, while lumbar joint correctness falls from 686 to 422. The robust anchor and historical aligner can work together on some measured evidence, but clinically relevant joint coverage remains limited. The combined map contains no absolute lumbar assignments in the three retrospective sessions because the first position fails transition checks.
- Under the matched missing-band replay, B2-E1 changes 443/3,837 retained prior numbers and withdraws 2,186. V7 changed 2,804/3,955. The denominators differ because the unperturbed accepted sets differ. B4-E1 starts with zero absolute numbers in those sessions. Complementary observations support synthetic gaps and retain some measured relative order under real perturbations. At present the caution of the absolute numbering step contributes materially to the reduced shifts.
- The bounded reference comparison gives 181/1,244 correct s1365 lumbar joint points by correcting the edge and retaining the robust R2 distance prior. Refitting that first-distance prior for reference edges yields zero under the frozen start checks. Supplying verified L5 directly yields 986 correct level-only points and 44 joint points. The low joint improvement with a known start identifies unresolved grouping and anatomical identity association in addition to edge placement. Before completing Phase 1, test actor-observable rejection of candidate evidence inside measured sacral support and within duplicate lumbar intervals, with measured transition confirmation and additional verified right SAP evidence.

### 2.5 Files

`calibration.json`, `predictions.json`, `actor/`, `evaluation.json` and hashes.

## 3. Measured map — can the order and limits be inspected directly?

`stage1_landmark_v71_review` extends the existing V7 WebGL viewer and exporters.

**Criterion.** Keep every original measured coordinate and index in each numerical export. Verify both viewer modes with actual Chromium WebGL and verify the complete archive.

### 3.1 Method

- Publish the frozen combined B4-family map as the default relative view. Show the distinct calibration-selected B2-family diagnostic in its own absolute color mode. The width-only layer marks newly numbered vertices attributable to opening eligibility in B1-whole. Preserve separate original and repaired region colors, observed or excluded sacral support, both anchor estimates, relative positions, sequence links and alternative numbering interpretations.
- Export all points in CSV, NPZ and colored PLY. Relative ordinal zero and absolute level zero indicate unresolved. NPZ also retains the exact comparison level arrays. The JSON identity index points to assigned measured regions, with geometry, provenance, confidence, supporting sequences, and assignment status. Viewer coordinates alone are quantized to 0.1 mm. Actor HTML physically omits evaluator-reference arrays and CT layers.
- Generate one before/after figure for each of ten sessions. Four cases have all three camera views and a separate measured support/sequence panel. Native Chromium uses V7's verified Headless Shell 131.0.6778.85 and WebGL 1.0 via ANGLE/SwiftShader.

### 3.2 Setup

```bash
sbatch --dependency="afterok:$study" --output="$out/review-%j.log" \
  hpg/jobs/stage1_landmark_v71_review.sbatch "$rt" "$src" "$v6" "$old" "$out"
```

The completed review job is 54307356. Measurements, HTML, figures and seals are in `artifacts/stage1-model-b-v7-1-20261205/`.

### 3.3 Results

**Verdict: engineering checks passed.** All 16 Python regression tests passed. Actual Chromium reported zero WebGL errors and passed all ten scene selections, clickable measured labels, comparison rendering, frame/lane filtering, rotation, zoom, and separation of actor, evaluator and blind modes. The review ZIP passed payload checksums, ZIP CRC and independent SHA-256 checks. CSV, NPZ and PLY coordinates and indices were verified against the sealed measured clouds for all 107,125 vertices.

### 3.4 Reading it

- Use the observed relative positions and unresolved status to inspect what survived the numbering gate. Absolute region lookup is a model proposal and requires external validation.
- Phase 1 completion requires stronger evidence for a valid start and rejection of caudal or duplicate proposals before absolute assignment. Phase 2 remains out of scope.

### 3.5 Files

`anatomical_spine_map_actor.html`, `anatomical_spine_map.html`, `maps/<session>/`, all panels, `viewer_test.json`, `regression.txt`, `native_webgl_review.png`, `MODEL_B_V7_1_REVIEW.zip` and its SHA-256 file.
