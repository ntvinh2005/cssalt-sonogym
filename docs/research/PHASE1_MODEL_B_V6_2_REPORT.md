# Model B V6.2 vertebral hypothesis generation

This CPU study isolates candidate generation on measured posterior ultrasound surfaces using sealed V6.1 inputs and the unchanged G2 decoder. It uses the nine permitted development anatomies, with their existing partition, acquisitions and frozen checkpoints. The medical-technical reference v1.0 digest is `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. Clinical validation remains NOT_ESTABLISHED.

## Result

The s1365-selected TP/SP-weighted candidate generator H3 improved seed placement and retrospective anonymous vertebral recovery with the G2 decoder held fixed. On calibration it matched 4/5 measured-owner medians within 5 mm versus 0/5 for H1, while both yielded 2/5 strict instance matches. The engineering gate requires 3/5 and remains unmet. On three retrospective sessions H3 reached 11/15 strict matches versus 9/15 for H1 and 12/15 for the evaluator-only reference-median intervention. H3 correctly associated 188/285 right-target vertices versus 110/285 for H1 and 228/285 for raw density with the same G2 assignment. Across all observed sides and levels, SAP ownership fell from 117/395 to 52/395. The two retrospective anatomies are previously examined development cases.

## 1. Reproduction and longitudinal offsets — where do votes disagree?

`workflows.multi_anatomy.stage1_landmark_v62_audit` reproduces the parent study, verifies its fitting prior and scores historical peak positions.

**Criterion.** Recover identical I0-S, G1 and G2 vertex assignments and the historical I0-S, G1, G2, G1-raw-density and reference-median score receipts. Evaluate one-to-one peak correspondence at 5 and 10 mm. The reference is the median of verified measured surfaces of each anonymous vertebra.

### 1.0 Quantities

| Quantity | Notation entry |
|---|---|
| H0–H4 | [V6.2 candidate-generation arms](../notation.md#model-b-v62-candidate-generation-arms) |
| Candidate location | [Observed longitudinal peak correspondence](../notation.md#observed-longitudinal-peak-correspondence) |
| Measured-instance IoU and PQ | [Observed-instance metrics](../notation.md#observed-instance-metrics) |

### 1.1 Method

- Use the verified V4 setup convention with cranial robot −X, lateral robot +Y and posterior robot +Z. Centre in measured XYZ and project through the public basis. Coordinates and offsets are in millimetres. Validate the frozen V6 and V6.1 manifests, E1/R2 weights, frame-independent measured data, and orientation seals. Apply REF-03/06, INFO-01/04/05 and MET-04/05/06.
- The historical semantic profile used the original region centroids. Frozen G2 subtracts a fixed part offset from the observed proposal position just before comparison with the seeds. Subtracting the same fitted offset in vote generation puts the votes in the existing G2 assignment coordinate system.
- Audit the original fitting prior on the six fitting anatomies. Eligible proposals have at least six reliable lumbar vertices and ≥0.85 purity. Compute each fitting anatomy's median part offset from the measured owner median. Use the median of the per-anatomy medians for the frozen estimate. Give each anatomy equal mass for region-level quartiles and report the absolute-deviation distributions around that estimate. Retain side, measured support, bilateral coverage and mixed-region strata as offline diagnostics.
- For each owner with two represented parts, compare the two part medians before and after correction. Keep all five supported instances for each fitting and calibration anatomy. Candidate counts can vary. The Hungarian rule maximizes matches within tolerance, then minimizes absolute error. Unmatched candidates near a matched reference are duplicated evidence at that tolerance. Continuous matched errors use a separate unrestricted minimum-distance assignment.

### 1.2 Setup

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
rt="$root-runtime"
src="$root/artifacts/stage1-3d-landmark-detection-20261204"
v51="$root/artifacts/stage1-model-b-v5-1-20261204"
v6="$root/artifacts/stage1-model-b-v6-20261204"
v61="$root/artifacts/stage1-model-b-v6-1-20261204"
campaign="$root/artifacts/stage1-model-b-v6-2-20261205"
out="$(mktemp -d "$root/artifacts/stage1-model-b-v6-2-replay.XXXXXX")"
cd "$campaign/checkout"
audit=$(sbatch --parsable --job-name=sg-v62-audit --qos=anest-dept-b --cpus-per-task=2 --mem=8G --time=00:08:00 \
  --output="$out/audit-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  -m workflows.multi_anatomy.stage1_landmark_v62_audit "$src" "$v51" "$v6" "$v61" "$out")
```

Job 54299890 reran historical comparisons on five sessions. The offset estimate uses s0010, s0058, s0461, s0878, s1361 and s1391. The five fitting-only E1 arrays absent from the main parent prediction seal are verified against this audit's hashes after reproducing the exact fitted G2 prior.

### 1.3 Results

I0-S, G1 and G2 reproduced their original vertex assignments on the five reported sessions. The original historical raw-density and reference-median receipts also reproduced exactly.

| Session | I0-S | G1 | G2 | G1-raw-density | G2 with reference medians |
|---|---:|---:|---:|---:|---:|
| s0010 | 4/5 | 4/5 | 4/5 | 5/5 | 5/5 |
| s1082 | 4/5 | 2/5 | 2/5 | 4/5 | 4/5 |
| s1082_recovery | 3/5 | 4/5 | 3/5 | 4/5 | 4/5 |
| s1336 | 1/5 | 2/5 | 4/5 | 2/5 | 4/5 |
| s1365 | 0/5 | 2/5 | 2/5 | 1/5 | 3/5 |

| Part | Fitting anatomies | Eligible regions | Offset (mm) | Region IQR (mm) | Region MAD (mm) | Range of anatomy medians (mm) |
|---|---:|---:|---:|---:|---:|---:|
| TP | 6 | 162 | +4.47 | -0.74 to +8.31 | 4.84 | +1.17 to +6.44 |
| SAP | 6 | 69 | -0.79 | -6.45 to +7.66 | 6.91 | -6.92 to +3.40 |
| SP | 6 | 152 | -5.15 | -13.16 to +1.28 | 6.92 | -8.59 to +0.51 |
| Other | 6 | 83 | -5.41 | -10.13 to -1.25 | 4.20 | -9.44 to -3.15 |

The common TP/SP correction is useful at cohort scale. TP is positive in all six anatomy medians and SP is negative in five. Point-region residuals still span many millimetres. SAP changes sign across anatomies and has a 6.91 mm MAD, so its common offset is a weak guide for an individual region. For example, the TP estimate is +5.65 mm for owners with verified bilateral support and +6.30 mm with one-sided or unknown support, where the latter stratum spans only two anatomies. The full audit records side, ownership purity, and measured support.

For fitting owners with both parts represented, the median TP/SP vote gap falls from 10.58 to 4.45 mm (28 owners). The gap falls from 13.02 to 3.39 mm on calibration (five owners). Fitting TP/SAP moves from 6.87 to 7.13 mm (24 owners), and fitting SP/SAP from 8.06 to 6.23 mm (25 owners).

| Session | Original candidate count | Matched at 5 mm | Matched at 10 mm | Duplicates at 10 mm | Median / max position error (mm) |
|---|---:|---:|---:|---:|---:|
| s0010 | 4 | 4/5 | 4/5 | 0 | 4.31 / 4.71 |
| s0058 | 5 | 1/5 | 1/5 | 0 | 25.94 / 108.56 |
| s0461 | 5 | 1/5 | 2/5 | 0 | 10.33 / 16.27 |
| s0878 | 6 | 0/5 | 4/5 | 0 | 6.06 / 10.33 |
| s1361 | 5 | 4/5 | 4/5 | 0 | 29.92 / 86.91 |
| s1365 | 6 | 0/5 | 2/5 | 0 | 11.57 / 16.45 |
| s1391 | 4 | 0/5 | 1/5 | 0 | 12.51 / 77.07 |

### 1.4 Reading it

- A systematic TP/SP displacement can coexist with substantial within-part spread.
- The owner median measures posterior measured support. It shifts as the observed surface changes.

### 1.5 Files

`audit.json`, `audit.sha256`, the frozen V6 ownership and V6.1 geometry receipts, and the posterior profiles in §3.

## 2. Controlled hypothesis generation — can candidate changes improve calibration?

`workflows.multi_anatomy.stage1_landmark_v62_study calibrate` locks the candidate rules, selections and calibration outcomes.

**Criterion.** Require at least 3/5 strict matches at IoU ≥0.50 and at most two counted merge clusters on s1365. Rank primary arms by strict observed PQ, relaxed instance F1, then fewer merges. Independently rank by the average TP/SAP ownership recall over supported calibration points, followed by strict observed PQ and fewer merges.

### 2.1 Method

- Freeze the V6.1 foreground at E1 non-sacral score ≥0.55, 4 mm semantic connectivity, at least six vertices per proposal and maximum proposal longitudinal span 14 mm. Preserve the full fitting geometry prior, pair affinity, 19 mm search radius, −0.80 pair veto, 0.08 assignment margin and minimum instance size of 48. Preserve all 15 retrospective reference instances, including the 15-vertex s1082 original instance.
- H0 uses the *historical* G1 raw-density histogram on the historical proposal-centred grid. The H0-full-range diagnostic extends that grid in 2 mm multiples to cover the entire eligible foreground plus four smoothing scales. The sealed G1 and G2 profile settings coincide, so H0 uses the historical density generator settings with the G2 assignment. H1 uses the original semantic profile and exactly reproduces G2. H2 changes only the profile's vote locations and keeps the original shape and weights. Preserve 2 mm bins, 5 mm smoothing, 0.10 prominence relative to the trace maximum and 12 mm minimum peak separation.
- H3 corrects vote positions and weights TP/SP/SAP/Other by 1.0/0.55/0.12/0. The separate H3-TP-SP arm has zero SAP weight. Base support uses pooled confidence, capped square-root point support, observed extent and parent-component normalization. Add between-anatomy offset uncertainty in quadrature to the kernel after capping it at 3 mm. These are fixed engineering settings and no candidate search grid was run.
- H4 starts from full-range density. Require nearby corrected TP/SP votes within 8 mm with ≥8 vertices and confidence ≥0.60. Require two distinct parents or one parent with ≥16 vertices and confidence ≥0.80. Each parent contributes its best vote. Refine using the weighted median of those votes and the density anchor with weight 0.65, cap movement at 6 mm, and retain the stronger candidate when refinement violates the 12 mm separation. Record unresolved hypotheses. The same G2 law evaluates all accepted peaks. SAP remains available during G2 region assignment.
- Fit and calibration output records precede retrospective prediction. Candidate algorithms operate on public measured coordinates and frozen probabilities. Fitting-side results share semantic-training dependencies. The retrospective cohort is a diagnostic comparison of two previously examined anatomies.

### 2.2 Setup

```bash
cal=$(sbatch --parsable --dependency="afterok:$audit" --job-name=sg-v62-cal --qos=anest-dept-b --cpus-per-task=4 --mem=10G --time=00:12:00 \
  --output="$out/calibration-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  -m workflows.multi_anatomy.stage1_landmark_v62_study "$src" "$v51" "$v6" "$v61" "$out" calibrate)
```

Job 54299989 evaluates the six fitting anatomies, selects using s1365 and seals the preserved G2 parameters and measured data dependencies. H0-full-range and H3-TP-SP are diagnostic arms.

### 2.3 Results

| Arm | Peaks | 5 mm / 10 mm matches | Median position error (mm) | Strict matches | Strict PQ | Relaxed F1 | Merge clusters | TP / SAP ownership |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 | 2 | 0/5 / 2/5 | 6.56 | 1/5 | 0.158 | 0.571 | 0 | 148/417 / 3/180 |
| H0-full-range | 2 | 0/5 / 2/5 | 6.56 | 1/5 | 0.158 | 0.571 | 0 | 148/417 / 3/180 |
| H1 | 6 | 0/5 / 2/5 | 11.57 | 2/5 | 0.230 | 1.000 | 1 | 148/417 / 3/180 |
| H2 | 5 | 4/5 / 4/5 | 3.79 | 2/5 | 0.265 | 0.889 | 1 | 148/417 / 3/180 |
| H3 | 5 | 4/5 / 4/5 | 2.57 | 2/5 | 0.268 | 0.889 | 1 | 148/417 / 3/180 |
| H3-TP-SP | 5 | 4/5 / 4/5 | 2.57 | 2/5 | 0.268 | 0.889 | 1 | 148/417 / 3/180 |
| H4 | 2 | 1/5 / 2/5 | 6.13 | 1/5 | 0.158 | 0.571 | 0 | 148/417 / 3/180 |

On the six fitting anatomies (30 reference instances), H0/H1/H2/H3/H4 recover 14/10/12/17/15 peaks within 5 mm, and 23/16/21/21/23 within 10 mm. Strict instance matches are 23/18/21/20/23. These fitting-side diagnostics reuse anatomical dependencies from the semantic model.

Both rankings put H3 first, followed by H2, H1, H0 and H4. The supported TP/SAP ownership totals tie for every arm, so strict PQ breaks the task-oriented tie. H3 is the frozen retrospective candidate. It improves candidate localization from 0/5 to 4/5 at 5 mm and observed PQ from 0.230 to 0.268, while strict instance recovery stays at 2/5. Every arm fails the calibration gate. H3-TP-SP ties H3 on calibration. H4 keeps two of the raw-density candidates and supplies no TP/SAP ownership gain. On calibration, H1 joins all 174 assigned closest adjacent-owner pairs incorrectly. H3 joins all 172 assigned pairs incorrectly. The remaining 148 of 320 pairs are unresolved under H3. The reference-median intervention separates 19 pairs and reaches 3/5 strict matches with zero counted merge clusters on that same anatomy.

### 2.4 Reading it

- Right-side specific operating-point selection remains under-supported. Use the broader calibration TP/SAP denominator for the task-oriented diagnostic ranking.
- Passing this engineering gate would still require independent confirmation and separate validation of anatomical ordering.

### 2.5 Files

`protocol.json`, `calibration.json` and its digest.

## 3. Retrospective performance — how much of the Oracle gain is recoverable?

`stage1_landmark_v62_study infer` seals actor outputs. `score` joins the unchanged ownership masks and computes the same-arm Oracle and diagnostics.

**Criterion.** Assess strict instance matching, measured TP/SAP ownership and adjacent separation together. Report all attempted known pairs, assignments and abstentions. Use the same Hungarian matching and reference denominator as V6.1.

### 3.1 Method

- Preserve the historical I0-S and G1-raw-density comparators. Report H0–H4 and diagnostic ablations against H1 on exactly the same measurements. The Oracle substitutes known measured-owner longitudinal medians into unchanged G2. Keep it in evaluator output only.
- For closest adjacent pairs, retain the V6 selection of up to 80 directed point pairs per adjacent level per session. For wrongly joined pairs inspect shared proposal membership. For different proposals distinguish missing distinct matched peaks within 10 mm, two nearby peaks with both intended assignments admissible under G2, and nearby peaks rejected by the G2 search/veto. These are deterministic, offline error categories. Admissibility alone does not establish that a different greedy order would recover the intended assignments.
- Group known TP/SAP points by observed level and both annotated sides and report correct, wrong/unmatched and unassigned outcomes. Proposal-level values count the subset of verified measured points inside each actor proposal. A correct point lies in the anonymous predicted group matched to its measured owner at IoU ≥0.50.
- Recompute E1 on all perturbed clouds, repropose regions, regenerate candidates and rerun G2 for H1 and the calibration-selected primary arm. Re-express coordinates and public orientation together for rigid-transform tests. Align the reported candidate positions to the original measured cloud coordinate for stability evaluation. Report missing and false extra candidates relative to the unchanged actor output separately from grouping stability.
- Extend the V6.1 viewer with hypothesis inspection, raw, original and corrected profiles, TP/SAP/SP vote locations and accepted/rejected candidates. Offline mode alone draws measured-owner medians. The raw measured geometry, semantic colors and region proposals retain their original meanings.

### 3.2 Setup

```bash
inf=$(sbatch --parsable --dependency="afterok:$cal" --job-name=sg-v62-infer --qos=anest-dept-b --cpus-per-task=4 --mem=12G --time=00:12:00 \
  --output="$out/inference-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  -m workflows.multi_anatomy.stage1_landmark_v62_study "$src" "$v51" "$v6" "$v61" "$out" infer)
sc=$(sbatch --parsable --dependency="afterok:$inf" --job-name=sg-v62-score --qos=anest-dept-b --cpus-per-task=4 --mem=12G --time=00:12:00 \
  --output="$out/score-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  -m workflows.multi_anatomy.stage1_landmark_v62_study "$src" "$v51" "$v6" "$v61" "$out" score)
sbatch --dependency="afterok:$sc" --output="$out/review-%j.log" hpg/jobs/stage1_landmark_v62_review.sbatch "$rt" "$src" "$v6" "$v61" "$out"
```

Jobs 54299990, 54299991 and 54300110 run actor inference, scoring and review. s1082 original and recovery remain separate sessions and share their anatomy weight in aggregate scores.

### 3.3 Results

| Arm | Peaks | Matched at 5 mm (P / R) | Matched at 10 mm (P / R) | Missing / duplicate / spurious at 10 mm | Median / max error (mm) |
|---|---:|---:|---:|---:|---:|
| H0 | 11 | 5/15 (45% / 33%) | 9/15 (82% / 60%) | 6 / 0 / 2 | 9.05 / 55.06 |
| H1 | 16 | 8/15 (50% / 53%) | 10/15 (62% / 67%) | 5 / 0 / 6 | 16.55 / 65.06 |
| H2 | 16 | 7/15 (44% / 47%) | 11/15 (69% / 73%) | 4 / 0 / 5 | 4.23 / 65.91 |
| H3 | 15 | 9/15 (60% / 60%) | 11/15 (73% / 73%) | 4 / 0 / 4 | 3.31 / 67.91 |
| H4 | 10 | 6/15 (60% / 40%) | 9/15 (90% / 60%) | 6 / 0 / 1 | 3.55 / 12.26 |
| H0-full-range | 11 | 5/15 (45% / 33%) | 9/15 (82% / 60%) | 6 / 0 / 2 | 9.05 / 55.06 |
| H3-TP-SP | 15 | 10/15 (67% / 67%) | 11/15 (73% / 73%) | 4 / 0 / 4 | 3.10 / 67.91 |
| Oracle | 15 | 15/15 (100% / 100%) | 15/15 (100% / 100%) | 0 / 0 / 0 | 0.00 / 0.00 |

| Arm | Relaxed / strict matches | Strict precision / recall / F1 | Strict PQ | Matched IoU | Right-target ownership |
|---|---:|---:|---:|---:|---:|
| H0 | 10/15 / 9/15 | 0.938 / 0.550 / 0.675 | 0.454 | 0.665 | 228/285 |
| H1 | 11/15 / 9/15 | 0.690 / 0.650 / 0.658 | 0.420 | 0.646 | 110/285 |
| H2 | 11/15 / 9/15 | 0.646 / 0.650 / 0.641 | 0.400 | 0.631 | 188/285 |
| H3 | 11/15 / 11/15 | 0.838 / 0.750 / 0.789 | 0.495 | 0.628 | 188/285 |
| H4 | 9/15 / 8/15 | 0.875 / 0.500 / 0.619 | 0.420 | 0.673 | 228/285 |
| H0-full-range | 10/15 / 9/15 | 0.938 / 0.550 / 0.675 | 0.454 | 0.665 | 228/285 |
| H3-TP-SP | 11/15 / 11/15 | 0.838 / 0.750 / 0.789 | 0.495 | 0.628 | 188/285 |
| Oracle | 14/15 / 12/15 | 0.844 / 0.800 / 0.821 | 0.547 | 0.665 | 214/285 |

Precision, recall, F1, PQ and matched IoU above are anatomy-macro. I0-S reproduces 8/15 strict matches and 156/285 right-target vertices. Historical G1-raw-density reproduces 10/15 and 250/285. These are separate assignment methods.

| Arm | Adjacent pairs joined / assigned / available | Separated | Unresolved | Disconnected same-owner pairs linked | Lumbar assigned / reliable | Sacral / unlabelled / S1 assigned | Mean session ARI |
|---|---:|---:|---:|---:|---:|---:|---:|
| H0 | 326 / 408 / 960 | 82 | 552 | 707904/1997614 | 5846/9242 | 92 / 3666 / 88 | 0.520 |
| H1 | 460 / 462 / 960 | 2 | 498 | 724787/1997614 | 5965/9242 | 181 / 3904 / 89 | 0.430 |
| H2 | 418 / 421 / 960 | 3 | 539 | 622573/1997614 | 5705/9242 | 182 / 3699 / 89 | 0.424 |
| H3 | 401 / 406 / 960 | 5 | 554 | 782935/1997614 | 6152/9242 | 121 / 3686 / 89 | 0.467 |
| H4 | 376 / 458 / 960 | 82 | 502 | 616542/1997614 | 5461/9242 | 100 / 3491 / 89 | 0.476 |
| H0-full-range | 326 / 408 / 960 | 82 | 552 | 707904/1997614 | 5846/9242 | 92 / 3666 / 88 | 0.520 |
| H3-TP-SP | 401 / 406 / 960 | 5 | 554 | 782935/1997614 | 6152/9242 | 121 / 3686 / 89 | 0.467 |
| Oracle | 467 / 600 / 960 | 133 | 360 | 766086/1997614 | 6558/9242 | 47 / 3618 / 51 | 0.543 |

### H3 by session

| Session | Strict matches | Peak matches at 5 / 10 mm | Count error | Merged / split / unresolved clusters | Right-target correct |
|---|---:|---:|---:|---:|---:|
| s0010 | 4/5 | 4/5 / 4/5 | -1 | 0 / 0 / 0 | 128/320 |
| s1365 | 2/5 | 4/5 / 4/5 | +0 | 1 / 0 / 1 | 0/5 |
| s1336 | 4/5 | 3/5 / 4/5 | +0 | 1 / 0 / 0 | 176/231 |
| s1082 | 2/5 | 1/5 / 2/5 | -1 | 1 / 1 / 1 | 0/0 |
| s1082_recovery | 5/5 | 5/5 / 5/5 | +1 | 0 / 0 / 1 | 12/54 |

| Group | H1 correct | H0 correct | H3 correct | H3 wrong / unmatched owner | H3 unassigned |
|---|---:|---:|---:|---:|---:|
| L4_TP_R | 14/115 | 114/115 | 112/115 | 0 | 3 |
| L4_SAP_R | 26/64 | 44/64 | 6/64 | 0 | 58 |
| L5_TP_R | 56/58 | 56/58 | 56/58 | 0 | 2 |
| L5_SAP_R | 14/48 | 14/48 | 14/48 | 32 | 2 |
| All supported TP | 858/1304 | 1069/1304 | 1089/1304 | 9 | 206 |
| All supported SAP | 117/395 | 144/395 | 52/395 | 112 | 231 |

Detailed per-part, side and level outcomes and proposal outcomes on all ten sessions are archived in `evaluation.json`. Assignment to an unmatched predicted group counts as incorrect or unmatched ownership.

| Arm | Same mixed proposal | Distinct proposals without distinct nearby peaks | Both nearby peaks admissible | Distinct nearby peaks with search/veto exclusion |
|---|---:|---:|---:|---:|
| H1 | 273 | 79 | 37 | 71 |
| H3 | 219 | 98 | 13 | 71 |
| Oracle | 296 | 0 | 17 | 154 |

### Robustness of the selected candidate generator and H1

Peak retention uses a 10 mm one-to-one match against unperturbed predictions within the same coordinate frame. Stability PQ compares perturbed and original groups on retained vertices. Perturbation strict totals use the retained ownership references.

| Perturbation | H1 peak retention / extra | H3 peak retention / extra | H1 stability PQ | H3 stability PQ | Strict matches H1 / H3 |
|---|---:|---:|---:|---:|---:|
| SP_evidence_removed | 14/16 / 1 | 13/15 / 1 | 0.801 | 0.841 | 10 / 11 |
| lane_dropout | 15/16 / 2 | 15/15 / 3 | 0.711 | 0.835 | 10 / 13 |
| missing_band | 14/16 / 3 | 13/15 / 4 | 0.726 | 0.773 | 8 / 10 |
| random_dropout | 11/16 / 2 | 14/15 / 0 | 0.590 | 0.753 | 5 / 11 |
| reduced_density | 12/16 / 3 | 13/15 / 2 | 0.551 | 0.618 | 3 / 10 |
| rotation | 16/16 / 0 | 15/15 / 0 | 1.000 | 1.000 | 9 / 11 |
| translation | 16/16 / 0 | 15/15 / 0 | 1.000 | 1.000 | 9 / 11 |
| unilateral | 11/16 / 6 | 11/15 / 5 | 0.668 | 0.766 | 9 / 10 |

### 3.4 Reading it

- Raw density and anatomical votes optimize different outcomes. With G2 fixed, H0 ties H1 on strict retrospective matches (9/15) and yields higher observed PQ (0.454 versus 0.420) and right-target ownership (228/285 versus 110/285), but lower calibration strict recovery (1/5 versus 2/5). The full-range density diagnostic reproduces the same retrospective grouping metrics. The historical raw-density G1 assignment remains stronger for right-target ownership at 250/285. H4 increases precision of the candidate list at 10 mm by rejecting one of 11 seeds, and ends with 8/15 strict matches and 228/285 right-target vertices. This confirmation/refinement setting does not outperform density or H3 for strict recovery.
- H2 reduces unrestricted median seed error from 16.55 to 4.23 mm retrospectively and raises 10 mm seed recall from 10/15 to 11/15. It loses one 5 mm match and leaves strict recovery at 9/15. H3 reaches 9/15 peak matches within 5 mm and recovers two additional strict instances over H2. Removing the residual SAP vote yields the same grouping scores and one additional 5 mm peak match. That diagnostic does not change the frozen H3 selection. H3 recovers two-thirds of the retrospective strict-match gain between H1 and the reference-median intervention (two of three matches), and zero of the one-match calibration gain. Both improvements in strict recovery are in s1082 recovery. The narrower s1082 original still has only 2/5 peaks within 10 mm and 2/5 strict matches.
- H3 lowers wrongly joined close pairs from 460 to 401 but leaves 56 additional pairs unresolved. It correctly separates five of 960 versus two for H1. Among assigned pairs, 98.8% remain joined incorrectly versus 99.6% for H1. H3 increases disconnected same-owner linkage from 36.3% to 39.2% while SAP ownership falls and L4 right SAP declines from 26/64 to 6/64. Of the 401 incorrect joins, 219 are inside a single mixed proposal. Among the other 182, 98 lack distinct nearby peaks, 13 have both target hypotheses admissible, and 71 meet the peak proximity criterion but fail the assignment search or veto. This separates peak limitations and proposal mixing from decoder compatibility without attributing the latter to greedy order alone. With reference medians 467 joins remain, including 296 inside mixed proposals and 154 with search or veto exclusions.
- H3 preserves all original peaks and grouping under the tested translations and consistently rotated coordinates. It retains more peaks and more of the original grouping than H1 under 35% point dropout and voxel thinning. Removing a lateral half still produces five extra H3 peaks across the three sessions. Perturbation tests reuse the same anatomy and may remove difficult reference vertices.
- The smallest follow-up is a fitting/calibration-only measurement of split feasibility for SAP proposals, with H3 seeds, foreground and G2 held fixed. First use a paired evaluator split of mixed SAP proposals to measure the attainable change in adjacent separation and supported SAP ownership. Then test one actor-observable gap or semantic-boundary split only if that intervention improves both diagnostics. Numbering, laterality, landmark localization and Phase 2 remain outside this evidence.

### 3.5 Files

All five Slurm jobs completed on `anest-dept` with CPU allocations of at most four concurrent cores. Active job times were 17, 20, 58, 22 and 37 seconds. The CPU runtime used Python 3.10.22, NumPy 1.26.4, SciPy 1.15.3, scikit-learn 1.5.2, Torch 2.5.1 and Matplotlib 3.10.9. Nine regressions passed. The five-scene viewer passed simulated DOM/WebGL interaction checks with actual embedded session data sampled for the test. Native browser/WebGL rendering remains unverified. Static plots are included for all five scenes.

`prediction_seal.json`, `actor/*.npz`, `actor/*_hypotheses.json`, `evaluation.json`, `vertebral_hypotheses.html`, `*_hypotheses.png`, `*_instances.png`, `regression.txt`, `viewer_test.json` and `slurm_accounting.psv`.
