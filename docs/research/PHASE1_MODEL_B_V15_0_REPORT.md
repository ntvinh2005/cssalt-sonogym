# V15.0 direct lumbosacral transition recognition

Phase A audits 44 exposed simulator ultrasound archives for evidence of the posterior L5–S1 region. Phase B uses independent reference geometry to verify existing numbering candidates without fitting a detector.

## Result

**The archive contains plausible L5–S1 views. The ideal spatial reference favors the nearly correct s1391 candidate, but conservative verification retains A1 because that candidate loses slightly more than the allowed measured support.**

| Step | Criterion | Result | Decision |
|---|---|---|---|
| Ultrasound observability | Registered in-view geometry and plausible appearances across anatomies | 43/44 anatomies have geometry within the sampled plane tolerance and paired echo support in at least one frame. Six of eight specifically reviewed primary examples are plausible. | Suitable for further review of spatial evidence. The distinction from ordinary lumbar gaps remains provisional. |
| Numbering value | Positive improvement with preserved measured support and labels under localization error | O1 kept all 44 maps. At +10 and +15 mm cranial error, O2 selected a damaging shift on s0344. | The tested integration fails the advancement criterion. |

## 1. Archive and visibility — Is the transition represented in existing B-mode?

`workflows/multi_anatomy/stage1_landmark_v150.py` verifies the public snapshots, registered evaluator reference, and archived Model A returns.

**Criterion.** Assess geometry, in-view coverage, unobstructed first bony surfaces, and plausible B-mode evidence separately. A visually plausible example requires both relevant echoes in the original image with correspondence to the reference overlay. No clinical visibility criterion applies.

### 1.1 Method

- The reference region lies between the posterior caudal cortical margin of the L5 lamina and the opposing cranial posterior cortex of the S1 mask. The simulator grid contains separate whole-bone labels 27 for L5, 26 for S1, and 25 for Sacrum. Native CT-derived subtype 3 locates the L5 lamina in the processed L5 mask. Quality checks use the laminar code on the posterior envelope or one voxel inward. S1 has whole-bone ownership and no qualified local lamina annotation.
- Use native parasagittal slices 4.5–18 mm lateral to the L5 mask's median lateral coordinate. Seek a posterior S1 surface caudal to one of the three most caudal laminar envelope samples in that slice. Require at least 3 mm longitudinal separation, at most 12 mm depth separation, at most 18 mm separation in 3D, an open non-bone interval, and continuing support in at least three neighboring slices. Inspect L4–L5 and other neighboring lumbar pairs with the same construction on their own masks.
- Take the region formed by the short segments between opposing cortical edges. The typical region position summarizes these segments. The reference uncertainty uses the 90th percentile coordinate extent of their endpoints with a 1.5 mm minimum. It describes the spread of the geometry proxy. It carries no estimate of detector uncertainty. The reference is independent of the A1 measured Sacrum edge. It describes a posterior interlaminar region and has no connection to a label for the intervertebral disc.
- Verify every original snapshot hash, monotonically ordered acquisition identity, accepted station, lane, calibrated pose, pixel scale and native-to-robot transform. Archived measurements use 200 × 150 pixels at 0.5 mm with calibrated probe width and depth axes. Home is excluded. Require an intersection inside the pixel limits for exact coverage. Also count the plane passing within 0.75 mm of the region inside those limits to reflect the 1.5 mm reference grid.
- Measure first-hit rays near both edge points using the archived evaluator ray arrays. The L5 side must carry the lamina code. Each side needs at least two rays within 6 mm of its reference margin. Paired Model A support additionally requires a measured Model A echo return within 3 mm of those first-hit locations. A first-hit ray is a model of visibility before interpreting B-mode. Model A detects candidate bone echoes and supplies no L5–S1 identity.
- Select the strongest paired-support example per anatomy with a fixed rank over echo counts and distance to the plane. The seven diagnostic and control reviews include similar lumbar gaps, predominantly sacral and isolated lumbar echoes, weak returns, and qualified but ambiguous views. Preserve two neighboring stations in either direction when the same-lane frames exist. Review the strongest selected images alongside their overlays and use s1029 as the uncovered example. Visual status is a provisional image review rather than an independent expert annotation.

The long sacral echo followed by a laminar echo is a plausible anatomical cue based on the phantom, volunteer and anatomical-slice study by Karmakar et al. The archived simulator assessment uses its own measured frames. [Primary anatomical imaging study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3474051/)

### 1.2 Setup

| Item | Value |
|---|---|
| Base Git revision | `aaf4b5e58d3ca3f95e826a746c81ae258ae21eb6` |
| Archived source | `artifacts/stage1-model-b-v14-3-v14-4-20261208/replay_inventory.json` and its frozen V13.4-B cohort list |
| CPU jobs | Inventory `54780176` and resume `54780447`, each under the `anest-dept` four-CPU budget |
| Raw and evaluator data | Existing Model A `A_raw.npz`, synchronized public ultrasound and poses, processed level masks, CT subtype volumes, archived registration and evaluator first-hit rays |
| Exposed scope | 28 D28, four calibration and 12 retrospective anatomies |
| Frames | 40,260 attempted stations, 37,405 valid synchronized raster frames, 2,855 unsuccessful attempts |
| Reference grid | 1.5 mm processed RAS grid. Physical projection uses the archived pose registration. |

```bash
repo=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
out=$repo/artifacts/stage1-model-b-v15-0-20261209
runtime=${repo}-runtime
mkdir -p "$out"
sbatch --output="$out/inventory-%j.log" experiments/multi_anatomy/stage1_model_b_v15_0/inventory.sbatch "$runtime" "$repo/artifacts" "$out" 0 1 2 3
cp experiments/multi_anatomy/stage1_model_b_v15_0/visual_review.json "$out/visual_review.json"
# After the job completes
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m experiments.multi_anatomy.stage1_model_b_v15_0.review "$out" sheet
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m experiments.multi_anatomy.stage1_model_b_v15_0.review "$out" isolated
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m experiments.multi_anatomy.stage1_model_b_v15_0.review "$out" details
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m experiments.multi_anatomy.stage1_model_b_v15_0.review "$out" figure
```

The two V8.1 cases have legacy CT crops without the later per-image subtype receipt. Their archived processed labels and registered CT crop affines were verified and the current subtype input digests recorded. The affected shards resumed without recomputing completed cases.

### 1.3 Results

| Observation criterion | Anatomies with at least one | Frame count |
|---|---:|---:|
| Anatomically derived posterior region on reference masks | 44/44 | 9–20 opposing slice pairs per anatomy |
| Exact plane intersects the region | 43/44 | 2,480/37,405 (6.6%) |
| Exact intersection lies within image bounds | 43/44 | 1,074/37,405 (2.9%) |
| Region lies within 0.75 mm of the plane and in view | 43/44 | 4,184/37,405 (11.2%) |
| Paired first-hit rays | 43/44 | 3,226/37,405 (8.6%) |
| Paired first-hit rays and archived Model A echo support | 43/44 | 3,022/37,405 (8.1%) |

Plane normals range from 0.003° to 41.48° from the anatomical lateral axis, with a median of 6.09°. The 0–15°, 15–30° and 30–45° bins contain 33,313, 3,904 and 188 frames. They contain 2,895, 127 and zero paired echo examples. The strongest reviewed cases use near-sagittal or modestly oblique views. The sampling imbalance prevents an angle-effect conclusion. No substantially transverse view occurred in this archive.

| Anatomy | Valid frames | Exact in-view | Within plane tolerance | Paired Model A | Reviewed main image |
|---|---:|---:|---:|---:|---|
| s1391 | 542 | 19 | 60 | 50 | 420, plausible |
| s1123 | 846 | 79 | 227 | 73 | 295, ambiguous at depth |
| s1372 | 819 | 28 | 74 | 67 | 483, plausible |
| s1233 | 858 | 13 | 32 | 10 | 546, plausible |
| s0703 | 902 | 11 | 94 | 74 | 739, plausible |
| s1267 | 906 | 21 | 84 | 67 | 460, plausible |
| s1373 | 727 | 14 | 86 | 56 | 330, plausible |
| s1029 | 461 | 0 | 0 | 0 | 459, outside transition |

The eight primary images include six plausible, one ambiguous and one outside the transition. Among the additional contrasts, s1391 frame 353 is geometrically eligible with insufficient S1-side evidence and frame 401 is a clear lumbar-gap comparator. Numerical coverage for the remaining 36 anatomies reflects geometry and echo support. Their visual status remains unreviewed.

![Top row original ultrasound and bottom row evaluator overlays for a candidate, a lumbar-gap comparator and a weak deep view](assets/v15_0_ultrasound_examples.png)

**Verdict.** Posterior interfaces suitable for a recognition study are present in the archive. An exact laminated junction contour, segmentation of the interlaminar space, and expert annotation of anatomical variants are unavailable. Every processed case contains both level masks. The spatial reference is an anatomically grounded proxy rather than a validated landmark target.

### 1.4 Reading it

- The selected s1391 sweep, frames 418–422, contains a longer descending sacral pattern and a distinct adjacent echo. The three consecutive lumbar arcs in frame 401 show why a gap alone is insufficient.
- At s1267 frame 460, two similarly shaped gaps coexist in one image. The proximal bone context and continuity over the sweep provide plausible disambiguation cues. Individual-frame versus short-sequence recognition accuracy was not measured.
- s1123 frame 295 is close to the image depth boundary. A strong superficial band obscures the prominence of the weak deep echoes. Paired geometric-and-Model-A evidence alone overstates visual clarity here.
- Archived raster views support further image review. A dedicated acquisition geometry would be relevant for uncovered or weak cases such as s1029 and s1123, and to test additional imaging planes under matched conditions. The archive does not establish the need for a new trajectory across the whole cohort.

### 1.5 Files

The review starts at `review/index.html` in the package. `review/isolated_echoes.png` and its JSON receipt provide provisional subtype-dominant non-transition comparators for TP, SAP and SP. The per-frame evaluator receipts separate the exact intersection, finite image coverage, proxy tolerance, first hit and echo support. Each reference overlay and 3D field-of-view panel provides a link to the corresponding clean original B-mode. `observability_summary.json` and the [per-anatomy table](PHASE1_MODEL_B_V15_0_PER_ANATOMY.csv) carry the full cohort counts.

## 2. Diagnostic oracle — Does the independent region improve absolute numbering?

`workflows/multi_anatomy/stage1_landmark_v150_oracle.py` verifies the archived candidate inventory using the reference region and scores already completed maps on the frozen qualification masks.

**Criterion.** A useful landmark improves numbering on the original grouped benchmark, stays within the 1% correct-label damage guard, and retains a benefit under controlled localization error. Historical cohorts inform diagnosis after the method and fitting rules are fixed.

### 2.1 Method

| Arm | Information and output |
|---|---|
| O0 | Exact archived A1. |
| O1 ideal | Geometry-derived region position and extents supplied where anatomically defined. |
| O1 acquisition-compatible | O1 only on the six visually plausible reviewed cases. All other cases retain A1. |
| O2 | Same as O1 ideal, with controlled signed displacement of 2, 5, 10 or 15 mm along one axis at a time. |
| O3 | Best existing completed candidate selected offline by exact evaluator counts. |

Fit TP, SAP and SP offsets to the region in the original D28 fitting partitions. Each family contributes one median from each qualifying parent anatomy. A cluster needs at least six qualified L5 points and at least 80% L5 ownership to contribute. Require at least four independent fitting anatomies per family. The held case, calibration and retrospective scoring labels do not enter the corresponding fit. The region enters the verification rule as a 3D location and extent. The rule receives neither reference cluster labels nor a correct candidate index.

Compare only existing A1 candidates whose relative groups and measured support are sufficiently comparable to A1. Reuse V14.3 shared evidence criteria, with 75% same-group agreement, 80% dominant shift, two shared supported groups, 60% shared reliable support and at most 25% omitted baseline reliability. Hypotheses lacking comparable L5 evidence in two families retain the baseline. Within each common family, weight absolute longitudinal, lateral-distance and posterior-depth residuals by reliability. Standardize by the quadrature of the region extent and the fitting-side robust dispersion, with floors of 3, 5 and 4 mm respectively. Longitudinal mismatch receives full weight. Lateral and posterior residuals receive one quarter each. Require at least 0.5 units of average improvement and a mean residual cost of at most 2.5. These fixed engineering cutoffs are not probabilities or clinical tolerances.

Use the original candidate grouping, Sacrum anchor provenance and cached cautiously propagated labels. The direction perturbations are aligned with cranial, lateral and posterior components in the verified simulator coordinates. No candidate is added and no level is assigned when the existing hypothesis lacks L5 support. If the absolute comparison lacks evidence, emit the original A1 map.

### 2.2 Setup

| Item | Value |
|---|---|
| Inputs | V14.2 archived B0/A1 actor and evaluator seals, V13.9 J-Long/G0 arrays, original V13.4-B folds |
| Cohorts | D28 in four outer folds, 21 fit and seven held per fold. All 28 development cases fit the historical offsets. |
| Controls | Exact O0, measured R2/G0 preservation, O3 whole-candidate ceiling, frozen cluster majority ceiling |
| Uncertainty | 10,000 paired anatomy-bootstrap draws with seed 1500 |
| Policy freeze | Four development fit and selection receipts sealed before calibration and retrospective scoring |
| CPU run | `54780844`, exit `0:0`, elapsed 1m03s. The previous attempt `54780704` stopped on JSON cluster IDs being strings in the cached completed label map. |

```bash
sbatch --output="$out/oracle-%j.log" experiments/multi_anatomy/stage1_model_b_v15_0/oracle.sbatch "$runtime" "$repo/artifacts" "$out"
# After the job completes
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m experiments.multi_anatomy.stage1_model_b_v15_0.export "$out"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py'
python3 -m experiments.multi_anatomy.stage1_model_b_v15_0.package "$out"
```

### 2.3 Results

O1 ideal and O1 acquisition-compatible accepted **0/44 replacements**. Each retained the exact archived A1 map. The paired anatomy-bootstrap difference on every cohort is 0.00 percentage points, 95% interval [0.00, 0.00]. The degenerate interval reflects identical maps.

| Cohort | O0 and both O1 arms correct | O3 completed ceiling | Perfect cluster ceiling | Assigned-only accuracy | Assignment coverage |
|---|---:|---:|---:|---:|---:|
| D28 | 30,353/34,023 (89.21%) | 31,937 | 33,509 | 30,353/32,568 (93.20%) | 32,568/34,023 (95.72%) |
| Calibration | 5,928/6,268 (94.58%) | 5,930 | 6,097 | 5,928/5,981 (99.11%) | 5,981/6,268 (95.42%) |
| Retrospective | 11,609/14,083 (82.43%) | 12,264 | 13,428 | 11,609/12,990 (89.37%) | 12,990/14,083 (92.24%) |

| Cohort | Correct part and level | Correct L5 starts | Systematic shifts | Strict / at 75% numbered | R2/G0 correct labels damaged |
|---|---:|---:|---:|---:|---:|
| D28 | 30,106/34,023 | 25/28 | 1/28 | 468/526 · 455/526 | 904/28,358 (3.19%) |
| Calibration | 5,893/6,268 | 4/4 | 0/4 | 80/84 · 76/84 | 188/6,014 (3.13%) |
| Retrospective | 11,460/14,083 | 11/12 | 0/12 | 189/239 · 182/239 | 432/11,633 (3.71%) |

O1 gains and damages zero labels relative to A1. Relative to R2/G0, it preserves 27,454, 5,826 and 11,201 correct labels and gains 2,899, 102 and 408 across D28, calibration and retrospective respectively. The existing 1% guard against R2/G0 still fails. D28 and calibration retain the engineering pass of A1. Retrospective assigned-only accuracy remains below 90%.

| Anatomy | O0 and both O1 arms | O3 | Perfect | Spatial gain for O3 versus A1 | Measured reason for keeping A1 |
|---|---:|---:|---:|---:|---|
| s1391 | 0/885 | 884 | 884 | +1.730 | Rank 15 passes relative agreement and support checks except for 25.093% omitted reliability, just above 25%. |
| s1123 | 368/1,125 | 437 | 1,111 | −0.042 | The best completed candidate has 42.6% shared same-group agreement and little spatial-score separation. |
| s1372 | 104/1,168 | 548 | 1,077 | −0.147 | The best candidate differs substantially in grouping and omits 34.0% of A1 reliable support. |
| s1233 | 770/1,443 | 836 | 1,337 | 0.000 | The winner and the best candidate use the same L5 evidence. The difference is elsewhere in the map. |
| s1267 | 1,552/1,568 | 1,552 | 1,555 | — | A1 already reaches the completed candidate ceiling. |
| s1373 | 1,301/1,358 | 1,301 | 1,326 | — | A1 already reaches the completed candidate ceiling. |

**Localization error**

| Signed perturbation | D28 and calibration | Retrospective accepted | Retrospective accuracy |
|---|---|---:|---:|
| Cranial +10 or +15 mm, tested separately | O0 exact | 1/12 per setting | 10,175/14,083 (72.25%) |
| All other signed directions and magnitudes | O0 exact | 0/12 | 11,609/14,083 (82.43%) |

The affected case is s0344. At each of +10 and +15 mm cranial error, the same shifted candidate changes **1,437/1,462** correct to **3/1,462**. It damages 1,437 previously correct labels and gains three. This exceeds the 1% guard even though the candidate passes the local support rules. At zero error its spatial gain is −2.427. At +10 mm the gain becomes +0.511 and crosses the fixed +0.5 cutoff.

For the fixed same s1391 candidate, the ideal +1.730 spatial advantage is direction-dependent. The caudal offsets of −2, −5, −10 and −15 mm give +1.409, +0.928, +0.126 and −0.641. Cranial offsets of +2, +5, +10 and +15 mm give +2.014, +2.246, +2.257 and +2.257. Every tested lateral and posterior perturbation preserves a gain of at least +1.364. These are compatibility differences for one frozen candidate. They give no estimate of a clinical or operational localization tolerance.

**Verdict.** The tested integration fails the numbering utility criterion. The landmark can favor the correct absolute interpretation, but the conservative rule cannot exploit that evidence on s1391 and permits a harmful change under longitudinal error on s0344.

### 2.4 Reading it

- **s1391.** The reference distinguishes the correct candidate before the support gate. Its 80.0% relative agreement and 91.7% dominant shared shift support an absolute-numbering interpretation. Its improved spatial score does not authorize dropping the measured support excluded by the archived policy.
- **s1123.** The 674-point gap between the completed candidate ceiling and the Perfect cluster ceiling bounds what any selector can recover. This experiment holds measured Sacrum regions fixed and therefore does not estimate the value of rebuilding candidates from a corrected transition.
- **s1372 and s1233.** A local L5–S1 observation cannot resolve grouping errors that change upper lumbar structures or that produce the same measured L5 evidence across competing maps.
- **Decision.** Defer detector training. First obtain expert review of the provisional posterior region and test whether its longitudinal evidence can be used safely against candidate disagreement and support loss. Collecting more examples of the same view or fitting a detector now would leave the demonstrated verification limitation unresolved. No follow-on experiment was started.

### 2.5 Files

`oracle/<fold or cohort>/freeze.json` fixes the comparison settings and fitted parent IDs. `oracle/<fold or cohort>/diagnostic/*.json` records the geometry-only scores, candidate comparability and reasons for keeping A1. Evaluator outputs contain the benchmark tables and O3. `numbering_review/*.npz`, `numbering_sensitivity/*.npz`, and `review/numbering_evaluator.html` compare the frozen measured maps by exact vertex index.

V14.1 A1 remains the research configuration, R2/G0 the official retained method, and R2/H0 the scientific reference. Phase 1 remains open. Clinical validation remains `NOT_ESTABLISHED`.
