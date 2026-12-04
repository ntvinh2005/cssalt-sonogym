# Model B V2 on partial ultrasound-derived surfaces

Model B V2 tests anatomical recognition and landmark localization on archived Stage 1 reconstructions. The clinical validation status is NOT_ESTABLISHED.

## Result

**V2 learned to distinguish TP, SAP and SP on reviewed observed patches, but the geometry-only hierarchy did not improve held-out landmark localization.** It verified 1/12 supported and trainable targets within 5 mm, compared with 2/12 for frozen B1. Adding Home coordinates produced 3/12, with one unsupported accept and one accept on an unresolved reference. The retrospective improvement with Home is insufficient for Stage 1 integration.

## 1. Baseline diagnosis and supervision — are the correct points available?

**Criterion.** Reproduce the sealed B1 accepted point indices and decisions. Trace each V2 training label to a reviewed native cortical cap and echo correspondence, or to a qualified echo with a verified vertebral level.

### 1.1 Method

- Use the prior nine development anatomies and ten sessions. B0 and B1 are the frozen Home prior and XYZ PointNet. R5 had 98.4% coverage of acquired echo-supported R2 and 19.2% coverage of the sampled full CT surfaces. The direct precursor to Model B V2 is the seven nested Model A fits, not the general R5 checkpoints.
- Rank measured points by B1 probability, with stable ordering of equal values. Report the best eligible rank, top-1/5/10/20 retrieval, anchor distance and NONE. Use the prior 2 mm patch-and-nearby-R2 criterion for candidates. Use the exact frame/column and at most three B-mode depth rows of difference when verifying vertebral identity on the representative point.
- Add and subtract 15 mm along each public robot-base axis. Translate the cloud and evaluated reference together, with the external Home coordinate held fixed. Equivalent scores are obtained by comparing output vertex indices in the original frame. The intervention preserves geometry and probes sensitivity to Home-relative offsets.
- Label TP, SAP, SP and side only within reviewed, observed-supported caps after same-ray, same-level R2 agreement. Mask conflicts, unreviewed regions, points outside caps, and missing or ambiguous returns from those auxiliary losses. Use reliable same-ray R2 L4/L5 matches for the level head even outside reviewed caps. Here the bone subregion model proposed annotations, and its unreviewed output does not establish dense part segmentation. There are no trusted `Other` or S1 part labels.
- Preserve the original localization eligibility for all trained detectors: `L4_SP`, `L4_TP_L`, `L4_SAP_L`, `L5_SP`, `L5_TP_L`. The factor heads additionally use reviewed support from the other identities, including right-sided examples. Direct right-sided landmark outputs remain deferred under the existing calibration gate.

### 1.2 Setup

| Role | Anatomy |
|---|---|
| Fitting | s0010, s0878, s0461, s1361, s0058, s1391 |
| Selection and calibration | s1365 |
| Retrospective evaluation | s1336, s1082 and s1082 recovery |

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$root-runtime"
source="$root/artifacts/stage1-3d-landmark-detection-20261204"
prior="$root/artifacts/stage1-scaled-bone-surface-20261204"
out="$root/artifacts/stage1-model-b-v2-20261204"
cd "$out/checkout"
# Use a fresh output directory for a repeat if the original artifacts are present.
sbatch --cpus-per-task=2 --mem=6G --time=00:06:00 --output="$out/audit-%j.log" \
  hpg/jobs/stage1_landmark_v2.sbatch "$runtime" "$source" "$prior" "$out" audit
```

B1 checkpoint SHA-256 is `8db1cbb66a6782c23fb7225ec555c2247b3842c948ce27f22b0b1c03d36eac41`. Its frozen threshold is 0.16. Medical-technical reference v1.0 SHA-256 is `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`.

### 1.3 Results

| Fitting labels | Independent anatomies | Reviewed regions with at least one matching point | Measured labelled points |
|---|---:|---:|---:|
| TP | 5 | 12 | 420 |
| SAP | 6 | 15 | 355 |
| SP | 6 | 11 | 378 |

B1 decisions and accepted indices were reproduced. On 12 supported and trainable held-out opportunities, the eligible point ranks reached top-1/5/10/20 in **4/12, 6/12, 8/12 and 10/12**. Eight failed top-1 eligibility and one eligible top-1 was rejected on confidence. Top-1 eligibility and 5 mm correspondence to the representative anchor are distinct tests. Rigid translations changed the top vertex in 11 to 15 of 15 trainable hypotheses. Eligible top-1 retrieval varied from 0/12 to 4/12 across signed translations.

**Verdict: B1 reproduces, and its localization is sensitive to public Home placement.**

### 1.4 Reading it

- The shift result establishes sensitivity under a controlled perturbation. The small cohort does not identify how much of the original performance came from spatial priors.
- Fused points within a cap share anatomy and recording context. The 1,153 part-supervised points remain six fitting anatomies.
- The outer holdout already informed architecture development. Additional development folds would require nested Model A outputs that also exclude their new B-level holdout.

### 1.5 Files

`input_audit.json`, `supervision/*.npz`, `baseline_diagnosis.json` and `baseline_diagnosis.csv`.

## 2. Matched ablations — what changes with local geometry, factorization and structure?

**Criterion.** Improve eligible-candidate retrieval and 5 mm localization against frozen B1 without increasing unsupported accepts. Compare identical measured vertices and opportunity denominators. Evaluate anatomical part recognition on reviewed cap correspondences and report qualified level and side performance separately.

### 2.1 Method

```mermaid
flowchart LR
  A["Frozen Model A fused points"] --> D["Relative moments at 4, 8 and 16 mm"]
  D --> M["Shared point encoder and pooled cloud context"]
  M --> A1["V2-A direct point scores"]
  M --> P["Shared part, level and side heads"]
  P --> B["V2-B factorized point scores"]
  P --> N["V2-C separated region proposals"]
  N --> G["Learned same-level and relative-order edges"]
  G --> H["Interpolate region context to measured vertices"]
  H --> C["V2-C factorized and direct point scores"]
  A1 --> O["Measured vertex or NONE"]
  B --> O
  C --> O
```

- At radius `r`, collect relative offsets `d_ij = (p_j - p_i) / r` for all measured neighbors within `r`. Concatenate mean, symmetric covariance, axis-aligned extent and scaled log sample count. A shared MLP combines the three scales and pools measured context. There are no generated points. The coordinate ablation adds Home-relative XYZ to the same V2-C encoder. Both versions retain the orientation of the public robot-base axes. On 512 uniformly indexed training points per anatomy, the median neighborhood counts were 23, 85 and 333 at 4, 8 and 16 mm respectively.
- V2-B adds masked class-balanced part, level and side cross-entropy. Landmark logits sum the direct score and the three corresponding factor log-probabilities. The categorical normalization is over measured candidates and NONE. Positive localization targets retain the historical measured-candidate distribution. Reviewed unobserved cases can train NONE and uncertain cases contribute no localization loss.
- V2-C picks up to six proposals per predicted part using 8 mm separation. Graph edges learn three ordered assignments, same level, L4 to L5, and L5 to L4. An edge uses relative displacement, distance, measured features and predicted parts. Edges use supervised level endpoints during fitting only. Same-level edge probabilities weight messages. Each measured vertex receives a distance-weighted interpolation from its three nearest graph regions. Display groups require every admitted pair to have at least 0.55 predicted same-level probability and at least two nodes. Relative order is evaluated independently of the absolute level heads.
- The loss is localization with a NONE category plus 0.4 times the mean of three factor losses when used and 0.3 times graph loss when used. Use 90 epochs of AdamW at 0.002 and weight decay 0.0001, seed 20261204. Precompute the full cloud and two training-side variants, each dropping 6% of points and one lane. Recompute neighborhoods on retained points. Sample one version per training case per epoch and translate by up to 3 mm per axis. Recompute candidate distributions over remaining points.
- Use the calibration anatomy only. Select checkpoint by minimum landmark cross-entropy. Choose a threshold from 0 to 1 in 0.01 increments by maximum 5 mm F1 with precision and higher threshold as tie-breakers. Decode the top measured vertex using 3 mm probability mass and its NONE probability. The factorized arms also require matching part and side winners and an L4/L5 probability margin of at least 0.10. Retain both level hypotheses. A retrospective level output uses learned confidence on observed context, with no independent absolute-level anchor.
- Seal the point distributions and predicted region graph before scoring with the adjudicated CT reference. Report geometric 2/5/10 mm correspondence and, separately, verified observed-point matches using the original same-ray rule. Individual part metrics are partial-label metrics. An anatomy-macro average pools the two s1082 sessions before averaging with s1336.

### 2.2 Setup

```bash
sbatch --output="$out/fit-%j.log" hpg/jobs/stage1_landmark_v2.sbatch \
  "$runtime" "$source" "$prior" "$out" fit
```

The fit uses sealed supervision made in §1, reloads frozen checkpoints for inference, and evaluates only after writing predictions. Reuse the same source assets for B0, B1, V2-A, V2-B, V2-C and V2-C+Home. The protocol file is `experiments/multi_anatomy/stage1_model_b_v2/protocol.json`.

### 2.3 Results

| Model | Eligible top-1/5/10/20 (of 12) | Accepts | Precision in 5 mm | Supported recall in 5 mm | Trainable supported recall | All-intended 2/5/10 mm matches (of 30) | Verified observed points | Unsupported accepts (of 6 reviewed unsupported) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | N/A | 15 | 0/14 | 0/18 | 0/12 | 0/0/2 | 0 | 2/6 |
| B1 | 4/6/8/10 | 5 | 2/5 | 2/18 | 2/12 | 0/2/3 | 2 | 0/6 |
| V2-A | 2/3/6/8 | 0 | N/A | 0/18 | 0/12 | 0/0/0 | 0 | 0/6 |
| V2-B | 2/3/6/8 | 1 | 1/1 | 1/18 | 1/12 | 0/1/1 | 1 | 0/6 |
| V2-C | 3/7/8/9 | 2 | 1/2 | 1/18 | 1/12 | 0/1/1 | 1 | 0/6 |
| V2-C+Home | 6/8/9/10 | 8 | 3/7 | 3/18 | 3/12 | 0/3/4 | 3 | 1/6 |

Precision excludes accepted rows with unresolved references. V2-C+Home had three verified outputs out of eight accepts, and B1 two out of five. The original matched 5 mm criterion and strict verification are reported independently.

| Session | Supported (any identity) | B1 correct within 5 mm | V2-A | V2-B | V2-C | V2-C+Home |
|---|---:|---:|---:|---:|---:|---:|
| s1336 | 8/10 | 0 | 0 | 1 | 1 | 2 |
| s1082 | 4/10 | 1 | 0 | 0 | 0 | 0 |
| s1082_recovery | 6/10 | 1 | 0 | 0 | 0 | 1 |

| Arm | Parameters | Selected epoch | Threshold | Fitting and calibration, s | Median inference, ms | Median/P90 accepted supported error, mm | Confirmed wrong level / side |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 0 learned weights, 15 stored coordinates | N/A | N/A | Historical | Coordinate lookup | 13.78 / 23.69 | Level and side unavailable |
| B1 | 18,794 | 67 | 0.16 | Historical pilot, 39 s batch including preparation and fit | 9.7 (separate CPU timing) | 5.54 / 29.15 | 1 / 0 |
| V2-A | 22,154 | 19 | 0.60 | 16.47 | 17.9 | N/A / N/A | 0 / 0 |
| V2-B | 22,674 | 27 | 0.49 | 17.24 | 15.0 | 3.40 / 3.40 | 0 / 0 |
| V2-C | 44,325 | 30 | 0.44 | 37.13 | 38.7 | 13.62 / 22.41 | 1 / 0 |
| V2-C+Home | 44,469 | 75 | 0.52 | 37.12 | 40.8 | 5.72 / 28.19 | 0 / 0 |

B1 timing is a separate two-thread CPU spot check. V2 median inference excludes shared CPU neighborhood generation (0.62–1.70 s per measured cloud). The 4-CPU fit, prediction and scoring job completed in 2 min 42 s.

| Model | Part macro F1 | L4/L5 accuracy | Laterality accuracy | TP→SAP / SAP→TP confusions |
|---|---:|---:|---:|---:|
| V2-B | 0.847 | 0.525 | 0.623 | 22 / 3 |
| V2-C | 0.873 | 0.715 | 0.526 | 7 / 9 |
| V2-C+Home | 0.817 | 0.878 | 0.752 | 9 / 3 |

| V2-C part | s1082 pooled precision / recall / F1 (points) | s1336 precision / recall / F1 (points) |
|---|---:|---:|
| TP | 0.76 / 0.82 / 0.79 (39) | 1.00 / 1.00 / 1.00 (111) |
| SAP | 0.70 / 0.93 / 0.80 (129) | 0.90 / 1.00 / 0.95 (75) |
| SP | 1.00 / 0.59 / 0.74 (109) | 1.00 / 0.92 / 0.96 (96) |

Part, level and side scores apply to their reviewed point subsets. The cap evaluation has 559 points. V2-C part macro F1 was 0.777 pooled over s1082 sessions and 0.969 on s1336. The sparse cap stratum had just 25 points from regions with three to five support frames. All session and stratum confusion matrices are in `evaluation.json`.

V2-C had 6/10 correct relative-order pairs where both graph nodes had same-ray level evidence. The grouping rule assigned both nodes on one reviewed pair, which was incorrectly joined. The Home arm's 16 reviewed pairs were all same-level and cannot establish separation of vertebrae.

| Right-sided identity | s1082 archive / recovery | s1336 | Localization |
|---|---|---|---|
| L4_TP_R | Unobserved / unobserved | Supported, 35 eligible vertices | Deferred |
| L5_TP_R | Unobserved / unobserved | Supported, 10 eligible vertices | Deferred |
| L4_SAP_R | Annotation uncertain / annotation uncertain | Annotation uncertain | Deferred |
| L5_SAP_R | Annotation uncertain / annotation uncertain | Supported, 39 eligible vertices | Deferred |

**Verdict: The hierarchy improves selected intermediate recognition metrics over V2-B. It does not pass the matched geometry-only localization criterion against B1.**

### 2.4 Reading it

- V2-A had lower eligible retrieval than B1. Factor supervision added one accepted match on s1336, with the same aggregate top-K retrieval as V2-A.
- V2-C improved top-5 retrieval from 3/12 to 7/12 and L4/L5 anatomy-macro accuracy from 52.5% to 71.5% versus V2-B. Accepted localization remained 1/12. The additional accept was L4_SP on s1082 recovery with a confirmed wrong level and 24.61 mm error. The verified V2-C match was L4_TP_L on s1336 at 2.64 mm.
- TP misclassified as SAP fell from 22 to seven observed points from V2-B to V2-C. SAP misclassified as TP rose from three to nine and laterality accuracy fell. SP recall on s1082 remained 58.7% on the reviewed cap subset.
- V2-C preserved all 15 winning vertex indices through the rigid translations. V2-C+Home changed 1–9 of 15 depending on direction. Neither model establishes anatomy-independent recognition. The graph-plus-Home arm had two unresolved accepted levels and one accepted annotation-uncertain target.
- The two evaluation anatomies are insufficient for anatomy-level confidence intervals or clinical claims. The next experiment should acquire a separately authorized, actor-observable vertebral anchor and bilateral cap evidence before another integrated landmark test. Preserve the useful part head and test whether the anchor resolves the observed level errors at the same acceptance budget.

### 2.5 Files

`models/*/{checkpoint.pt,frozen.json,history.json,calibration.json}`, `predictions.json`, `predictions/*.npz`, `evaluation.json` and `per_landmark.csv`.

## 3. Visual review — can a reviewer trace the predictions to measurements?

**Criterion.** Show both models on the identical held-out clouds. Expose CT and R2 only through the evaluator display and retain archived frame, pixel and calibrated pose provenance.

### 3.1 Method

Use the archived surface viewer with predicted part, level, side, group and confidence colors. Toggle B1, V2-C, and the region graph independently of reference layers. Representative B-mode images show the selected pixel and point provenance.

### 3.2 Setup

```bash
sbatch --cpus-per-task=2 --mem=6G --time=00:08:00 --output="$out/review-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v2_review "$source" "$prior" "$out"
```

### 3.3 Results

The viewer contains the three held-out sessions, 65 recorded frame and pose pages, and three side-by-side images. V2-C localized s1336 L4_TP_L at 2.64 mm and confused a spinous-process level on s1082 recovery at 24.61 mm. The independent offline panels preserve both examples.

**Verdict: Review artifacts generated and verified.** The exported HTML passed a V8 smoke test with a simulated DOM and WebGL interface, including evaluator-layer separation, prediction toggles, graph display and vertex picking. Native browser rendering was unavailable on the cluster.

### 3.4 Reading it

- A color denotes a model hypothesis. Gray denotes unresolved part, level or side. CT overlays and dashed prediction errors appear in evaluator mode.
- The review traces measured vertices to representative B-mode pixels and pose. PLY and NPZ data retain the original geometry.

### 3.5 Files

`review/reconstruction.html`, `review/*_comparison.png`, and archived B-mode and pose pages under `review/{s1336,s1082,s1082_recovery}/`.

Audit, fit and review ran as Slurm jobs 54230952, 54231559 and 54232133 respectively. No acquisition, Model A fitting, surface completion or Phase 2 integration occurred. All data derived from the pre-existing permitted development partition. A separate independent confirmation remains unperformed.
