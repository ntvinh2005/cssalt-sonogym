# Model B V18 — Absolute vertebral identity and evidence-based selection

V18 audits measured anatomical identity on four frozen representations of 44 development-exposed anatomies. Reconstruction, encoders, embeddings, cluster memberships and recorded frames are frozen.

## Result

**The independent-evidence gate closed. Retain the archived E0 end-to-end champion and official R2/G0.**

On R2 D28, the exact selected grouping's admissible translation oracle reached 28,652/35,401 native points, compared with 28,652 actually selected and 32,040 in the whole candidate pool. This localizes the main unused opportunity outside a uniform shift of the selected assignment. It still includes maps with altered grouping, support or absolute labels.

| Step | Criterion | Measured | Verdict |
|---|---|---|---|
| Reproduction | Exact carried coordinates, candidate SHAs and benchmark results | 44 anatomies × 4 representations | Pass |
| Absolute evidence | At least six paired anatomies, macro ≥70%, positive lower paired-bootstrap bound vs S2 | Stable Sacrum 67.78%. Exact R2 C1 available on 0 evaluable pairs | Gate closed |
| Promotion | Fixed lumbar benefit, ≥99% preservation and zero new catastrophes | V0 replay only | Retain E0 |

## 1. Baseline and candidate inventory

Actor audit is implemented in `stage1_landmark_v18.py`.

**Criterion.** Match all V17 point identifiers, raw/fused mappings, result arrays, native thresholds and oracle totals.

### 1.1 Method

R0/E0 is the retained pipeline, R1/E1 uses A2 and archived Model B, R2 uses the fitting-selected E3/E4 fold checkpoint with frozen numbering, and R3 is E5. Each anatomy/representation has its own measured vertex domain. Native points follow the original V17 target-semantic mask. Fixed identity uses the sealed 2 mm correspondence and the original part, level and side rule.

### 1.2 Setup

The actual run uses the pinned V17 reference commit f36e7805b2e796f10f759925afed2753b5913998, artifacts under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts`, and output under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v18`. The commands and environment are listed in the V18 experiment README.

### 1.3 Results

| R0–R3 | Cases attempted | Cases rejected | Candidate measurements |
|---|---:|---:|---:|
| R0 | 44 | 0 | 1,145 |
| R1 | 44 | 0 | 1,279 |
| R2 | 44 | 0 | 1,167 |
| R3 | 44 | 0 | 1,184 |

**Verdict: pass.** Every archived actual, candidate oracle and cluster oracle was reproduced.

### 1.4 Reading it

- Raw and completed assignments, per-candidate provenance, track order, anchor alternatives, S2 scores and P2 receipts stay in the actor archive.
- A feature vector is exposed if a raw provenance mapping reproduces the sealed S2 score. Raw ordered feature vectors are directly recovered in the two controlled replays.
- The actor audit uses measured inputs. Evaluation loads the sealed V17 reference correspondence separately.

### 1.5 Files

`/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v18/actor`, `results/candidate_inventory.csv`, `results/per_anatomy.csv`.

## 2. Absolute translation and relative grouping

Oracles and grouping are implemented in `stage1_landmark_v18_evaluate.py`.

**Criterion.** Compare ceilings at identical support and distinguish measured admissibility, legal label range and reference-conditioned results.

### 2.1 Method

A strict equivalence class has the same assigned clusters and the same normalized level vector. Disconnected E2 components are tracked explicitly. O3 applies one global shift to the selected map, preserving offsets across every component, and requires the frozen measured anchor limit. The legal-only variant enforces L1–L5. The archived variant also requires the original pool. Partial-pair comparisons require ≥95% common measured support, at least two levels and one common shift. They are reported separately and are never joined transitively. O4 and O5 use evaluator majority ownership on clusters with six qualified vertices and 80% purity, and test completed track order by connected component. O4 allows components to translate independently under one common measured Sacrum hypothesis, with abstention for inadmissible components. O5 restores ideal absolute levels on those structurally valid components. O1 imposes only one level per cluster. O6 optimizes fixed full-identity accuracy per cohort with a 1% full-domain damage budget relative to the same representation and rejects new lumbar catastrophes.

### 2.2 Setup

The actual run uses the pinned V17 reference commit f36e7805b2e796f10f759925afed2753b5913998, artifacts under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts`, and output under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v18`. The commands and environment are listed in the V18 experiment README.

### 2.3 Results

| Cohort | Representation | Actual/native | O1 | O2 | O3 | O3 original pool | O3 legal | O4 | O5 | O6 full fixed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D28 | R0 | 30,506/33,796 | 33,282 | 32,290 | 30,506 | 30,506 | 30,506 | 33,095 | 33,095 | 45,839/51,113 |
| D28 | R1 | 27,442/35,401 | 34,693 | 33,058 | 28,664 | 28,664 | 28,664 | 31,335 | 34,487 | 45,016/51,113 |
| D28 | R2 | 28,652/35,401 | 33,955 | 32,040 | 28,652 | 28,652 | 28,652 | 30,632 | 33,599 | 45,238/51,113 |
| D28 | R3 | 24,672/35,401 | 33,955 | 31,279 | 27,045 | 25,871 | 27,045 | 30,632 | 33,599 | 44,885/51,113 |
| calibration | R0 | 5,934/6,268 | 6,097 | 5,937 | 5,934 | 5,934 | 5,934 | 5,994 | 5,994 | 7,221/8,190 |
| calibration | R1 | 6,296/6,519 | 6,332 | 6,305 | 6,296 | 6,296 | 6,296 | 6,268 | 6,268 | 7,424/8,190 |
| calibration | R2 | 6,079/6,519 | 6,187 | 6,164 | 6,079 | 6,079 | 6,079 | 6,150 | 6,150 | 7,444/8,190 |
| calibration | R3 | 6,079/6,519 | 6,187 | 6,177 | 6,079 | 6,079 | 6,079 | 6,150 | 6,150 | 7,450/8,190 |
| retrospective | R0 | 11,625/14,083 | 13,428 | 12,268 | 11,625 | 11,625 | 11,625 | 13,010 | 13,015 | 20,370/23,485 |
| retrospective | R1 | 12,240/14,797 | 14,169 | 12,847 | 12,240 | 12,240 | 12,240 | 13,720 | 13,720 | 20,617/23,485 |
| retrospective | R2 | 12,208/14,797 | 13,898 | 12,840 | 12,208 | 12,208 | 12,208 | 13,429 | 13,429 | 21,031/23,485 |
| retrospective | R3 | 12,148/14,797 | 13,898 | 12,844 | 12,148 | 12,148 | 12,148 | 13,429 | 13,429 | 21,031/23,485 |

**Verdict: mixed.** Within-group absolute translation and whole-pool recovery describe different opportunities.

### 2.4 Reading it

- R2 D28 selected group counts are 28 single measured admissions, 0 multiple and 0 none. 28 selected groups permit just one legal shift within L1–L5, before any measured evidence.
- 19 R2 D28 anatomies contain at least one other group with multiple measured admissions. Structural uniqueness and measured admission alone are insufficient to declare true identity identifiable.
- R2 D28 observed selection reaches the whole-pool oracle on 12/28 anatomies. Among 25 with qualified and sufficiently consistent relative edges, 2 show a one-level shift and 1 a larger shift.

### 2.5 Files

`results/oracle_decomposition.csv`, `results/absolute_translations.csv`, `diagnostic.json`.

## 3. Measured discriminability

Candidate margins use frozen S2, Sacrum, leave-one-lane-out Sacrum stability, held C1 and measured signed-edge consistency.

**Criterion.** At least six paired R2 D28 anatomies, 70% macro accuracy, and paired-bootstrap lower bound above zero against S2 on identical exact pairs.

### 3.1 Method

The evaluator requires a ten-point winner gap and 80% winner accuracy on common qualified support. Pairs tied by an evidence family score half a win. The paired 95% bootstrap uses 2,000 resamples of anatomy with seed 61 and averages within anatomy. Sacrum stability requires two valid lane-deletion observations and a consistent sign over archived and lane-deletion anchors. C1 requires two common L5 families at the sealed aggregate center and lane centers, perturbed by ±5 mm along the longitudinal axis. The conjunction requires concordant Sacrum and landmark sign. Lane perturbations share underlying measurements.

### 3.2 Setup

The actual run uses the pinned V17 reference commit f36e7805b2e796f10f759925afed2753b5913998, artifacts under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts`, and output under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v18`. The commands and environment are listed in the V18 experiment README.

### 3.3 Results

| R2 D28 exact | Qualified pairs | Available | Anatomies | Macro | AUROC | Ties | Increment vs S2 in percentage points [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| C1 | 31 | 0 | 0 | unavailable | unavailable | 0 | unavailable |
| Combined | 31 | 0 | 0 | unavailable | unavailable | 0 | unavailable |
| Geometry | 31 | 31 | 15 | 50.00% | 50.00% | 31 | -17.78 [-40.00, +4.44] |
| S2 | 31 | 31 | 15 | 67.78% | 62.36% | 0 | +0.00 [+0.00, +0.00] |
| Sacrum | 31 | 31 | 15 | 65.56% | 66.96% | 0 | -2.22 [-6.67, +0.00] |
| Sacrum-stable | 31 | 31 | 15 | 67.78% | 79.40% | 5 | +0.00 [-13.33, +13.33] |

**Verdict: fail.** No family clears the predeclared gate.

### 3.4 Reading it

- C1 has sealed predictions for 7/44 cases. Localized cases are s0461, s0878, s1391, s1400, s1403.
- C1 confidence, lane dispersion and fit/held lineage are published separately. Cases without predictions contribute no C1 margin.
- Relative edge consistency ties on exact global shifts. It constrains grouping without identifying the absolute origin.
- Published sensitivities separate one and multiple level shifts, weak Sacrum admission, C1 localization and partial support.

### 3.5 Files

`results/discrimination.csv`, `results/discrimination_by_anatomy.csv`, `results/evidence_provenance.csv`, `results/matched_candidate_pairs.csv`.

## 4. Controlled E5 regression

CPU replays rerun the existing V17 actor with one changed component at a time.

**Criterion.** Both replay endpoints must reproduce every emitted label on the same checkpoint, geometry, embedding and cluster membership.

### 4.1 Method

Bias-only uses adapted Sacrum correction. Relations-only substitutes the adapted signed estimator. S2-only substitutes the head. Margin-scale-only changes the score scale applied by acceptance. Restore-S2 replaces only the adapted S2 head with the frozen head. Joint adaptation can interact with candidate generation and acceptance.

### 4.2 Setup

The actual run uses the pinned V17 reference commit f36e7805b2e796f10f759925afed2753b5913998, artifacts under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts`, and output under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v18`. The commands and environment are listed in the V18 experiment README.

### 4.3 Results

| Case | Replay | Native correct | Fixed lumbar correct | Anchor s (mm) | Selection |
|---|---|---:|---:|---:|---|
| s0519 | S2-only | 1107/1315 | 345 | -56.11 | exact A1 fallback |
| s0519 | adapted | 3/1315 | 1 | -102.46 | exact A1 fallback |
| s0519 | bias-only | 1107/1315 | 345 | -60.14 | exact A1 fallback |
| s0519 | frozen | 1107/1315 | 345 | -56.11 | exact A1 fallback |
| s0519 | margin-scale-only | 1107/1315 | 345 | -56.11 | exact A1 fallback |
| s0519 | relations-only | 1107/1315 | 345 | -56.11 | exact A1 fallback |
| s0519 | restore-S2-on-adapted | 1107/1315 | 345 | -60.14 | exact A1 fallback |
| s1403 | S2-only | 2/1578 | 0 | -47.90 | exact A1 fallback |
| s1403 | adapted | 2/1578 | 0 | -48.34 | exact A1 fallback |
| s1403 | bias-only | 1544/1578 | 692 | -48.34 | exact A1 fallback |
| s1403 | frozen | 1544/1578 | 692 | -47.90 | fill-only support |
| s1403 | margin-scale-only | 1544/1578 | 692 | -47.90 | fill-only support |
| s1403 | relations-only | 1544/1578 | 692 | -47.90 | fill-only support |
| s1403 | restore-S2-on-adapted | 1544/1578 | 692 | -48.34 | fill-only support |

**Verdict: pass for the replay endpoints.** Interpret each intervention conditional on the other components shown.

### 4.4 Reading it

- On s1403, replacing only the S2 head reproduces the two-point adapted endpoint. Restoring the frozen S2 head in E5 recovers 1,544 native points.
- On s0519, no individual forward change reproduces the joint regression. Restoring frozen S2 within E5 recovers 1,107 native points. This supports an interaction and a conditional S2 effect for this case.
- The measured cases s0519 and s1403 were predeclared. These interventions estimate effects for these cases only.
- Direct raw S2 feature vectors and candidate fingerprints are available in the replay receipts.

### 4.5 Files

`replay/s0519.json`, `replay/s1403.json`, `results/replay.csv`.

## 5. End-to-end verification and preservation

V0 is the sealed actor replay. V1–V3 and the ranking/acceptance ablations are conditional on §3.

**Criterion.** Improve D28 fixed lumbar identity and preserve fixed full identity against R2 and R0, with ≥99% full and lumbar shared preservation and no new catastrophe in each cohort. Improve at least two D28 anatomies and avoid historical cohort regressions.

### 5.1 Method

The gate outcome was computed from the predeclared D28 evidence benchmark before enabling any verifier. The failed gate leaves V0 assignments in the release. There are zero verifier replacements. The proposed separate scoring, ranking-only and acceptance-only tests have no observed treatment outcomes.

### 5.2 Setup

The actual run uses the pinned V17 reference commit f36e7805b2e796f10f759925afed2753b5913998, artifacts under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts`, and output under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v18`. The commands and environment are listed in the V18 experiment README.

### 5.3 Results

| Cohort | Configuration | Fixed full | Fixed lumbar | Shared full preservation vs R0 | Shared lumbar preservation vs R0 | New lumbar catastrophes vs R0 |
|---|---|---:|---:|---:|---:|---|
| D28 | R0 | 45,058/51,113 | 12,607/17,592 | 100.00% | 100.00% | None |
| D28 | R1 | 42,794/51,113 | 10,226/17,592 | 92.63% | 77.62% | s0519, s1123, s1379 |
| D28 | R2 | 43,920/51,113 | 11,479/17,592 | 93.74% | 83.02% | s1123, s1379 |
| D28 | R3 | 42,191/51,113 | 9,750/17,592 | 90.12% | 70.04% | s0058, s0519, s1123, s1379, s1403 |
| calibration | R0 | 7,221/8,190 | 2,198/2,998 | 100.00% | 100.00% | None |
| calibration | R1 | 7,424/8,190 | 2,352/2,998 | 98.49% | 97.13% | None |
| calibration | R2 | 7,393/8,190 | 2,262/2,998 | 96.03% | 87.68% | None |
| calibration | R3 | 7,392/8,190 | 2,261/2,998 | 96.02% | 87.64% | None |
| retrospective | R0 | 20,103/23,485 | 4,874/7,548 | 100.00% | 100.00% | None |
| retrospective | R1 | 20,303/23,485 | 4,943/7,548 | 96.56% | 90.23% | None |
| retrospective | R2 | 20,733/23,485 | 5,129/7,548 | 97.27% | 91.34% | None |
| retrospective | R3 | 20,708/23,485 | 5,104/7,548 | 97.26% | 91.28% | None |

**Verdict: no promotion.** V18 returned V0 on every case.

### 5.4 Reading it

- V0 R2 preserves 100% relative to R2 with no changed outputs. The table also exposes shared-support differences against R0.
- The paired anatomy-bootstrap intervals for the carried pipeline contrasts are in the results table.
- No V18 actor map was added and no conditional generation extension ran.

### 5.5 Files

`results/verification_decisions.csv`, `results/per_cohort.csv`, `results/paired_bootstrap.csv`.

## 6. Difficult cases and acquisition sufficiency

Inspection joins the frozen candidate maps, measured evidence and evaluator-only visibility records.

**Criterion.** Assign a dominant diagnostic gap and distinguish a missing candidate from a candidate rejected during selection.

### 6.1 Method

Compare selected and best archived maps on their shared clusters. A histogram with several offsets signals grouping or assignment changes. O4–O5 provide independent bounds under graph components and track constraints. Existing V15.0 simulations report L5–S1 plane intersections and paired first hits. Archived Model A hits are a separate proxy. V3 A2 verified echo counts and reconstructed coverage are another domain and do not specify the identity of a gap.

### 6.2 Setup

The actual run uses the pinned V17 reference commit f36e7805b2e796f10f759925afed2753b5913998, artifacts under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts`, and output under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v18`. The commands and environment are listed in the V18 experiment README.

### 6.3 Results

| Anatomy | Rep | Selected / candidate / cluster native | O3 admissible | O4 | O5 | Fixed lumbar | Common shifts to best | Dominant gap |
|---|---|---:|---:|---:|---:|---:|---|---|
| s0519 | R2 | 1,107 / 1,288 / 1,288 | 1,107 | 1,283 | 1,283 | 345/672 | +0 × 30 | selection |
| s0519 | R3 | 3 / 1,288 / 1,288 | 1,202 | 1,283 | 1,283 | 1/672 | +1 × 27 | selection |
| s1379 | R2 | 4 / 1,928 / 1,932 | 4 | 110 | 1,920 | 1/938 | +0 × 9, +1 × 28 | selection |
| s1379 | R3 | 2 / 1,236 / 1,932 | 1,176 | 110 | 1,920 | 0/938 | +0 × 3, +1 × 17, +2 × 2 | selection |
| s1391 | R2 | 2 / 887 / 888 | 2 | 886 | 886 | 0/414 | +1 × 19 | selection |
| s1391 | R3 | 2 / 887 / 888 | 2 | 886 | 886 | 0/414 | +1 × 19 | selection |
| s1403 | R2 | 1,544 / 1,545 / 1,556 | 1,544 | 1,552 | 1,552 | 692/743 | -2 × 1, +0 × 47, +1 × 1 | candidate availability |
| s1403 | R3 | 2 / 1,545 / 1,556 | 2 | 1,552 | 1,552 | 0/743 | +0 × 6, +1 × 32 | selection |
| s0058 | R2 | 878 / 878 / 882 | 878 | 872 | 872 | 461/512 | +0 × 25 | candidate availability |
| s0058 | R3 | 7 / 808 / 882 | 7 | 872 | 872 | 0/512 | +1 × 16 | selection |
| s1123 | R2 | 0 / 86 / 1,170 | 0 | 0 | 1,157 | 0/687 | +0 × 7, +1 × 6, +2 × 5 | candidate availability |
| s1123 | R3 | 50 / 86 / 1,170 | 50 | 0 | 1,157 | 27/687 | -1 × 6, +0 × 10, +1 × 7 | candidate availability |
| s1372 | R2 | 83 / 614 / 1,028 | 83 | 935 | 935 | 41/623 | -1 × 27, +0 × 4 | selection |
| s1372 | R3 | 71 / 614 / 1,028 | 71 | 935 | 935 | 35/623 | -1 × 27, +0 × 3 | selection |
| s1233 | R2 | 697 / 779 / 1,332 | 697 | 1,234 | 1,234 | 286/745 | -1 × 1, +0 × 48, +1 × 1 | candidate availability |
| s1233 | R3 | 649 / 779 / 1,332 | 649 | 1,234 | 1,234 | 267/745 | -1 × 2, +0 × 48 | candidate availability |
| s0727 | R2 | 717 / 717 / 753 | 717 | 717 | 717 | 372/549 | +0 × 35 | candidate availability |
| s0727 | R3 | 717 / 717 / 753 | 717 | 717 | 717 | 372/549 | +0 × 35 | candidate availability |
| s1395 | R2 | 795 / 799 / 832 | 795 | 705 | 705 | 241/502 | +0 × 35 | candidate availability |
| s1395 | R3 | 795 / 803 / 832 | 795 | 705 | 705 | 241/502 | +0 × 35 | candidate availability |
| s1405 | R2 | 898 / 898 / 1,321 | 898 | 1,238 | 1,238 | 302/782 | +0 × 46 | candidate availability |
| s1405 | R3 | 887 / 887 / 1,321 | 887 | 1,238 | 1,238 | 298/782 | +0 × 34 | candidate availability |
| s0720 | R2 | 804 / 806 / 807 | 804 | 796 | 796 | 415/462 | +0 × 35, +1 × 2 | selection |
| s0720 | R3 | 757 / 805 / 807 | 757 | 796 | 796 | 395/462 | -1 × 2, +0 × 24 | selection |
| s0344 | R2 | 1,493 / 1,493 / 1,504 | 1,493 | 1,499 | 1,499 | 707/748 | +0 × 36 | candidate availability |
| s0344 | R3 | 1,493 / 1,493 / 1,504 | 1,493 | 1,499 | 1,499 | 707/748 | +0 × 36 | candidate availability |
| s0763 | R2 | 1,295 / 1,298 / 1,300 | 1,295 | 1,282 | 1,282 | 422/656 | -1 × 1, +0 × 37 | selection |
| s0763 | R3 | 1,295 / 1,300 / 1,300 | 1,295 | 1,282 | 1,282 | 422/656 | +0 × 38 | selection |

**Verdict: evidence supports only some absolute distinctions.** The current analysis cannot establish reliable absolute identity for the complete cohort.

### 6.4 Reading it

- The case table is supplemented by best map identifiers, source algorithm, S2, rejection reasons, landmark availability and signed evidence margins in the CSV.
- For acquisition follow-up, retain the same trajectories and simulate a preregistered comparison of held lane subsets covering both posterior L5 and S1 margins. Require repeatable depth-qualified echoes on distinct probe views and discrimination against L4–L5 candidates before changing acquisition.
- A paired geometric first hit alone does not verify an acoustic echo. A verified echo alone does not identify a vertebral level.
- The existing acquisitions, neural checkpoints, datasets and official method remained frozen. No protected confirmation anatomy was accessed.

### 6.5 Files

`results/difficult_cases.csv`, `results/generation_diagnostics.csv`, `results/evidence_provenance.csv`.

## Final recommendation

Retain V3 A2 as the reconstruction champion, E0 as the end-to-end champion and R2/G0 as the official method. Prioritize measuring when existing poses supply identifiable L5–S1 evidence and when grouping changes are needed to reach the existing candidate oracle. Phase 1 remains open. Phase 2 remains outside scope. Clinical validation remains NOT_ESTABLISHED.

Offline entry point is `viewer/index.html`. The review manifest links every case to its exact base vertex-index receipt.
