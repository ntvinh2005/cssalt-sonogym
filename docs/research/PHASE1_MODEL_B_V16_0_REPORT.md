# Phase 1 Model B V16.0 — Relative-level graph reasoning

## Result

**The frozen graph recovered 169 additional D28 points with perfect relative offsets and ideal component starts, two points short of its 171-point oracle gate.** The oracle found useful arrangements in s1405, s1233 and s1372. The graph provided very few cross-level constraints after ownership qualification, and measured anchors resolved less of the anatomy than the ideal starts. The experiment stopped before feedback from these results could influence graph construction or relationship fitting.

| Step | Criterion | Measured | Verdict |
|---|---|---|---|
| Archived reproduction | Exact A1, evaluation domains, candidate ceilings and C1/U3 result | 44 exposed anatomies and seven C1-held maps reproduced | Pass |
| Relative oracle | Add ≥171 D28 ceiling points over the strongest frozen inventory on ≥2 anatomies | +169 on three anatomies, of which +151 came from s1405 | Fail |
| Learned and geometric graph inference | Oracle gate passes first | No G0–G3 candidate generation or R1/R3 fitting | Gate closed |

## 1. Relative oracle — Can the graph represent better assignments?

`workflows.multi_anatomy.stage1_landmark_v160` seals measured cluster nodes and edges, then uses the qualified evaluator relationships on that graph.

**Criterion.** For Phase B, we applied the campaign's 171-point advancement threshold to the addition of the single ideal-start diagnostic map per anatomy to the strongest frozen inventory, with improvements required on at least two D28 anatomies. This uses the same point denominator and gives the oracle credit only for additional attainable points. Calibration and retrospective cases do not contribute to this decision.

### 1.1 Method

The archived signed relationship between nodes `i` and `j` is interpreted as `delta_ij = level_j - level_i`. Each node is one existing TP, SAP or SP cluster with the measured descriptors and fitting-derived family offset already used in numbering. The graph uses the union of each node's four nearest neighbors by offset-corrected longitudinal location within 2.5 fitting spacings. Ties use the original cluster ID. An edge has one stored orientation and its reverse negates the offset. This local edge inventory was frozen before evaluator use.

The oracle gives an offset only when both endpoints pass the archived ownership rule. That rule needs at least three qualified points, at least 85% agreement on vertebral ownership and at least 85% part agreement. Graph traversal integrates the signed edges and validates every cycle. Each connected relation component is shifted to start at relative slot zero. Qualified clusters without a qualified edge and clusters with unavailable ownership remain unresolved. Missing slots and fragments are permitted. Separate components retain independent unknown translations.

For measured absolute starts, the method enumerates the legal integer translations of each component within L1–L5. It uses the original family-offset corrected caudal observed group and the archived Sacrum residual and admission limit. Each valid anchor can support a translation if it has a unique best admissible start with at least a 0.5 normalized residual lead where competition exists. Conflicting supported starts leave that component unresolved. The C1 diagnostic adds the sealed B-mode detector centers and fitting-derived extent only where available. Its check requires the V15.0 minimum number of anatomical families and maximum cost at the nominal center and at ±5 mm longitudinal displacement. This is a three-sample sensitivity check. It can corroborate the Sacrum or supply a unique supported start when the Sacrum has no preference. The ideal-anchor diagnostic supplies one evaluator-only integer translation per connected component. Oracle maps score the solved clusters directly, so an unresolved cluster receives no label from oracle propagation.

A fixed-inventory evaluator measures matching signed offsets for the emitted A1 map and the completed ceiling maps from B1 and the V15.5 union. It also allows one evaluator-chosen translation per oracle component to count recovered point support over the same qualified clusters. An assigned edge counts only when both endpoints receive a level. The diagnostic reports exact edges out of all qualified edges, so abstention cannot inflate agreement. The union deduplicates exact raw and completed map pairs and preserves their provenance.

### 1.2 Setup

| Item | Value |
|---|---|
| Requested base | `c7bed95e4031a06670e1a8ac6ecdab1916723b88` |
| Run and oracle job | `stage1-model-b-v16-0-20261210`, Slurm `55152019`, 3 CPU cores, elapsed 00:01:06, exit 0 |
| Review job | Slurm `55152445`, 1 CPU core, elapsed 00:00:24, exit 0 |
| Cohorts | Original four D28 folds, four historical calibration cases, twelve retrospective cases |
| Archived inputs | V13.9 J-Long measured descriptors and membership, V14.1 A1, V14.2 sealed pools, V15.0 grouped offsets, V15.2 C1 predictions, V15.3 expanded-search control and V15.5 candidate union |
| Frozen settings | `experiments/multi_anatomy/stage1_model_b_v16_0/protocol.json` |
| Paired uncertainty | Anatomy resampling with 2,000 draws and seed 61 |

Run from the V16.0 checkout on HiPerGator.

```bash
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
out="$root/stage1-model-b-v16-0-20261210"
sbatch --output="$out/oracle-%j.log" hpg/jobs/stage1_model_b_v16_0.sbatch "$runtime" "$root" "$out"
sbatch --job-name=sg-v160-review --cpus-per-task=1 --time=00:10:00 \
  --output="$out/review-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$runtime" experiments/multi_anatomy/stage1_model_b_v16_0/review.py "$root" "$out" review
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m unittest discover -s tests -p test_stage1_landmark_v160.py
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  experiments/multi_anatomy/stage1_model_b_v16_0/review.py "$root" "$out" package
```

All 44 anatomies remained in the scored benchmark. On D28, 831/3,110 edges had two qualified endpoints. The qualified relations formed 119 connected components, of which 108 contained a single level. The graph left 759/1,285 nodes unresolved in the oracle assignment, including nine qualified nodes with no qualified edge. The measured point denominator remained 34,023.

### 1.3 Results

Counts under the oracle columns use the full qualification denominator in the second column.

| Cohort | Qualified | A1 emitted | B1 emitted | A1 completed ceiling | B1 completed ceiling | Frozen union ceiling | Oracle with Sacrum | Oracle with Sacrum + C1 | Ideal component starts | Perfect Clusters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D28 | 34,023 | 30,353 | 30,353 | 31,937 | 32,315 | 32,438 | 20,879 | 20,879 | 32,108 | 33,509 |
| Calibration | 6,268 | 5,928 | 5,928 | 5,930 | 5,930 | 5,930 | 4,478 | 4,478 | 6,007 | 6,097 |
| Retrospective | 14,083 | 11,609 | 11,683 | 12,264 | 12,277 | 12,277 | 7,536 | 7,536 | 12,474 | 13,428 |
| C1-held subset | 8,372 | 7,095 | 7,095 | 8,255 | 8,255 | 8,255 | 6,924 | 6,924 | 8,173 | 8,290 |

**Verdict.** The D28 gate failed at +169/34,023 (+0.4967 percentage points) when augmenting the frozen union with ideal-start relative oracle maps. The positive cases were s0058 (+10), s1361 (+8) and s1405 (+151). The paired anatomy-bootstrap 95% interval for the augmented ceiling's point-micro gain is [0.00, 1.44] percentage points. No new candidate has an emitted accuracy claim.

| Cohort | Qualified edges | A1 exact edges | Union ceiling exact edges | A1 points after component translation | Union ceiling points after component translation | Oracle points after ideal component translation |
|---|---:|---:|---:|---:|---:|---:|
| D28 | 831 | 792 | 808 | 31,143 | 31,513 | 32,108 |
| Calibration | 149 | 142 | 142 | 5,850 | 5,850 | 6,007 |
| Retrospective | 342 | 311 | 320 | 11,458 | 11,736 | 12,474 |
| C1-held subset | 181 | 172 | 179 | 7,873 | 8,150 | 8,173 |

### 1.4 Reading it

- The ideal-start maps add 292 points on three anatomies over B1 alone. The broader V15.5 union already recovers 123 of those points on s1405. The frozen gate uses that stronger inventory.
- The frozen D28 graph offered 806 same-level relations and 25 signed adjacent-level relations with qualified endpoints. No qualified edge covered a larger offset. Correct offsets therefore connect local anatomical structures much more often than consecutive vertebrae.
- Once the relation oracle removes edges with unavailable ownership, ideal per-component translations recover 32,108 points. Measured starts recover 20,879. The 11,229-point net difference includes withheld translations and incorrect starts. It measures the cost of anchoring this sparse diagnostic graph.
- The archived C1 center was available for five of the seven detector-held anatomies. Its component-level checks yielded the same number of correct points as Sacrum alone. The independent replay of the original whole-map C1/U3 verifier still produced 7,979/8,372 and recovered s1391 from 0/885 to 884/885.
- The 95% research target corresponds to at least 32,322 D28 points. The frozen candidate union already exceeds this as a diagnostic ceiling. The A1 measured result and the graph oracle with measured starts are below it. Candidate availability above 95% does not establish that a safe selection rule can attain it.
- Historical additions with ideal starts were +147 calibration and +698 retrospective points. They quantify capacity on exposed cases. The D28 decision was sealed before scoring either historical cohort.

### 1.5 Files

| File | Contents |
|---|---|
| `protocol.json`, `oracle_gate.json`, `provenance.json` | Frozen run settings, D28 gate decision and SHA-256 source receipts |
| `PHASE1_MODEL_B_V16_0_PER_ANATOMY.csv` | Cohort, point counts, coverage, support, anchored and relative comparisons |
| `PHASE1_MODEL_B_V16_0_COHORT_METRICS.csv` | Cohort aggregates and preserved archived comparator metrics |
| `graph/`, `oracle_evaluator/` | Measured graph and evaluator-only results |
| `oracle_maps_evaluator/`, `review/figures/` | Original measured vertex indices, label arrays, graph and map views, 44-case heatmap |

## 2. Optimization and preservation — Which hypotheses remain supported?

`stage1_landmark_v160_graph.py` implements a compact MILP for a future gated comparison. It uses one integral node state over five relative slots and unresolved. The continuous edge marginals are constrained to both endpoint states. Integral node states fix their edge pairing, making the objective exact for this discrete model. The cost combines degree- and reliability-weighted shifted negative log-probabilities, a same-track inversion cost, and a reliability-weighted penalty for unresolved clusters. Nearby same-track fragments share weight. The edge costs summarize correlated evidence and have no joint-probability interpretation. Equivalent output translations are canonicalized by component.

**Criterion.** On a test graph the solver must match exhaustive enumeration, certify its bound and leave an unreliable contradictory node unresolved. Production-scale G0–G3 comparisons require a passing Phase B gate.

### 2.1 Method

The test enumerates all six states for each of three nodes and compares the optimum with SciPy MILP. A second test verifies signed relation traversal, disconnected components and rejection of inconsistent cycles.

### 2.2 Setup

Run the focused test command in §1.2. The campaign protocol reserves 30 seconds per anatomy and arm and at most 24 relative assignments for any gated study.

### 2.3 Results

**Verdict.** The focused solver and oracle tests passed. No cohort-wide optimization, new objective scoring, pairwise classifier training, or learned graph map selection was run. Optimization gaps, held classifier accuracy and new policy regret are therefore unmeasured.

| Retained A1 | D28 | Calibration | Retrospective | C1-held |
|---|---:|---:|---:|---:|
| Overall accuracy | 89.21% | 94.58% | 82.43% | 84.75% |
| Assigned-only accuracy | 93.20% | 99.11% | 89.37% | 88.69% |
| Assignment coverage | 95.72% | 95.42% | 92.24% | 95.56% |
| Correct L5 starts | 25/28 | 4/4 | 11/12 | 6/7 |
| Systematic shifts | 1/28 | 0/4 | 0/12 | 1/7 |
| Strict numbered structures | 468/526 | 80/84 | 189/239 | 105/121 |
| R2/G0 previously correct labels damaged | 904/28,358 | 188/6,014 | 432/11,633 | 145/6,621 |

A1 as the retained output has zero new damage and zero new catastrophic cases relative to itself. Its inherited R2/G0 damage exceeds the 1% preservation guard in each of the listed cohorts.

### 2.4 Reading it

| Anatomy | Archived A1 | Case-specific measured result | Frozen union | Oracle with measured Sacrum | Oracle with ideal starts | First measured limitation |
|---|---:|---:|---:|---:|---:|---|
| s1123 | 368/1,125 | 368 | 815 | 0 | 706 | Four single-level components and no cross-level oracle linkage. Absolute verification abstained on the remaining supported pieces. |
| s1372 | 104/1,168 | 104 | 548 | 113 | 886 | Qualified relations improved whole-map availability with the ideal starts. Measured starts captured little of this gain. |
| s1405 | 763/1,436 | 763 | 896 | 774 | 1,047 | The fixed graph contained three single-level components and one multilevel component. The ideal starts recovered +151 beyond the union. |
| s1233 | 770/1,443 | 844, expanded-search control | 849 | 1,209 | 1,209 | The ideal relative offsets provided grouping information absent from the frozen inventory. Measured Sacrum resolved both components under the oracle. |
| s1391 | 0/885 | 884, experimental C1/U3 | 884 | 391 | 884 | The available relative relationships were already correct on A1's qualified edges. One correct caudal component did not resolve the two separate cranial components. |

Successful controls s0344 and s1379 illustrate that a local graph can return several correct isolated groups while losing ordinal links between them. The measured production maps were kept. The emitted A1 labels on s1233 and experimental case-specific 844-point output are distinct. The experimental 884-point C1/U3 result is likewise a case-specific result.

| Hypothesis | Evidence | Verdict |
|---|---|---|
| H1 Relative representation | Ideal starts add 169 D28 points. The s1233 and s1372 historical gains are larger. | Local capacity demonstrated. D28 gate missed. |
| H2 Learnability | Only 25/831 qualified D28 graph edges span distinct levels. | Unresolved. No signed estimator fit. |
| H3 Global consistency | All oracle cycles agree by construction. Many components contain only one level. | Formulation verified. Recovery under noisy predictions remains unmeasured. |
| H4 Search versus objective | The MILP matches exhaustive optimization on the focused test. | Cohort comparison remains unmeasured. |
| H5 Complementarity | Existing C1/U3 recovery reproduced. Measured Sacrum and component-wise C1 match at 6,924/8,372 on the detector-held subset. | Whole-map C1 verification remains useful on s1391. The component-level extension added no measured points. |

### 2.5 Files

`tests/test_stage1_landmark_v160.py`, `regression.txt`, `paired_bootstrap.json` and `detector_reproduction.json` contain the tests and diagnostic receipts.

## Decision and limitations

Stop V16.0 at the oracle gate. The evidence suggests that preserving informative signed links across observed levels matters more for this formulation than increasing the discrete solve budget. The result is specific to the prespecified local edge inventory and does not establish that every cluster graph would fail. The graph oracle received correct offsets and, in its ideal condition, an absolute identity for one node in each connected component. Neither is available to a deployed actor.

V14.1 A1 remains the retained research configuration. R2/G0 remains the official method and R2/H0 the scientific reference. C1/U3 remains experimental. The 44 evaluated anatomies retain development exposure and protected confirmation anatomies were not accessed. Phase 1 remains open. Phase 2 remains outside scope. Clinical validation remains `NOT_ESTABLISHED`.
