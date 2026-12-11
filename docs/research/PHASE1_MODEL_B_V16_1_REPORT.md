# Phase 1 Model B V16.1 — Task-aware anatomical representation and observability

## Result

V16.1 tests where the geometry needed for vertebral numbering is lost. The study freezes the measured vertices, J-Long predictions, G0 memberships, A1 maps and V15.5 candidate inventory.

**Anatomically connected edges recovered most of the relative-oracle anchoring deficit at the same edge budget.** The measurement supports the graph topology mechanism under perfect relation evidence. Actor-only numbering remains the archived A1 result.

| Comparison | Criterion | D28 result |
|---|---|---|
| E0 versus V16.0 | Exact graph and oracle reproduction | 3,110 edges, 20,879 correct with measured Sacrum, 32,108 with ideal translations |
| E2 versus E0 | Demonstrate cross-level connectivity under a matched budget | 405 versus 25 qualified cross-level edges, with 3,110 total edges each |
| E2 oracle plus frozen union | +171 completed-ceiling points on at least two anatomies | +254 on four anatomies using measured Sacrum and correct signed offsets. +546 on five with ideal absolute translations. |

## 1. Graph topology — Can local relative evidence carry absolute identity across levels?

`stage1_landmark_v161_graph.py` builds E0–E3 before joining the frozen anatomical ownership.

**Criterion.** Match E0 exactly. Test whether comparable edge budgets can connect more reference-qualified groups and whether the graph oracle adds at least 171 D28 ceiling points across two anatomies over the frozen V15.5 inventory.

### 1.1 Method

- E0 reuses four nearest neighbors by longitudinal position after the archived family-offset correction.
- E1 matches the E0 edge count per anatomy. It first reserves up to 40% for cross-family local connections. Remaining nominations favor cranial and caudal displacements nearest one fitting spacing, between 0.55 and 2.5 fitting spacings. Short links and the E0 inventory fill unused positions.
- E2 uses the same budget, positional limits and local quota. Each cranial and caudal nomination prefers the nearest plausible same-track observation when side and track are known. It uses the E1 distance rule for uncertain-side or cross-track evidence. A missing group is permitted and no edge asserts a known relative level.
- E3 includes all pairs of measured nodes. It gives a control for information discarded by edge selection.
- The relative oracle uses the V16.0 85% level and part agreement and three qualified point minimum. Unaided singletons remain unresolved. A qualified connected component has one canonical relative translation. The measured Sacrum, sealed C1 evidence and ideal translation use the original V16.0 verification unchanged.
- Actor connectivity is counted on every measured graph node. Qualified connectivity uses only the edges with two qualified endpoints. Largest-component measured point support includes all member points for actor components and qualified correct-ownership point support for qualified components.

### 1.2 Setup

| Item | Value |
|---|---|
| Base | `4630abf72c11ab87d768ada48cd904a88dd87795` |
| Slurm graph job | `55209905`, completed in 57 seconds on four CPUs |
| Data | Existing V13.9 J-Long geometry, sealed V14.1 A1, V15.0 offsets, V15.2 C1, V15.5 candidate inventory, and V16.0 graphs |
| Frozen settings | `experiments/multi_anatomy/stage1_model_b_v16_1/protocol.json` |
| Uncertainty | 2,000 paired anatomy bootstrap draws, seed 61 |

Run from the V16.1 checkout on HiPerGator.

```bash
runtime=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
out="$root/stage1-model-b-v16-1-20261210"
sbatch --job-name=sg-v161-graph --time=00:15:00 --output="$out/graph-%j.log" \
  hpg/jobs/stage1_model_b_v16_1.sbatch "$runtime" "$root" "$out" graph
```

All 44 anatomies remain in the comparison. Unavailable reference edges remain unresolved under all arms.

### 1.3 Results

| D28 arm | Measured edges | Qualified same level | Adjacent | Distant | Single-level / all qualified components | Isolated qualified nodes | Sacrum oracle | Ideal oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 3,110 | 806 | 25 | 0 | 108/119 | 9 | 20,879 | 32,108 |
| E1 | 3,110 | 503 | 476 | 2 | 6/37 | 10 | 30,772 | 32,471 |
| E2 | 3,110 | 568 | 403 | 2 | 2/30 | 1 | 31,530 | 32,779 |
| E3 | 30,029 | 913 | 1,889 | 2,340 | 0/28 | 0 | 32,788 | 32,788 |

All D28 oracle columns use 34,023 qualified points. A1 is 30,353, the frozen V15.5 union ceiling is 32,438 and the Perfect Cluster Oracle is 33,509.

| Cohort | Qualified points | E0 Sacrum / ideal | E1 Sacrum / ideal | E2 Sacrum / ideal | E3 Sacrum / ideal |
|---|---:|---:|---:|---:|---:|
| Calibration | 6,268 | 4,478 / 6,007 | 5,963 / 5,963 | 5,913 / 5,913 | 6,007 / 6,007 |
| Retrospective | 14,083 | 7,536 / 12,474 | 11,992 / 12,379 | 12,432 / 12,432 | 12,567 / 12,567 |

**Verdict.** The topology ablation supports improved cross-level connectivity. E2 reaches the prospective ceiling threshold under the relative oracle. Capacity at perfect offsets does not establish performance with estimated relationships.

### 1.4 Reading it

- E0 connected 804/1,285 measured nodes in the largest component per D28 anatomy. E1 and E2 reached 1,285/1,285. After qualification, the largest components held 11,032/32,788 qualified ownership points with E0, 30,511/32,788 with E1 and 32,568/32,788 with E2. E2 connects a higher share of qualified measured support even though E1 has more edges across distinct levels. The paired E2–E0 point-micro gain is +31.31 percentage points with measured Sacrum (95% interval [19.88, 43.45]) and +1.97 with ideal translations ([0.26, 4.68]).
- The E2 net gap from measured Sacrum to ideal start is 1,249 points, down from 11,229 with E0. Most of the remaining net gap is s1123. The E3 dense upper control resolves that anatomy under perfect signed inputs. E3 also independently reproduces the 5,142 qualified pair inventory, including the exact adjacent and distant pair counts reported in V14.1.
- The component-level use of sealed C1 has the same correct point totals as Sacrum alone. The separate original whole-map C1/U3 replay reproduces 7,979/8,372 on its seven held cases and 884/885 on s1391.
- The correct-offset and ideal-translation comparison measures representational capacity. It does not determine whether the additional long-range edges are reliably predictable from measured descriptors.

### 1.5 Files

`graph.csv`, `cohort_graph.csv`, `graph_actor/`, `graph_evaluator/`, `detector_reproduction.json` and `review/figures/graph_connectivity.png`.

## 2. Cluster geometry — What does strict instance matching leave unmeasured?

**Criterion.** Reproduce 507/526 strict D28 matches. Test whether strict matches retain accurate centers and occupied support, and whether those errors associate with numbering quality across anatomies.

### 2.1 Method

[Task-aware Geometric Representativeness and reference hierarchy](../notation.md#task-aware-geometric-representativeness). Associate a predicted cluster with a reference identity only through qualified measured overlap with the same anatomical part, level and side. Require at least three matched vertices and 85% of the cluster's archive-qualified support for descriptor interventions. Tabulate unmatched parts, mixed level ownership, non-target evidence and limited reference support separately.

Use coordinatewise medians and 5–95% intervals in the established `[-X,Y,Z]` anatomical coordinate convention. Report physical-bin coverage and occupancy overlap on a 3 mm grid. Repeat the center comparison with equal weighting of occupied bins for sensitivity to density. Compare dominant principal axes only with at least ten occupied bins and a twofold leading eigenvalue ratio. Reuse the archive's strict matching, fragmentation and merge definitions.

### 2.2 Setup

All measured vertices, original clusters, reference identity maps and A1 labels come from the sealed archives used in §1.2. Run the geometry and review commands in §3.2. The geometric error plots use the original strict-matched intersections and identify the underlying measured-reference denominator.

### 2.3 Results

**Verdict.** D28 reproduced 507/526 strict matches. **238/507 (46.9%)** still had at least 5 mm of median-position displacement relative to their own qualified reconstructed instance. The median was 4.80 mm and the 90th percentile was 12.39 mm. Median occupied-bin coverage was 1.00. Five strict-matched instances had multiple substantial fragments.

| D28 strict-match measurement | Result |
|---|---:|
| Median robust extent ratio, longitudinal / lateral / posterior | 1.51 / 2.25 / 1.79 |
| Median signed center displacement, longitudinal / lateral / posterior (mm) | −0.75 / +0.03 / −0.02 |
| Median signed displacement with equal bin weighting (mm) | −0.65 / +0.01 / −0.12 |
| Median principal-axis angle where identifiable | 28.27° on 227/507 |
| Median displacement distortion, same-level / adjacent-level pairs | 7.81 mm / 6.89 mm |
| Reversed offset-corrected longitudinal order | 0/3,850 resolvable cross-level strict-match pairs |
| Median center error, correctly numbered / incorrectly numbered or unresolved | 4.77 mm on 468 / 5.07 mm on 39 |

Among 11 anatomies containing both strict match outcomes, the paired difference between median errors averaged +3.15 mm for wrong or unresolved numbering. The 95% paired anatomy-bootstrap interval is [0.81, 5.69] mm. The displacement statistic is not interchangeable with a failure detector.

The 750 unqualified D28 nodes break down as 423 with no qualifying target reference, 274 with a majority of known non-target support, 25 with part disagreement, 18 with one or two qualified target measurements and 10 with mixed vertebral ownership. These categories describe the reference coverage and observed ownership. They do not imply that the 423 nodes are false-positive anatomical predictions.

### 2.4 Reading it

- Strict scores describe membership and overlap on measurable instances. A biased cluster center relative to complete or first-hit anatomy can persist after a strict match.
- Differences between numbering-correct and numbering-incorrect clusters are observational. The descriptor intervention in §3 isolates the direct effect of substituting geometry within the existing numbering pipeline.

### 2.5 Files

`clusters.csv`, `relations.csv`, `local_reference_support.csv`, and `review/figures/cluster_geometry.png`.

## 3. Descriptor oracles and integrated comparison — Does more representative geometry help existing reasoning?

**Criterion.** Reproduce D0 at the exact measured indices and on the complete raw and propagated candidate list. Compare replacements using an identical evaluation domain, the frozen Sacrum and the original ranker. Evaluate the 1% damage guard against A1 for diagnostic interpretation only.

### 3.1 Method

| Arm | Geometry fed to the numbering procedure |
|---|---|
| D0 | Original measured cluster |
| D1 | Qualified same-instance measurements contained in that cluster |
| D2 | All qualifying reconstructed measurements of the matched instance |
| D3 | Surface face centers supported by archived geometric first-hit rays |
| D4 | Complete registered anatomical surface faces for the corresponding part and side |

Change median, quantiles and extent only. The original membership, vertex count, semantic probability, reliability input, and provenance remain measured. Rerun the frozen V14.1 candidate generation, S2 ranking with its archived margin, and cautious propagation. This is a fresh diagnostic candidate pool for each descriptor arm, alongside the preserved original A1 and V15.5 inventories. Record identical descriptor substitutions in distinct fragments rather than merging clusters. Keep the original descriptors when the required geometric reference cannot support at least three locations.

Numbering preserves the effective per-cluster reliability computed from the measured cloud before replacing geometry. The integrated comparison selects E2 for its track-link construction and D2 for access to the same reconstructed support. Both were specified before scoring. X0 and X1 use D0, X2 and X3 use D2, and X0/X2 use E0 compared with E2 for X1/X3. Rebuild edges from the supplied geometry and repeat with fixed D0 edges. Both versions use perfect signed relative offsets on qualified edges and the same anchor policy as §1. A fitting-side D4 sensitivity re-estimates geometric statistics on the original training anatomies while fixing the S2 coefficients, confidence margin and measured Sacrum bias correction.

### 3.2 Setup

The final CPU job `55214679` completed in 3 minutes 9 seconds with exit 0 and reused the verified surface arrays and frozen bandwidth audit. The original A1 maps and all raw and completed candidate assignments were reproduced at each measured vertex. The 191 numbering and graph tests passed.

```bash
sbatch --job-name=sg-v161-study --time=00:25:00 --output="$out/study-%j.log" \
  hpg/jobs/stage1_model_b_v16_1.sbatch "$runtime" "$root" "$out" study
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m unittest discover -s tests -p 'test_stage1_landmark_v1*.py'
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  experiments/multi_anatomy/stage1_model_b_v16_1/review.py "$root" "$out" package
```

### 3.3 Results

**Verdict.** All four reference-derived descriptor interventions reduced D28 selected accuracy under the original priors. D3 increased the completed ceiling by 316 points over D0 while decreasing correct selected points by 2,832, indicating a decision bottleneck even when better geometric information is supplied.

| D28 arm | Correct / assigned | Raw / completed ceiling | Gain / damage against A1 | Strict numbered |
|---|---:|---:|---:|---:|
| D0 | 30,353 / 32,568 | 31,378 / 31,937 | 0 / 0 | 468 |
| D1 | 29,276 / 31,985 | 31,259 / 31,526 | 688 / 1,765 | 456 |
| D2 | 29,448 / 31,515 | 30,775 / 31,367 | 789 / 1,694 | 461 |
| D3 | 27,521 / 31,212 | 31,894 / 32,253 | 370 / 3,202 | 431 |
| D4 | 26,793 / 31,856 | 31,283 / 31,621 | 601 / 4,161 | 424 |

D28 has 34,023 qualified points. Each arm replaced 527/1,285 descriptors. Eight reference instances had multiple fragments modified per arm. All four damage rates exceed 1% of the 30,353 originally correct A1 points. Calibration D0–D4 selected counts are 5,928, 6,083, 6,082, 6,072 and 6,085 out of 6,268. Retrospective D0–D4 selected counts are 11,609, 11,308, 11,445, 11,829 and 11,275 out of 14,083. Retrospective D3 damages 269/11,609 (2.3%) A1-correct points.

The D4 matched-prior diagnostic increases D28 correct points from 26,793 to 29,740 and the completed ceiling from 31,621 to 32,298. It still trails D0 by 613 emitted points and damages 2,062/30,353 (6.79%) A1-correct labels. This demonstrates a real distribution-mismatch effect while retaining a downstream selection and preservation limitation. Matched-prior D4 yields 6,077/6,268 calibration and 11,052/14,083 retrospective. Every D28 prior uses 21 original fitting anatomies. The historical priors use D28 only.

| D28 arm | Recomputed edges, Sacrum / ideal | Fixed D0 edges, Sacrum / ideal |
|---|---:|---:|
| X0 E0/D0 | 20,879 / 32,108 | 20,879 / 32,108 |
| X1 E2/D0 | 31,530 / 32,779 | 31,530 / 32,779 |
| X2 E0/D2 | 21,819 / 32,428 | 21,685 / 32,108 |
| X3 E2/D2 | 32,164 / 32,686 | 31,530 / 32,779 |

Holding E2 edges fixed, changing D0 to D2 scores identically in aggregate under both anchors. Recomputing edges after D2 rises by 634 measured-Sacrum correct points with E2 and drops by 93 ideal-anchor points. The arithmetic interaction on measured Sacrum is −306 points when rebuilding edges and −806 when keeping edges fixed. This does not support a synergistic geometry intervention. All four conditions use oracle offsets and share the same measured point domain.

### 3.4 Reading it

- Improved graph topology is evaluated under perfect signed relationships. Descriptor oracles use real measured identities only to select geometric samples. The existing reasoning still has to infer the output level.
- X2 and X3 compare changing positions and extents under an identical oracle assumption. The fixed-edge run holds the qualified relative grouping fixed to isolate the remaining changes in anchor compatibility.
- Full-surface statistics live on a different observation distribution from those of a partial posterior scan. The separate fitting-side result checks geometric prior mismatch without changing the existing ranker.

### 3.5 Files

`descriptor.csv`, `integrated.csv`, `matched_descriptor.csv`, `geometry_evaluator/`, and `geometry_maps_evaluator/`.

## 4. Scan geometry and clustering stability — Where is support lost?

**Criterion.** Track physically sampled geometry from the registered bone surface to the frozen measured clusters. Check whether retention and center displacement show where the first measurable loss occurs.

### 4.1 Method

- Use the 44 V15.0 frame audits and SHA-verified registered mask, semantic subregions, native-to-robot registration and R1 geometric first-hit archive. Sample exposed faces of the processed 1.5 mm bone mask. Every face center represents the same 2.25 mm² of voxel-grid surface. Use the archived anatomical label, subregion transfer and midline deadband to identify lumbar parts and sides.
- Map a first hit to its nearest face center with the same anatomical identity within 1.5 mm. Deduplicate face observations. Report complete and visible face counts and occupied 3 mm bin counts separately. This is geometric first-hit evidence at recorded probe poses.
- Measure the intersection of qualified Model A, correctly classified Model B and clustered G0 bins with the first-hit bins for the same reference instance. Report their separate point denominators. The TP–SAP proximity analysis uses a declared local reference proxy within 5 mm of the adjacent same-level annotated part, never a clinician-provided landmark.
- Compare unique surface faces supplied by each lane. On the V14.5 replays, reuse stable archive voxel correspondence to measure bin coverage and median bias against the complete archived measured support of the same instance. The comparisons reuse recorded station counts and prior evaluator score receipts.
- Reuse G0 at bandwidth factors 0.8, 1.0 and 1.2 with the existing probabilities and embeddings on ten diagnostic or successful cases. Recover same-vertex membership overlap and one-to-one maximum-IoU correspondence. Compare split and merge counts, matched center drift, strict recovery and the Perfect Cluster Oracle. Do not use these results to choose a decoder.

### 4.2 Setup

The V14.4/V14.5 replay archives and V15.0 observability archive are under the shared artifact root in §1.2. Provenance for each anatomy includes the checkpoint, registration, pose, source cloud, and first-hit digests. The geometry and review commands are in §3.2.

### 4.3 Results

**Verdict.** Under the registered simulator first-hit proxy, the largest loss of anatomical surface support and the largest median center drift occur before reconstruction. Model A then recovers about 61% of the visible D28 bins. Semantic and cluster retention cause smaller aggregate losses under the same denominator.

| Cohort | Complete / hit voxel faces | Complete bins | Geometric first-hit bins | Model A in visible bins | Model B correct part | G0 retained |
|---|---:|---:|---:|---:|---:|---:|
| D28 | 268,206 / 53,649 | 68,726 | 20,055 | 12,208 | 12,045 | 12,005 |
| Calibration | 40,099 / 9,379 | 10,266 | 3,486 | 2,136 | 2,099 | 2,089 |
| Retrospective | 114,229 / 23,468 | 29,329 | 8,845 | 5,166 | 4,975 | 4,945 |

These totals sum per-instance supports and exclude Sacrum, which has no G0 partitions. Of 661 D28 lumbar processed surfaces, 588 have registered first-hit support and 560 have corresponding qualified reconstruction. The median displacement between complete-surface and first-hit centers is 6.37 mm on 588 identities. The first-hit-to-measured displacement is 1.37 mm on 560 identities. The medians are zero for measured-to-semantic and semantic-to-cluster retention. These are stage-specific paired medians, not additive causal effects.

The bandwidth variants retain the frozen semantic representation. For s0727, the Perfect Cluster Oracle is 630, 623 and 599 points at factors 0.8, 1.0 and 1.2. For s1395 the values are 830, 783 and 767. Baseline 1.0 exactly reproduces the sealed G0 membership on the ten pilot anatomies. These variations show sensitivity to instance decoding, with no basis here to select a new bandwidth from exposed numbering results.

The archive has 37,405 synchronized frames from 40,260 attempted stations. The image-plane normal has a median angle of 6.09° to the native lateral axis, with a maximum of 41.48°. The distinguishable lane contributions include 37,650/53,649 (70.2%) D28 first-hit lumbar faces seen in only one lane. Later stages retain 33,394/34,023 correctly classified qualified reconstructed points, of which 33,226 belong to a G0 cluster. The remaining 629 part errors and 168 semantic-correct points without cluster membership use reconstructed point denominators.

| V14.5 replay case | Supplement, attempted / valid stations | Comparable measured bins, initial → updated | Correct labels on shared initial raw-return domain |
|---|---|---:|---:|
| s0703 | Ordinary 32 / 32 | 556 → 561 of 672 | 8,883 → 8,899 of 9,683 |
| s0703 | Targeted 32 / 29 | 556 → 556 of 672 | 8,883 → 91 of 9,683 |
| s1123 | Either 0 / 0 | 374 → 374 of 527 | 947 → 947 of 4,413 |
| s1372 | Ordinary 32 / 29 | 439 → 444 of 528 | 9 → 5 of 6,473 |
| s1372 | Targeted 32 / 26 | 439 → 442 of 528 | 9 → 5 of 6,473 |
| s1233 | Ordinary 32 / 31 | 560 → 562 of 640 | 6,314 → 6,793 of 9,346 |
| s1233 | Targeted 32 / 31 | 560 → 563 of 640 | 6,314 → 6,319 of 9,346 |

On s0703, the targeted replay changes 254 shared-voxel semantic labels, including 102 on unchanged XYZ away from added observations. The inherited V14.5 test that fixes the anchor edge leaves the wrong top numbering candidate in place. This localizes the first measured instability upstream of numbering, with downstream interpretation amplifying it. The raw-return scores above have their own denominators and should be read only within each paired replay.

### 4.4 Reading it

- First-hit coverage measures a surface sample supported by recorded simulator rays. The archive cannot establish acoustic detectability for each face or clinical visibility.
- Acquisition coverage, correct part recognition, and instance membership each use explicit denominators. Their percentages describe different stages.
- V14.5 replay changes are comparisons within existing scans. They can show stage instability on shared observed voxels but cannot establish prospective improvement from an acquisition policy.

### 4.5 Files

`scan_archive.json`, `information_loss.csv`, `lanes.csv`, `local_reference_support.csv`, `bandwidth.csv`, and `archived_replays.csv`.

## 5. Failure attribution and decision

| Anatomy | Archived A1 / qualified | Case-specific measured outcome | Frozen V15.5 ceiling | E2 Sacrum / ideal oracle | Descriptor interpretation and earliest measured bottleneck |
|---|---:|---:|---:|---:|---|
| s0727 | 548 / 765 | 548 | 551 | 444 / 444 | Only 318/739 first-hit bins reached the reconstructed qualified domain. Broader geometric descriptors changed at most five correct points. |
| s1395 | 673 / 916 | 673 | 748 | 443 / 443 | D1 raises the diagnostic output to 748. Only 342/598 first-hit bins are reconstructed, and decoder scale strongly changes the cluster ceiling. |
| s1372 | 104 / 1,168 | 104 | 548 | 886 / 886 | First-hit descriptors give 357. Correct relative relationships recover up to 951 with E1 links. Scan and reconstruction leave 452/758 visible bins available. |
| s1233 | 770 / 1,443 | 844 with the earlier expanded-search control | 849 | 1,209 / 1,209 | D1–D4 fall below A1, while correct relative relationships recover 1,209. The measurable bottleneck is downstream grouping. |
| s1405 | 763 / 1,436 | 763 | 896 | 1,047 / 1,047 | Contamination removal using D1 raises the output to 852. D2 lowers it to 573. Offset connectivity has room to help independently of lost visible bins. |
| s1123 | 368 / 1,125 | 368 | 815 | 0 / 1,107 | E2 supplies near-complete grouping under ideal translations, but the frozen Sacrum rule selects an incorrect start on the 14-node component and abstains on the two-node component. Dense E3 joins all 16 into a span of four relative steps, leaving one legal L1–L5 translation. |
| s1391 | 0 / 885 | 884 with the original experimental C1/U3 | 884 | 884 / 884 | Every descriptor rerun remains at zero. The absolute-identity mechanism is recoverable with C1/U3 or correctly connected relative evidence. |
| s0703 | 1,468 / 1,575 | Archived replay has a separate matched observation domain | 1,556 | 1,551 / 1,551 | The replay shows semantic and grouping changes on shared support before the large numbering regression. D2 reaches 1,556 correct points. Both D3 and D4 fall to zero under the frozen priors. |

| Hypothesis | Controlled comparison and potential falsifier | Evidence and verdict |
|---|---|---|
| A · Graph topology limits useful anatomical reasoning | E0 versus equally sized E1/E2. Little cross-level connectivity or unchanged oracle bounds would contradict it. | **Supported.** E2 adds 380 qualified cross-level edges and recovers +10,651 D28 points in the standalone Sacrum oracle. |
| B · Correcting geometric descriptors alone improves numbering | D1–D4 versus exact D0. A ceiling or selection gain with preservation would support a direct improvement. | **Unsupported as an isolated D28 intervention.** D3 expands the candidate ceiling within the existing numbering pipeline, while the selected map loses accuracy and damages previously correct labels. |
| C · Strict matching leaves task-relevant geometric distortion | Compare strict-matched cluster shape with same-identity qualified measured geometry. Little displacement and consistent local offsets would contradict it. | **Supported as a geometric observation.** The positions and extents differ substantially. Its causal impact depends on the assignment and reasoning stages. |
| D · Acquisition and reconstruction cause the dominant surface loss | Trace the same instance through the reference stages. Greater drops downstream would overturn the finding. | **Supported under the simulator proxy.** The first-hit step has the largest loss and the largest median position shift. Reconstruction misses a further 7,847/20,055 first-hit bins. |
| E · Additional scans can supply useful evidence without reconstructing all anatomy | Compare complementary lanes and matched attempts. More frames with no new task evidence or unstable existing labels would weaken the inference. | **Geometric complementarity supported.** The replay outcomes do not establish a safe numbering benefit from adding views. |

**Recommended next component: relative relationship estimation on the E2 graph.** The connected topology has a demonstrated ceiling under correct signed offsets. The next discriminating experiment is to test whether those cross-level relations can be estimated without reference identities on the established anatomy folds, with fixed S2 and absolute-anchor controls. Accurate relative grouping does not guarantee that the remaining anchor ambiguity can be resolved.

The review contains an offline 44-case 3D viewer with actor and evaluator payloads, preserved measured vertex indices, and archived provenance. The Chromium smoke test verifies case selection, evaluator loading, graph and geometry overlays, and exact viewer vertex alignment on s1405 and s1391. The retained A1 output has no new damage relative to itself. Its existing R2/G0 preservation comparison remains separate, with 904/28,358 (3.19%) correct D28 labels damaged. Two successful controls, s0344 and s1379, retain their exact A1 measured maps.

The first geometry job, `55213018`, stopped before scoring because it read the coordinate convention from the wrong archived configuration. Job `55213614` supplied reusable surface and scale evidence. Its preliminary descriptor comparisons allowed geometry-dependent reliability to change and are superseded by job `55214679`, which freezes that quantity. The related queued matched-prior job `55214301` was cancelled before producing evaluation results.

V14.1 A1 remains the retained research configuration. R2/G0 remains the official method. R2/H0 remains the scientific reference and C1/U3 remains experimental. All 44 anatomies retain development exposure. Phase 1 remains open. Phase 2 remains outside scope. Clinical validation is `NOT_ESTABLISHED`.
