# V14.5 anatomical map stability audit

Seven exposed anatomies replayed archived ultrasound observations through the frozen J-Long and V14.1 A1 pipeline. The audit varied only which measured returns were available and separated errors in the map from changes in the map.

## Result

**The catastrophic s0703 update occurred at absolute numbering selection. Semantic recognition and clustering had already changed, but the updated candidate pool still contained a nearly correct numbering with the same selected Sacrum region.**

| Evidence | Measured result | Supported interpretation |
|---|---|---|
| s0703 targeted replay | 1,194 → 9 correct of 1,265 shared qualified voxels. An existing candidate reached 1,237/1,265. | An upstream observation change reached the ranker as competing absolute identities. Selection amplified it into an almost global shift. |
| s1123 controlled restoration | 678 → 0 correct of 876 shared qualified voxels after restoring 29 valid frames. | Region switching can cause a separate failure. Correctness also collapsed in the small-segment sequence with a different change in anchor and candidates. |
| s1391 full replay | 0/885 correct. The rank-15 candidate reached 884/885. | A stable edge and stable numbering under perturbation can coexist with almost entirely wrong absolute labels. |

**Recommendation A.** Investigate incremental map consistency before another adaptive replay campaign. Use B as a separate diagnostic for persistent absolute ambiguity, particularly measured L5–S1 transition evidence. A consistent update alone would preserve an already wrong map such as s1391. The measured failures give a concrete reason to defer C as the next action. No update rule or transition detector was implemented.

## 1. Replay verification — Did the archived maps and scoring reproduce?

`workflows/multi_anatomy/stage1_landmark_v145.py` recomputes D0–D3 for the five V14.4 cases and D3 for the two controls.

**Criterion.** Archived actor arrays, candidate maps, and score domains should agree exactly wherever equivalent source files are available.

### 1.1 Method

D0 uses the original initial stations. D1 and D2 use the archived ordinary and targeted station requests, including attempted stations that failed to return a frame. D3 uses all archived stations. Identical requested sets share one reconstruction. The pipeline receives only each variant's revealed Model A returns. Fusion uses the archived 1.5 mm voxel grid and measured representatives.

Pairwise comparisons intersect stable raw return IDs before computing either domain. Raw-return scores count repeat observations. Unique-voxel scores count each shared archive voxel once. For each replay vertex, all contributing return IDs must map to a single full-archive voxel, with a one-to-one map between replay vertices and those full-archive voxel IDs. Both domains apply the unchanged evaluator qualification and ownership at the corresponding archive voxel. A replay can select a different measured representative inside that voxel. This audit verifies observation correspondence and inherits the archived qualification rather than requalifying each representative independently.

Actors were sealed before loading each case's references. The replay case assignments, matching thresholds, request masks, checkpoint, S1 correction, grouped fitting priors, relative and absolute candidate generators, S2 ranker, and cautious propagation stayed fixed.

### 1.2 Setup

| Item | Value |
|---|---|
| Base revision | `bd6698f147a5dcd648b29a0b127f0eaef5de55b9` |
| Slurm execution | `54726607`, `anest-dept`, 4 CPUs, exit `0:0`, elapsed 1m35s |
| Runtime | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime`, pinned SonoGym CPU wrapper |
| Observation bank | V13.4-B inventory and V14.4 request, actor and evaluator receipts |
| Frozen full-scan comparison | V13.9 J-Long graph directory predictions and V14.2 B0/A1 pool and final labels |
| D28 cases | s0703, s1123, s1391. Controls s1267 and s1373, previously successful full-map development cases. |
| Retrospective cases | s1372 and s1233, pre-existing V14.4 replay cases |
| Reproduction | Run from the V14.5 checkout. Use a fresh output directory to rerun numerical work. |

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime=${root}-runtime
out=$root/artifacts/stage1-model-b-v14-5-20261208
sbatch --output="$out/v145_%j.log" experiments/multi_anatomy/stage1_model_b_v14_5/audit.sbatch "$runtime" "$root/artifacts" "$out"
# After the job completes
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m experiments.multi_anatomy.stage1_model_b_v14_5.summarize "$out"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m experiments.multi_anatomy.stage1_model_b_v14_5.review "$out"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py'
```

All seven cases completed. The 20 archived arm results include duplicated observation sets at zero additional cost on s1123. The two controls add two full maps, and the controlled sequences add 20 variants. Altogether, 42 maps represent 40 unique observation inventories.

### 1.3 Results

The 20 replay arms reproduced every archived actor array, the selected anchor, the raw qualification and truth arrays, and the raw score counts. All seven full replays additionally matched V13.9 measured XYZ, vertex indices, semantic predictions, probabilities, embeddings, and memberships exactly. Ordered A1 raw and completed candidate maps, S2 features and scores, and the emitted labels matched the compatible V14.2 archive for all seven cases. V14.4 partial actors did not archive probabilities or candidate maps. Those traces are newly computed from the reproduced observations.

Each four-count column below uses one fixed D0 denominator in the order D0, D1, D2, D3. The last column uses all D3 qualified voxels.

| Anatomy | Shared qualified raw returns | Correct raw returns across D0–D3 | Shared qualified voxels | Correct voxels across D0–D3 | All D3 unique voxels correct |
|---|---:|---|---:|---|---:|
| s0703 | 9,683 | 8,883 / 8,899 / 91 / 8,982 | 1,265 | 1,194 / 1,196 / 9 / 1,211 | 1,468/1,575 |
| s1123 | 4,413 | 947 / 947 / 947 / 1,771 | 786 | 109 / 109 / 109 / 276 | 368/1,125 |
| s1391 | 6,957 | 4 / 0 / 4 / 0 | 752 | 1 / 0 / 1 / 0 | 0/885 |
| s1372 | 6,473 | 9 / 5 / 5 / 623 | 942 | 4 / 3 / 3 / 91 | 104/1,168 |
| s1233 | 9,346 | 6,314 / 6,793 / 6,319 / 5,766 | 1,263 | 917 / 1,002 / 790 / 679 | 770/1,443 |

**Verdict.** Exact reproduction on the matched archived fields and scoring domains.

### 1.4 Reading it

- s1233 D2 improved the raw-return count by five while losing 127 correct unique voxels on the same initial measurements. Repeat observations weight the two domains differently.
- Full D3 scores above are case-level diagnostics. The raw counts cannot be compared directly with D28 fused-point benchmark accuracy.

### 1.5 Files

`cases/<anatomy>/actor/freeze.json` holds source, per-map, and transition digests and the exact archive comparison. `cases/<anatomy>/evaluation.json` holds blinded-then-scored counts. `SHA256SUMS` indexes package contents.

## 2. Stage attribution — Where did the replay changes become numbering errors?

**Criterion.** Attribution requires verified correspondence, stage measurements, and evaluator evidence of a real error. No absolute pass threshold is applied to perturbations.

### 2.1 Method

Compare shared-voxel representative displacement and centroid change, semantic probabilities and embeddings, and raw and corrected Sacrum regions. Match clusters by a maximum-overlap one-to-one assignment over identical shared archive voxels. Record split and merge edges with four or more shared voxels and at least 10% of the corresponding cluster's shared support. Compare track slots and same-group pairs on matched, jointly numbered clusters. Export per-candidate utility and all nine score contributions. Candidate-pool Oracles choose one existing candidate each on raw or single-candidate completed maps. The Perfect Oracle assigns the majority qualified level separately to each frozen cluster.

For s0703 only, rescore the exact D2 admitted inventory and fixed D2 descriptors with the D0 or D2 corrected longitudinal edge. Hold candidate membership and all precomputed completed maps constant. This tests edge-dependent ordering within D2. It cannot isolate changes to anchor-dependent candidate admission, the measured midline, or an independent effect of individual network layers.

### 2.2 Setup

Use the stage 1 snapshots and the same fold-specific S2 coefficients. A far shared voxel is more than 15 mm from all newly added or removed measured returns and retains the exact representative XYZ. The distance is a fixed diagnostic definition. It is not a decision threshold. Archived V14.1 qualified Sacrum edge measurements remain evaluator-only.

### 2.3 Results

| Anatomy and comparison | Reconstruction | Semantic | Clustering | Anchor | Relative grouping | Absolute numbering | Earliest observed instability | Dominant error mechanism |
|---|---|---|---|---|---|---|---|---|
| s0703 D0 → D2 | +29 frames, +4,300 returns, +552 voxels, zero new qualified target returns | 254 classes changed, including 102 unchanged-XYZ far voxels | 3 splits, 5 merges, 4 matched track changes | −78.64 → −80.47 mm, same selected region | 0.889 matched same-group Jaccard | 17 of 18 matched jointly numbered clusters shifted −1, 1 unchanged | Added non-target/uncertain geometry, followed by scene-wide prediction change | S2 chose the shifted map over an admitted near-correct alternative |
| s1123 D0 → D2; lane restoration | No D2 request. Separately, +29 frames from removed to half-restored lane | No D2 change. 475 class changes on restoration | No D2 change. Cluster correspondence changes on restoration | D0 single valid corrected edge. Restoration selected a different region, −88.05 → +24.14 mm | Stable D0→D2. Jaccard 0.259 and mixed shifts on restoration | 947/4,413 unchanged in D2, then 678 → 0 of 876 shared voxels in the controlled contrast | D0 trigger missed poor numbering. Restoration changes begin in measured evidence. | Initial scarce candidate evidence and missed trigger. In the lane sequence, region switching and ranking amplify upstream changes. |
| s1391 D0 → D3 | +170 frames, +19,861 returns, +2,091 voxels | 986 class changes | 7 splits, 7 merges | −70.83 → −70.71 mm, only one qualified anchor | 1.000 matched same-group Jaccard | 0/885 full voxels correct; existing completed map 884/885 | Absolute misidentification already present in D0 | Persistent wrong absolute start despite sufficient candidate support |
| s1372 D0 → D3 | +253 frames, expanded support | 1,799 class changes | 16 splits, 20 merges | −45.50 → −46.22 mm | 1.000 on jointly numbered matched subset. Full best vs winner disagrees on 40 shared-cluster pairs. | 104/1,168 full voxels correct; existing completed map 548/1,168 | Partial-map error already present. Observed geometry, classes and memberships change on update. | Candidate availability and recognition both limit recovery. Same-group stability on the restricted subset does not establish full grouping correctness. |
| s1233 D0 → D2 | +31 frames, 67 new qualified returns | 243 class changes | 2 splits, 2 merges | −84.09 → −61.39 mm, qualified support expands from four to ten lanes | 0.488 matched same-group Jaccard | 329 previously correct unique voxels damaged; 202 gained | Measured coverage change, then semantic and membership change | Relative association and coverage change. Gains in repeated returns mask damage on unique voxels. |

Split and merge counts describe support correspondence, including clusters outside evaluated target regions. They are not automatically segmentation errors.

| Anatomy / arm | Correct unique voxels | Raw pool Oracle | Completed pool Oracle | Perfect Oracle | Rank of best completed candidate |
|---|---:|---:|---:|---:|---:|
| s0703 / D2 | 9/1,265 | 1,235 | 1,237 | 1,239 | 8 |
| s1123 / D0 | 109/786 | 109 | 180 | 771 | 4 |
| s1123 / D3 | 368/1,125 | 128 | 437 | 1,111 | 16 |
| s1391 / D3 | 0/885 | 884 | 884 | 884 | 15 |
| s1372 / D3 | 104/1,168 | 506 | 548 | 1,077 | 8 |
| s1233 / D2 | 795/1,269 | 680 | 872 | 1,169 | 17 |
| s1233 / D3 | 770/1,443 | 681 | 836 | 1,337 | 11 |

The table uses each actor's actual emitted map and a separate single-candidate completed comparison. In s1123 D3 the selected raw candidate scored zero and cautious propagation recovered 368 unique voxels. The s0703 D2 and s1391 D3 winners still score 9 and 0 after propagation.

| S2 feature | s0703 D2 winner minus best contribution | s1391 D3 winner minus best contribution |
|---|---:|---:|
| Ordinal | 0.000 | 0.000 |
| Same level | −0.074 | +0.076 |
| Coverage | +0.024 | +0.135 |
| Observations | +0.048 | +0.291 |
| Spacing | −0.018 | +0.006 |
| Absolute | +0.328 | −0.113 |
| Unexplained caudal | +0.237 | 0.000 |
| Internal missing | 0.000 | 0.000 |
| Absolute start alternatives | 0.000 | 0.000 |
| **Total score difference** | **+0.544** | **+0.397** |

**Verdict.** Measured instability has multiple mechanisms. Candidate ranking is the final amplifier at s0703 and accounts for the persistent s1391 failure. The s1123 controlled restoration also demonstrates selection of a different Sacrum region.

### 2.4 Reading it

- **s0703.** The selected Sacrum core expanded from 1,119 to 1,762 voxels and kept 1,109 of its original voxels. The S1-corrected edge moved 1.83 mm and retained its three stable profiles. Measured centroid moved 3.21 mm, 127 of 10,360 shared representatives moved, and 102 of 6,627 unchanged-XYZ far voxels changed semantic class. J-Long centers each full scene, uses local radius neighborhoods, and pools global mean and maximum features. These provide routes for nonlocal changes. This audit cannot separate their individual causal contributions.
- **s0703.** All 19 shared raw clusters between the D2 winner and best completed candidate differ by one level with identical pair grouping on that shared set. The frozen ranker weights absolute and unexplained caudal evidence in favor of the wrong candidate. Fixing the D0 edge leaves the D2 winner and its 9/1,265 correct unchanged. The correct numbering was available without collecting more evidence. A continuity check could be relevant to this update.
- **s0703.** The V14.4 figure 8,862 counts a numerical delta of −1 with unresolved encoded as zero. Among the 8,883 previously correct raw returns, 8,599 received a new numbered level exactly one lower, two received a numbered level two lower, and 282 became unresolved. Of the 282 unresolved returns, 263 were originally L1. The archived accuracy and damage counts are unchanged.
- **s1123.** D0 had one qualified corrected edge, three agreeing profiles, and no detected shared-group absolute competitor. The original measured edge was −93.98 mm, near the full-archive evaluator edge −93.87 mm. S1 moved the D0 estimate to −112.48 mm. D0 had insufficient candidate availability to recover the majority of measured targets, despite Perfect Oracle 771/786. Full replay selected a −89.68 mm alternative, while the original maximum-support region yielded corrected +24.10 mm. At half-lane restoration, switching to corrected +24.14 mm coincided with losing all 678 correct comparable voxels. The segment halfway map collapsed while using the same edge as the full map, showing why holding a region alone is insufficient. Independent transition evidence could help test the anchor discrepancy. Further acquisition by itself increased and decreased accuracy in this archive.
- **s1391.** A correct map already existed at every scan inventory. The full winner and near-perfect alternative use the same anchor. Twelve of 13 shared raw clusters differ by one level, as do 15 of 16 shared completed clusters. Observation and coverage rewards outweigh stronger absolute evidence for the right alternative. Temporal stability or repeating a similar acquisition would leave the underlying ambiguity unresolved. Independent transition evidence is a more relevant hypothesis here.
- **s1372.** The near-stable edge with a 548/1,168 completed Oracle and 1,077/1,168 Perfect Oracle leaves both a 444-point selection gap and a 529-point candidate-availability gap. More measured evidence from D0 to D3 helped somewhat. Direct anchor evidence alone cannot resolve the observed association disagreements.
- **s1233.** A more cranial edge coexisted with lower common unique-voxel accuracy. On D3 the winner and best completed candidate give all 22 shared raw clusters the same absolute levels. They disagree about additional membership and coverage. Stable integration of evidence about groups is a more direct follow-up than changing the absolute anchor alone.

### 2.5 Files

`cases/<anatomy>/actor/*.json` records region supports, confidence, lanes, thresholds, tracks, relative alignments, descriptors and nine ranker terms. The paired actor NPZ files contain exact raw IDs, both fused indices, and both predictions. Evaluator folders contain the separate qualification masks and scores. `stability_summary.json` records winner/alternative comparisons and the interpretation of the s0703 shift count.

## 3. Controlled removal, restoration and error indicators — Is catastrophic sensitivity repeatable?

**Criterion.** Compare the same qualified observations and record whether failure recurs. Anchor and rank indicators are descriptive. No cutoff, calibration or detector is fitted.

### 3.1 Method

On each of the five D28 cases, select the most central viable lane by absolute planned lateral position and deterministic station order. For the segment sequence remove a contiguous window of 12 planned longitudinal stations from that lane, maximizing valid returns and breaking ties toward the middle. For the lane sequence remove the entire lane. Restore the corresponding first longitudinal half, then the full archive. These rules use planned acquisition and validity, independent of evaluator correctness. The sequences repeat no Model A inference. They are two nonbaseline sequences per anatomy.

### 3.2 Setup

The assessment uses five full scans, 20 nested observation variants, and 20 ordered restoration steps. The two controls use the same frozen grouped fitting settings as their full scans. Indicator correlations pool 40 distinct measured inventories over seven anatomies, removing exact request duplicates. These repeated measurements are descriptive rather than independent samples.

### 3.3 Results

These are all observed unique qualified voxel counts for each inventory. The matched step comparisons are stored separately.

| Anatomy | Full archive | Segment removed | Segment half restored | Lane removed | Lane half restored |
|---|---:|---:|---:|---:|---:|
| s0703 | 1,468/1,575 | 1,349/1,561 | 1,355/1,571 | 1,315/1,532 | 1,316/1,532 |
| s1123 | 368/1,125 | 73/1,114 | 0/1,125 | 678/876 | 0/968 |
| s1391 | 0/885 | 0/885 | 0/885 | 1/870 | 0/870 |
| s1267 | 1,552/1,568 | 1,439/1,560 | 1,434/1,560 | 1,353/1,480 | 1,462/1,480 |
| s1373 | 1,301/1,358 | 1,300/1,357 | 1,301/1,357 | 1,286/1,338 | 1,276/1,338 |

For s1123, restoring six stations to the removed segment lost all 344 correct raw returns and all 73 correct unique voxels on the shared domain. Half-lane restoration lost all 3,811 correct raw returns and 678 correct unique voxels on shared support. Continuing to full acquisition recovered 361 of the 968 shared half-lane voxels. For s0703 neither new removal sequence recreated the near-total one-level failure, though matched coverage losses still occurred. The two successful controls retained 100% same-group Jaccard on matched, jointly numbered clusters in the controlled restoration steps, while some originally correct points became unresolved.

| Actor-visible indicator | Spearman correlation with unique-voxel error |
|---|---:|
| Spread across qualified anchor candidates | −0.032 |
| Top-two raw score margin | +0.279 |
| Number of competing absolute identities | +0.143 |
| Maximum relative disagreement among sufficiently overlapping candidates | +0.178 |
| Changed fraction of shared labels over a restoration step | +0.246 |

The stepwise changed-label fraction had −0.179 correlation with accuracy loss across the 20 restoration steps. It flags movement, including beneficial changes.

**Verdict.** A catastrophic update recurred on s1123, through a different mechanism from s0703. Systematic failure remained nearly invariant on s1391. The tested observables do not support treating map stability, score margin, or anchor stability as a correctness check.

### 3.4 Reading it

- s1391 achieved at most 1 correct unique voxel across its five full/removal/restoration variants. Its corrected edge ranged only from −70.71 to −70.46 mm there. Segment removal changed 224 semantic classes but added zero correct labels and left all 8,035 still-numbered shared returns at their original identities.
- A small margin accompanied the s0703 failure, 0.00146 versus 0.06744 in D0. s1267 remained at 1,439/1,560 correct with margin 0.00235. s1123 D0 had margin 0.32531 with only 109/786 correct. Raw gap scales also differ by fitted fold.
- The two control anatomies and the five diagnostic cases were selected for diagnosis within previously exposed data. These runs cannot estimate an independent population failure rate.

### 3.5 Files

`review/index_actor.html` and `review/index_evaluator.html` open physically separate measured map viewers. The changed-level layers show only measurements present in both variants, with exact XYZ recovered from the actor NPZ arrays. The review exporter verifies the decoded coordinate arrays. Native Chromium was outside this audit because the renderer was reused. `unittest.log` records 330 passing tests, including the four correspondence and denominator tests.

V14.1 A1 remains the research configuration, R2/G0 the official retained method, and R2/H0 the scientific reference. Phase 1 stays open. Clinical validation remains `NOT_ESTABLISHED`.
