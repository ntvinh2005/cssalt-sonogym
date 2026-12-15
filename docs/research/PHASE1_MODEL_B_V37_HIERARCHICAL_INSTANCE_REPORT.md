# Phase 1 Model B V37 · Hierarchical vertebral instances and center voting

**Decision. NO-GO for expanded head training or replacement of E2 on this evidence.** Correct whole-vertebra grouping of the incumbent part instances exposed **2,045 net additional lumbar bins across 17 anatomies** with the measured Sacrum route. The learned heads improved several cross-part pair scores, then produced too many incomplete vertebral groups for the frozen numbering procedure. E2 recovered 25/35 held vertebrae at IoU 0.50, compared with 20/35 for the embedding and 16/35 for each vote head. Every learned arm emitted the frozen E3 level map on its own representation. The safeguarded output remains V34 at **23,272/28,138 (82.71%)**.

## 1. Historical implementation and scope

V6 already learned a 16-dimensional anonymous vertebral embedding, including cross-part and disconnected positives and nearby cross-owner negatives. Its overfit recovered 5/5 vertebrae. All five learned checkpoints recovered 0/15 retrospective instances at IoU 0.50, while the geometry and semantic foreground control recovered 8/15. V6.1 region geometry recovered 9/15. V6.2's fixed part-dependent longitudinal correction recovered 11/15 and reduced SAP ownership recall. V9 learned instance supervision separately by part. V9.1 already implemented a frozen-feature MLP that regressed 3D center displacements using Smooth L1 for **part-instance** targets. V37 extends that displacement principle to shared, measured **whole-vertebra** centers. It explicitly tests 1D against 3D and uses the existing graph as the actual control. [V6](PHASE1_MODEL_B_V6_REPORT.md) · [V6.1](PHASE1_MODEL_B_V6_1_REPORT.md) · [V6.2](PHASE1_MODEL_B_V6_2_REPORT.md) · [V9](PHASE1_MODEL_B_V9_REPORT.md) · [V9.1](PHASE1_MODEL_B_V9_1_REPORT.md)

V16.2 previously measured an improvement in signed relation accuracy with modest integrated gains. V26 and V31 motivate holding the representation and previously correct labels fixed. V33 provides the anatomy-separated fitting and downstream baseline comparison precedent. V34 is the incumbent, and V35 and Pre-V36 established limited usable absolute evidence and incomplete downstream association. The V36 surface pilot found no useful incremental connectivity gate on those observations. V37 places no connectivity requirement on an anonymous group. PointGroup motivates the use of vote displacements as internal grouping features. [V16.2](PHASE1_MODEL_B_V16_2_REPORT.md) · [V26](PHASE1_MODEL_B_V26_REPORT.md) · [V30](PHASE1_MODEL_B_V30_REPORT.md) · [V31](PHASE1_MODEL_B_V31_REPORT.md) · [V33](PHASE1_MODEL_B_V33_REPORT.md) · [V34](PHASE1_MODEL_B_V34_REPORT.md) · [V35](PHASE1_MODEL_C_V35_REPORT.md) · [Pre-V36](PRE_V36_FEASIBILITY_REPORT.md) · [V36](V36_PILOT_SURFACE_CONNECTIVITY_REPORT.md) · [PointGroup, §3.3](https://openaccess.thecvf.com/content_CVPR_2020/papers/Jiang_PointGroup_Dual-Set_Point_Grouping_for_3D_Instance_Segmentation_CVPR_2020_paper.pdf#page=4)

## 2. Full-benchmark feasibility before fitting

**Criterion.** Identify about 300 net lumbar bins across at least three anatomies for correct grouping with a usable measured anchor. Require measured cross-part supervision and a compatible pilot route.

The starting revision was `690f66622ec51e073f40727b04f95090e0a6aeb2`. The audit checked V32 inventory seals, the exact V34 repair and E0 S1 vertex order, original E0 native correspondence, a recomputed 2 mm nearest reference mapping and the fixed 28,138 lumbar and 82,788 full denominators. One component was formed from qualified groups by measured longitudinal order and archived spacing, or by evaluator-supplied relative offsets rebased to an anonymous origin in the exact-relative control. The V16 measured Sacrum translator uses the archived normalized residual ceiling of 3.0 and the 0.5 best-versus-second residual margin. Abstained vertices retain the incumbent. All tested O1 and O2 measured-admitted translation optima equal their corresponding deterministic result. The optimization over admitted translations is reported separately in the CSV. It participates only in evaluation.

| Arm | Fixed level | Joint lumbar | Joint full | Gains / damage vs V34 lumbar | Improved anatomies | Pilot held joint |
|---|---:|---:|---:|---:|---:|---:|
| Archived E0 + S1 | 24,175 | 23,220 | 75,923 | 0 / 52 | 0 | 4,524 |
| O0 · exact V34 | 24,227 | 23,272 | 75,975 | 0 / 0 | 0 | 4,524 |
| O1 · correct grouping of unchanged clusters, measured order and anchor | 26,417 | 25,317 | 78,020 | 2,055 / 10 | 17 | 4,705 |
| O1 · exact relative offsets, measured anchor | 26,501 | 25,401 | 78,104 | 2,139 / 10 | 17 | 4,705 |
| O2 · correct measured point ownership, measured order and anchor | 26,543 | 25,267 | 77,970 | 1,996 / 1 | 36 | 4,730 |
| O2 · exact relative offsets, measured anchor | 26,846 | 25,515 | 78,218 | 2,244 / 1 | 38 | 4,735 |
| O3 · correct point ownership and verified observed absolute witness | 25,712 | 24,566 | 77,269 | 1,295 / 1 | 23 | 4,730 |
| O4 · frozen E2 components, same measured translator | 23,447 | 22,564 | 75,267 | 685 / 1,393 | 6 | 4,550 |

Except for the two archived actual maps, each row is an intervention. O1 qualifies whole clusters at six or more measured reference-owned vertices and 80% agreement, then propagates within the unchanged cluster. O2 changes point ownership only on measurements with known native vertebral ownership and a retained lumbar prediction. O3 uses a V30-qualified observed Sacrum boundary and a nearby L5 witness, preserving the incumbent on the 20 cases without the verified witness. Its lower pooled result reflects the restricted intervention support. O3 isolates what that stricter anchor can certify. O4 uses the first solution of the applicable H2/H3 relative inventory, restricted to the same qualified clusters as O1. The released E0 numbering and P2 emission are separate from O4.

**Result.** O1 with measured ordering comes eight bins below the 25,325-bin target and requires no point-level membership intervention. Within the exact-relative ladder, point ownership contributes an additional 114 net bins over cluster ownership. Across independently ordered arms, cluster and point representative centers induce different relative slots. O1's largest gains came from s1372 (+459), s1123 (+402), s1391 (+399), s1233 (+268) and s1405 (+168). The 2,605-bin level-only headroom is reduced by geometry, ordering, ownership and anchor eligibility before it reaches the decoder. The held seven have +181 O1 bins and +211 O2 exact-relative bins. The full-benchmark O1 loses 10 shared lumbar labels versus E0 + S1 and 265/19,112 shared correct labels versus official R2/G0. An oracle that exceeds an accuracy threshold can still fail preservation or other promotion gates. [Per-anatomy interventions](PHASE1_MODEL_B_V37_ORACLE_PER_ANATOMY.csv) · [Pooled and cohort audit](PHASE1_MODEL_B_V37_ORACLE_SUMMARY.csv)

## 3. Split and supervision quality

**Criterion.** Each candidate setup excludes outer-held anatomy from the encoder and all priors. Use credible same-representation comparison.

The E0 reconstruction in 27 of 28 case routes of the proposed fold inherits some exposure to one or more of that fold's seven held cases. The pilot freezes modern Model A A2 and Model B E3 on split-compatible routes. E3 directly fitted on the 17 training anatomies and used four inner cases for upstream checkpoint selection. The inherited A2 fitting/selection dependencies include the four inner cases. The inner set is a method-development set subject to this declared exposure. All original 44 cases have broader research-program exposure. The seven outer-held cases are excluded from the audited fold dependencies. The exact V34 comparison is scored on the identical physical domain using its own measured reconstruction.

| Role | Cases |
|---|---|
| Fitting (17) | s0010, s1391, s1379, s1373, s1029, s0726, s0519, s0461, s0812, s0878, s0513, s0358, s1405, s0058, s0970, s0703, s1403 |
| Inner validation (4) | s0014, s1123, s0763, s1400 |
| Outer-held (7) | s0015, s0720, s0762, s1267, s1361, s1364, s1374 |

The fitting archives contain 200,189 measured vertices, 73,648 qualified lumbar-owner points, 20,388 jointly qualified part/owner points and 20,363 points in part families with six-point support. Across 85 physical vertebral instances, 73 have at least two qualified families, 59 have bilateral witnesses, and 77 have at least two disconnected components of six points under the 3 mm diagnostic neighborhood. The 68 adjacent physical vertebra pairs give 463 family-pair combinations. Same-owner cross-part positives give 183 combinations. These are correlated combinations. Existing E3 sparse witness diagnostics use their separate qualified cluster mask. The ownership count includes reliable owner-only points outside the principal part families. Unknown/conflicting ownership remains masked and Sacrum stays outside lumbar head targets. [Fitting ownership](PHASE1_MODEL_B_V37_OWNERSHIP.csv)

Fitting-only perturbations selected the family-balanced median across 1,318 owner perturbations. Median displacement was 0.57 mm versus 1.34 mm for raw owner medians across all perturbations. Leaving out one family shifted the family-balanced center by 12.33 mm versus 17.13 mm. With unilateral thinning the result reversed (18.81 mm versus 16.03 mm). These targets represent measured support and can move substantially under partial coverage.

## 4. Training and representation

The model uses the frozen 56-dimensional E3 shared feature with three case-centered measured coordinates. The geometry controls use the same three coordinates alone and the same 32-unit head architecture. Actor-side voxel/frame correspondence, semantic and part-instance arrays remain frozen. The independent embedding optimizes instance-balanced pull/push and explicit cross-family same-owner pairs and nearby adjacent-owner negatives. Voting minimizes robust vertebra-balanced relative offsets. The fixed B1 longitudinal correction follows V6.2 using fitting-only offsets of 0.00, −10.87 and +10.62 mm for TP, SAP and SP. Groups are anonymous and whole part instances are assigned by complete-link clustering of their median descriptors. A three-threshold inner comparison sets each arm's cutoff. Checkpoints at steps 250 and 500 compete on inner anonymous F1 and PQ. Cross-reconstruction transfer was excluded from the pilot because E3 and V34 have different physical memberships. The selected whole-map safeguarded alternative is V34.

Five heads completed 500 optimizer updates each, with 77,216 point draws per head across the 85 independent owner events. B2 saw 34,010 unique points and 50,359 positive and 50,794 negative pair draws. Four vote heads each saw 34,171 unique points. The single-anatomy 32-update check had finite gradients and lower mean loss across the final eight updates in all learned arms. This is an engineering check. Inner F1 selected B0 (0.700), ahead of B2 (0.502), B1 (0.455), B4 (0.415) and B3 (0.333). Neither head met the rule for activating B5.

### Frozen evidence and learned pair discrimination

For the 155 held cross-part E2-supported pairs, the within-anatomy AUROC is 0.826 for the original E3 part embedding, 0.880 for B1 offsets, 0.896 for frozen E2, 0.931 for B2 and about 0.949 for either learned voting arm. B4 pooled AUROC/AP is 0.920/0.992 on that support. The pairs are class-imbalanced and drawn from seven anatomies. The E2-covered distance-matched subset includes only 10 pairs across two anatomies. On it, B4 pooled AUROC is 0.800, E2 is 0.880 and corrected longitudinal spacing is 1.000. On the larger 310-pair matched subset across all seven, B2/B3/B4 pooled AUROC are 0.964/0.952/0.963 and the established longitudinal descriptor reaches 0.983. Thus the stronger broad pair scores did not establish an advantage over the strongest simple comparator after matching. The CSV separates E2-unsupported pairs, family combinations and anatomy-bootstrap intervals. [Pair summary](PHASE1_MODEL_B_V37_MATCHED_PAIRS.csv)

| Held method | Strict IoU 0.50 | IoU 0.75 | Groups | Mean matched IoU | PQ@0.50 | Same connected | Adjacent false connections | Perfect predicted-group translation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 frozen E2 | 25/35 | 4/35 | 35 | 0.548 | 0.448 | 210/231 | 36/369 | 4,368 |
| B1 fixed offsets | 18/35 | 2/35 | 64 | 0.516 | 0.228 | 193/231 | 10/369 | 4,537 |
| B2 embedding | 20/35 | 3/35 | 52 | 0.539 | 0.296 | 192/231 | 12/369 | 4,498 |
| B3 longitudinal votes | 16/35 | 1/35 | 70 | 0.500 | 0.192 | 143/231 | 7/369 | 4,516 |
| B4 3D votes | 16/35 | 4/35 | 62 | 0.523 | 0.225 | 166/231 | 18/369 | 4,458 |
| Geometry-only 1D | 12/35 | 2/35 | 67 | 0.464 | 0.148 | 72/231 | 20/369 | 4,339 |
| Geometry-only 3D | 15/35 | 3/35 | 55 | 0.474 | 0.213 | 107/231 | 47/369 | 4,137 |

Vote heads improve several measures relative to equivalent geometry-only regressors. The mean of anatomy-median offsets is 5.87 mm for the longitudinal head and 14.85 mm for the 3D head, versus 7.33 and 16.34 mm in their controls. Average within-owner dispersions are 4.67 and 7.62 mm. The physical groups still fragment into 6–12 qualified predictions per held anatomy across the learned arms. E2 yields 35 groups for the 35 qualified held references and substantially higher strict recall. Smaller false connection counts from voting coincide with many fewer true associations. A fully merged or fragmented cluster can have high pair ranking scores. The complete grouping experiment remains the decision endpoint. [Decoded grouping and fixed summary](PHASE1_MODEL_B_V37_PILOT_SUMMARY.csv)

## 5. Actual numbering, preservation and advancement

Every alternative produced more than five group modes for each held anatomy. The fixed translator abstained because these modes could not fit its relative slot vocabulary as a whole. No supported absolute reassignment was emitted. The unguarded research path retained E3's existing measured levels for abstained instances. The independent predicted-group oracle allows one evaluator-optimal level per predicted group, retaining incumbent assignments for unclustered measurements. B1's 4,537 is the highest capacity and only 13 bins above exact V34 on these cases. A group's independent optimum can be lower than the original P2 labeling when fixing one level for a mixed proposed group. Even a perfect level assignment on this E3 part-side representation caps the held seven at 4,625/5,031. This isolates material grouping and representation limitations in addition to the whole-component decoder failure. The study did not test a full cross-reconstruction repair route.

| Actual output | Lumbar joint | Full joint | Anatomy macro | Worst | Lower quartile | Cases >90% | Gain / damage vs V34 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E3 B0 and each unguarded held learned arm | 4,467/5,031 | 12,429/13,211 | 88.79% | 79.87% | 84.73% | 3/7 | 277 / 334 |
| Safeguarded V34 on the same held cases | 4,524/5,031 | 12,456/13,211 | 89.79% | 79.21% | 84.97% | 3/7 | 0 / 0 |
| Safeguarded V34 on the original benchmark | 23,272/28,138 | 75,975/82,788 | 81.44% | 0.00% | 79.97% | 25/44 | 0 / 0 |

Against V34 and E0 + S1 on the held physical domain, E3 research output retains 4,190/4,518 shared lumbar and 11,989/12,438 shared full previously correct bins. Six correct lumbar bins and 18 full bins lie outside E3's matched support. Against archived E0 it retains 3,726/4,033 shared lumbar and 11,525/11,953 shared full. Against official R2/G0 it retains 3,592/3,945 shared lumbar and 11,419/11,894 shared full. The cross-representation research path therefore fails the 99% safeguards. Relative to E3 B0, every learned output gains and damages zero labels. There were zero new catastrophic held cases. The official anatomical anchor and map are retained. The held bootstrap for gain versus E3 B0 is exactly [0, 0] bins because the outputs are identical.

**Next action.** Stop V37 after this fold. The cheapest follow-up, only under a new approved experiment, would evaluate a frozen-score, part-aware decoder on existing sealed pairs and measure strict grouping and absolute assignments against corrected longitudinal geometry and E2 before further training. The physical headroom is established. The tested heads do not justify expanded training, an encoder update, or an absolute-anchor campaign. Model A V3 A2, archived E0, V30 E0 + S1, V34 and official R2/G0 retain their roles. Phase 1 remains open. Clinical validation remains `NOT_ESTABLISHED`.

## 6. Reproducibility, receipts and review

| Slurm job | Work | Elapsed | Result |
|---|---|---:|---|
| 55801519 | CPU audit attempt | 00:15 | Stopped on archive prior schema |
| 55801553 | CPU audit attempt | 00:31 | Stopped while opening held E3 labels at the fitting path |
| 55801573 | Final four-core CPU audit | 00:18 | Complete, 44-case gate and split audit |
| 55801647 | One L4, four CPU cores | 00:59 | Complete, five compact heads and eleven sealed output sets |
| 55801757 | CPU review attempt | 00:12 | Stopped on duplicated prediction hash key |
| 55801801 | CPU review and verification | 00:46 | Complete, independent decode replay, regression and Chromium |

The first GPU submission to `hpg-dev` was rejected before it obtained a job ID. The GPU run used `hpg-turin` under `anest-dept`. The three audit attempts total 64 elapsed CPU allocation seconds at four cores. The GPU campaign used 59 allocated L4 seconds. Regression ran 484 tests. Replay verified all 44 final clouds, reverse scrubbing and 37,405 ultrasound frame slots. Chromium opened the V37 grouping route, rendered the B2 embedding and 591 B4 vectors on s0015, loaded the fixed-domain evaluator only on demand, and reported zero script errors.

The executed training source is `c55ec758fba9e9242e77a41a4f01d446538c22ba` with source archive SHA-256 `6a616371ecf09dded4ebb69c5e4a9ee4374f2d6f3e7c069951afb18ccdd21fa0`. The executed audit source is `485bb9ecef4fe0c4458d79419a7ffad886299319` with source archive SHA-256 `1ac1bb10bc2cb217c074eb8cd5890b51b7015dfc12ba250ca22f0f9076f77bad`. The exported prediction receipt from the training job used the upstream hash under the pilot array key. The recovery preserved that original receipt, checked every pilot array against archived actor/side/vertex data, independently reproduced each group and level map from its stored vector arrays, then wrote the recovered file digests. The recovered receipt therefore dates to review, while the prediction files were written by the training job before held scoring.

| Frozen or selected checkpoint | SHA-256 |
|---|---|
| E3 backbone | `f2f667281ca0ac2d94f8d4c89344a5316573e61ed7cf8336baeaa351694a76ae` |
| B2 | `b283c311ee2b7ac70c03e18ae10c611c5c1735083b08bee440a21af13227d7c8` |
| B3 | `f32383f81d288430ba5ae1d5138b35371aee03429acbce2a2ced3508b54d27fe` |
| B4 | `b52747c41ecc2a3301589aa8d6b1fad97814ba9b96523ba861f07fc685b96a51` |
| B3 geometry | `4546a8503ad137bcb9c24a794250b8f483740ab0b06660c6b52b461b8876ead6` |
| B4 geometry | `d9a677c131d7cb983689f6c258421a876a131675e6bcf7f5612b790748c09483` |

Use the V37 Slurm scripts with the pinned source archives and the run path `/orange/lampotan/shared/vinhnguyen1/sonogym-v37`. The offline ZIP includes per-anatomy and per-pair records, prediction arrays, training curves, geometry/ownership diagnostics, checkpoint files and hash receipts. Open **viewer/index.html#s0015** and select **V37 · Vertebral hierarchy pilot**. The representation inspector shows the measured cloud, part instances, anonymous groups and B2 embedding. The vote panel shows the registered measured origins and virtual votes. The separate Replay reference toggle loads evaluator results. [Actual pilot per anatomy](PHASE1_MODEL_B_V37_PILOT_PER_ANATOMY.csv) · [Pilot selection and lineage](PHASE1_MODEL_B_V37_PILOT_LOCK.json)
