# Phase 1 Model B V31 — Observation-aware anatomical learning and reasoning

**Research decision.** The campaign did not reach 25,325 correct fixed lumbar joint bins. The highest actual result remains V30 E0 with geometric side and legacy fill at 23,220/28,138 (82.52%). Geometric side with legacy fill adds 3,225 correct bins on the official R2/G0 route and retains every previously correct fixed label there. It reaches 22,337/28,138 (79.38%). The trained B2 diagnostic adds 45 bins to the frozen E3 candidate oracle and loses 345 actual joint bins. Preservation and historical cohort results do not support complete-pipeline replacement.

The primary endpoint uses the original physical domain and 2 mm measured correspondence. Anatomical part, lumbar level and side must all agree within the same bin. SP uses the original midline convention. Unmatched and unresolved bins remain in the denominator. The fixed lumbar denominators are 17,592 D28, 2,998 calibration and 7,548 retrospective. The fixed full domain contains 82,788 bins. Native numbering counts qualified measured lumbar points on each route's own reconstruction and is secondary.

## Actual joint identity

| Configuration | Correspondence | Part | Side | Level | Actual joint | Macro | Worst | Lowest quartile | Cases >90% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Archived E0 | 27,610 (98.12%) | 26,561 (94.40%) | 22,186 (78.85%) | 24,175 (85.92%) | 19,679 (69.94%) | 67.95% | 0.00% | 28.38% | 9/44 |
| V30 E0 + S1 | 27,610 (98.12%) | 26,561 (94.40%) | 26,129 (92.86%) | 24,175 (85.92%) | 23,220 (82.52%) | 81.29% | 0.00% | 47.47% | 25/44 |
| V30 primary + S1 | 27,966 (99.39%) | 26,289 (93.43%) | 26,043 (92.55%) | 23,336 (82.93%) | 22,617 (80.38%) | 79.42% | 0.00% | 41.03% | 23/44 |
| V30 J-Long + S1 | 27,966 (99.39%) | 26,880 (95.53%) | 26,523 (94.26%) | 23,116 (82.15%) | 22,211 (78.94%) | 78.40% | 0.00% | 32.99% | 28/44 |
| Official R2/G0 | 27,610 (98.12%) | 26,248 (93.28%) | 21,823 (77.56%) | 22,986 (81.69%) | 19,112 (67.92%) | 65.67% | 0.00% | 19.47% | 8/44 |
| Official + side S1 | 27,610 (98.12%) | 26,248 (93.28%) | 25,997 (92.39%) | 22,986 (81.69%) | 22,337 (79.38%) | 77.47% | 0.00% | 29.82% | 29/44 |
| V31 frozen E3 + S1 | 27,966 (99.39%) | 26,178 (93.03%) | 25,871 (91.94%) | 22,757 (80.88%) | 21,997 (78.18%) | 76.88% | 0.00% | 32.55% | 22/44 |
| V31 B2 pass 12 + S1 | 27,966 (99.39%) | 26,316 (93.52%) | 26,030 (92.51%) | 22,361 (79.47%) | 21,652 (76.95%) | 75.92% | 0.00% | 28.74% | 22/44 |

Official V13.6 R2/G0 uses the archived measured reconstruction domain. V17 R2 uses A2. The V30 primary comparator includes its archived V27-expanded inventory. B0 and B2 each use their own G0/S1 memberships and the original H2/H3, E2 and S2/P2 mechanisms.

| Configuration | D28 joint /17,592 | Calibration joint /2,998 | Retrospective joint /7,548 | Native correct / qualified | Fixed full /82,788 |
| --- | --- | --- | --- | --- | --- |
| Archived E0 | 12,607 | 2,198 | 4,874 | 48,065 / 54,147 | 72,382 |
| V30 E0 + S1 | 14,775 | 2,699 | 5,746 | 48,065 / 54,147 | 75,923 |
| V30 primary + S1 | 13,584 | 2,787 | 6,246 | 47,898 / 56,717 | 75,793 |
| V30 J-Long + S1 | 13,561 | 2,785 | 5,865 | 47,332 / 56,717 | 75,211 |
| Official R2/G0 | 11,847 | 2,228 | 5,037 | 45,800 / 54,147 | 72,288 |
| Official + side S1 | 13,768 | 2,778 | 5,791 | 45,800 / 54,147 | 75,513 |
| V31 frozen E3 + S1 | 12,974 | 2,787 | 6,236 | 46,815 / 56,717 | 75,204 |
| V31 B2 pass 12 + S1 | 13,830 | 2,057 | 5,765 | 45,834 / 56,717 | 74,771 |

## A. Registered observation evidence

The held archive contains 37,405 synchronized frames, 4,029,557 actual echo hits and 545,847 fused vertices. Every fused vertex has an eligible measured echo feature. Of these, 140,745 have hits from more than one acquisition lane. The audit checks image and pose digests, frame and lane IDs, echo pixels and raw-to-fused indices. It reconstructs each hit from the recorded pose and pixel. Actor extraction reads an explicit registration metadata whitelist from the sealed archive. Ownership and labels are confined to evaluation and fitting supervision.

At most four lanes contribute features per vertex, with one high-scoring hit per lane and normalized observation-score weights. Ten patch descriptors summarize the echo, neighboring tissue and posterior context. Twelve frozen A2 encoder channels sample the same physical observation. The held export retains patch and registration arrays. Held encoder extraction was unnecessary after the feature gate.

The four comparisons used regularized probes and anatomy-balanced fitting. Fourteen unique inner anatomies qualified for TP/SAP and lumbar/Sacrum. Twelve qualified for the nearby-instance comparison. The models compared image-only, geometry-only, combined, matched-dimension geometry and mismatched observations. Unknown and conflicting supervision was excluded. Relative to the strongest comparator, the patch changed TP/SAP by −0.07 pp with a 95% paired interval of [−2.94,+3.21]. It changed lumbar/Sacrum by −0.43 pp [−1.81,+1.57]. Nearby-instance discrimination fell by 5.43 pp [−10.50,−1.34] for the patch and 3.51 pp [−7.69,−0.14] for the encoder. The probe receipt includes recall, calibration and all controls. B3 and its matched-capacity arm were ineligible. This result applies to the tested observations and feature sources.

## B. Targeted Model B training

E3 supplied a split-compatible 74,648-parameter initialization. Each outer fold used 17 fitting anatomies, four inner validation anatomies and seven excluded outer-held anatomies. The implementation verifies A2 checkpoint identity and inherited geometry exposure. E4 and archived J-Long have inherited D28 exposure and remain development controls. The historical model used 28 D28 fitting anatomies. All 44 evaluated cases have development exposure at the research-program level.

B1 and B2 used class-balanced semantic loss and the existing instance loss, with matched update schedules. B2 reserved at most 20% of each semantic and pair budget for difficult examples. Eligibility required fitting-only error mining, consistent repeated ray transfers, multiple measured lanes and bounded raw-to-fused spread. The strata included TP/SAP, confident lumbar/Sacrum mistakes, nearby true Sacrum and same-part instance pairs. Unfilled capacity went to ordinary examples. The six- and twelve-pass checkpoints were compared with the frozen E3 actor. Advancement required a positive lower paired joint bound, 99% full and lumbar preservation and nonnegative fixed-cluster capacity.

| Outer training exposure | B1 | B2 |
|---|---:|---:|
| Updates | 816 | 816 |
| Ordinary semantic draws | 522,240 | 519,696 |
| Verified hard semantic draws | 0 | 2,544 |
| Scheduled hard positive pairs | 0 | 10,896 |
| Scheduled hard negative pairs | 0 | 756 |
| Positive pairs retained after dropout | 125,094 | 124,985 |
| Negative pairs retained after dropout | 24,079 | 24,057 |
| Multi-view consistency draws | 0 | 0 |

Verified semantic hard draws reached 0.49% of the B2 outer semantic budget. The final D28 route made 336 updates with 215,040 ordinary semantic draws, zero additional semantic hard draws, 4,656 hard positive pairs and 312 hard negative pairs. The minimum hard-example stratum size and the qualification rule triggered ordinary-data fallback. The training receipts record unique-example diversity, per-anatomy exposures and gradients. The effect of a substantially larger verified hard semantic dataset therefore remains open.

| Inner checkpoint | Macro joint difference versus B0 | 95% paired interval | Lumbar preservation | Fixed-cluster difference |
|---|---:|---:|---:|---:|
| B1 pass 6 | −8.28 pp | [−22.25,+0.26] | 87.65% | +17 |
| B1 pass 12 | −6.42 pp | [−19.84,+1.27] | 88.67% | −54 |
| B2 pass 6 | −7.80 pp | [−21.87,+0.88] | 88.28% | +35 |
| B2 pass 12 | −6.15 pp | [−19.50,+1.28] | 88.86% | −16 |

No trained checkpoint was eligible. B2 pass 12 ranked highest among the four trained checkpoints on inner macro joint and was locked as the single held diagnostic. B1 held and historical actors were outside that selection.

B2 adds 138 fixed part-correct and 159 fixed side-correct bins relative to B0. It loses 396 fixed level-correct bins and 345 joint bins. The anatomy-macro F1 for TP, SAP, SP and Sacrum moves from 95.50/83.60/89.17/98.38% to 95.40/83.79/89.14/98.41%. Confident lumbar-to-Sacrum errors fall from 762 to 703. Strict recovery moves from 796 to 794 of 856 eligible instances and coverage-75 from 750 to 748. Fragmented matches increase from seven to ten, tiny clusters drop from 207 to 182 and merges stay at 29. Reference Sacrum points in lumbar memberships increase from 2,225 to 2,393. All 44 selected measured anchors remain valid. These comparisons do not isolate the effect of any individual supervision stratum.

## C. Official side transfer and D. Partition refinement

The V30 E0, primary and J-Long side controls reproduce on the same 44 cases. The official transfer uses its own measured SP, Sacrum and bilateral witnesses, the locked reconstruction-compatible V30 offsets and the verified patient orientation. The side comparison keeps measured geometry, part, memberships, levels and selected anchors fixed. The leave-lane-out method removes each of the two most frequent lanes in turn. It recovers a geometric abstention only when both refits agree with the full-frame direction near observed support. The refits share measurement evidence.

| Official side arm | Joint bins | Gained | Damaged | Lumbar preservation | Cases above 90% |
|---|---:|---:|---:|---:|---:|
| Original | 19,112 | 0 | 0 | 100.00% | 8 |
| Geometry plus legacy fill | 22,337 | 3,225 | 0 | 100.00% | 29 |
| Geometry plus neighbor-supported fill | 22,091 | 3,264 | 285 | 98.51% | 26 |
| Geometry plus leave-lane-out agreement | 21,932 | 3,225 | 405 | 97.88% | 26 |

The paired interval for legacy fill is [+7.88,+15.97] pp against the same official route. It adds 1,921 D28, 550 calibration and 754 retrospective bins. It establishes a transferable side component. Relative to E0+S1 it remains short on joint accuracy and preservation.

The inner G0 stress test required two adequately sized spatial components, repeated lane support and a separated embedding mode or incompatible geometric sides before proposing a split. Merge proposals required matching side, family, placement and embedding. Six split proposals produce six more clusters without gaining fixed-cluster correctness or strict instance recovery. No partition refinement was advanced. The replay shows measured semantic alternatives. The actor retains its semantic admission rules because affirmative evidence for a context-based reassignment did not pass a fitting gate.

## E. Relative relationships and F. Absolute sequences

The compact pair verifier was fitted on measured E3 clusters from the corresponding 17 fitting anatomies and tested on the exact inner E2 edges. The matched geometry model used spatial, part and instance descriptors. The observation model added registered patch descriptors, measured view support and shared frames and lanes. Targets were qualified signed relative offsets. The learned model does not predict an absolute level.

Of 2,127 inner E2 edges, 552 qualified with reference-supported endpoints. E2, geometry and combined observation models correctly predict 537, 517 and 516 of those exact edges. The observation model improves adjacent accuracy from 210 to 215/224 while same-level accuracy falls from 305 to 299/326. Its paired interval is [−1.12,+2.12] pp against the geometry model and [−5.67,+0.80] pp against E2. The verifier did not advance.

The sweep audit found 976 continuous segments and measured Sacrum support in 787. Frame gaps, lane switches and physical probe jumps split segments. The tracker requires recorded Sacrum hits and a consistent frozen C1 association, permits skips and repeats, and advances only with suitable measured progression. It preserves a null hypothesis for missing or ambiguous landmarks. There were 22 accepted C1 routes, three competing-mode routes, two insufficient-detection routes and one without consistent multi-lane support. The 16 historical cases had no C1 route.

Sixteen cases produced 63 paths. In the existing inventory, only four different-utility uniform-shift comparisons shared the same measured node support and qualified for both scores. The sequence preferred the higher-joint candidate in three of four comparisons and S2 in two of four. The few pairs and the absence of independent nested fitting support rule out an advancement claim. Three V28 wrong-gap proxy observations were available as stress evidence.

Across repeated path appearances, 242/253 reference-qualified node-level assignments agree, and 61/61 qualified seed appearances have L5 ownership. This is a conditional description of accepted C1 paths. The same measured structures can appear in several paths. Synthetic wrong-gap association records include joint availability checks from V28. This campaign did not fit or validate a wrong-gap rejection policy.

## G. Joint capacity, decisions and preservation

The B2 diagnostic reconstructs its own instance memberships, E2 graph, candidates and S2/P2 decision. The observation branch, relative verifier, G0 refinement and sequence policy did not qualify for integration. There was no new V27 solver pass and no learned selector.

| Configuration | Perfect level | Fixed-cluster oracle | Best whole candidate | Actual joint |
| --- | --- | --- | --- | --- |
| V30 E0 + S1 | 25,877 | 25,462 | 24,408 | 23,220 |
| V30 primary + S1 | 25,788 | 25,474 | 24,829 | 22,617 |
| V30 J-Long + S1 | 26,270 | 25,955 | 24,659 | 22,211 |
| V31 frozen E3 + S1 | 25,628 | 25,279 | 23,951 | 21,997 |
| V31 B2 pass 12 + S1 | 25,777 | 25,426 | 23,996 | 21,652 |

B2's actual output misses the target by 3,673 bins. Its best whole-candidate oracle misses by 1,329 bins. The fixed-cluster ceiling exceeds the pooled target, although the tested generation and decision mechanisms cannot use all that capacity.

| Actor | Baseline | Shared full preserved | Shared lumbar preserved | Lumbar gain | Lumbar damage | New <20% |
| --- | --- | --- | --- | --- | --- | --- |
| Official + side S1 | Official R2/G0 | 100.00% | 100.00% | 3,225 | 0 | 0 |
| Official + side S1 | Archived E0 | 98.09% | 93.41% | 3,955 | 1,297 | 2 |
| Official + side S1 | V30 E0 + S1 | 97.49% | 92.17% | 934 | 1,817 | 3 |
| V31 B2 pass 12 + S1 | V31 frozen E3 + S1 | 97.20% | 91.62% | 1,499 | 1,844 | 2 |
| V31 B2 pass 12 + S1 | Archived E0 | 95.51% | 87.68% | 4,142 | 2,418 | 4 |
| V31 B2 pass 12 + S1 | V30 E0 + S1 | 94.82% | 86.64% | 1,284 | 3,094 | 4 |
| V31 B2 pass 12 + S1 | Official R2/G0 | 95.62% | 88.22% | 4,530 | 2,247 | 3 |

A pointwise union over all B2 candidates gives an optimistic necessary upper bound for any candidate selector. It combines correct bins across incompatible maps. This bounds shared full and lumbar preservation to 98.86% and 97.28% against B0, and 96.90% and 93.43% against E0+S1. The existing B2 inventory cannot meet 99% simultaneous preservation even under this relaxation.

## Difficult cases

| Case | Bins | B0 joint | B2 part | B2 side | B2 perfect level | B2 cluster | B2 candidate | B2 emitted | Official S1 | Best joint rank | Emitted decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1391 | 414 | 0 | 378 | 323 | 322 | 322 | 322 | 0 | 0 | 1 | exact A1 |
| s1372 | 623 | 1 | 558 | 598 | 558 | 511 | 304 | 5 | 38 | 5 | exact A1 |
| s1123 | 687 | 0 | 625 | 628 | 625 | 617 | 104 | 0 | 0 | 1 | exact A1 |
| s1379 | 938 | 106 | 911 | 887 | 883 | 883 | 882 | 882 | 884 | 18 | exact A1 |
| s1029 | 306 | 92 | 281 | 107 | 107 | 107 | 107 | 107 | 0 | 1 | exact A1 |
| s1405 | 782 | 357 | 614 | 623 | 614 | 585 | 428 | 357 | 283 | 9 | exact A1 |
| s1233 | 745 | 567 | 672 | 684 | 672 | 629 | 363 | 121 | 415 | 2 | exact A1 |
| s0762 | 760 | 607 | 705 | 714 | 705 | 695 | 694 | 596 | 649 | 4 | exact A1 |
| s1374 | 713 | 572 | 587 | 586 | 580 | 572 | 537 | 525 | 658 | 5 | exact A1 |
| s0928 | 753 | 648 | 675 | 662 | 657 | 646 | 643 | 643 | 640 | 1 | exact A1 |
| s0727 | 549 | 422 | 461 | 434 | 432 | 428 | 428 | 426 | 221 | 2 | exact A1 |
| s1364 | 695 | 625 | 631 | 635 | 625 | 620 | 620 | 620 | 662 | 1 | exact A1 |
| s0461 | 495 | 463 | 462 | 461 | 461 | 460 | 460 | 460 | 468 | 1 | fill-only support |
| s0344 | 748 | 730 | 733 | 742 | 733 | 733 | 733 | 733 | 723 | 12 | exact A1 |
| s0885 | 754 | 741 | 751 | 718 | 717 | 714 | 714 | 2 | 726 | 1 | exact A1 |

Perfect-level ceilings at or below 90%

- V31 frozen E3 + S1 (15 cases) s0014, s0358, s0703, s0727, s0928, s1029, s1123, s1233, s1287, s1372, s1373, s1374, s1391, s1395, s1405.
- V31 B2 pass 12 + S1 (13 cases) s0014, s0358, s0727, s0928, s1029, s1287, s1364, s1372, s1373, s1374, s1391, s1395, s1405.
- V30 E0 + S1 (9 cases) s0358, s0461, s0727, s1029, s1233, s1287, s1372, s1395, s1405.

The principal s1391 and s0885 failure is acceptance. Their strongest B2 candidate ranks first, but P2 emits exact A1. s1379 is a positive control for fallback: the emitted A1 carries 882 of 938 bins even though the joint-best candidate is 18th by S2. s1123 and s1372 remain severely limited by candidate availability, and s1029 remains side-limited on the trained representation. s1233 and s0885 are the two new sub-20% cases relative to frozen E3.

Part and side failures overlap. The gap between best and emitted candidates includes ranking and acceptance. Where perfect level still misses 90%, upstream evidence or partitioning needs improvement alongside numbering. The actor does not use anatomy IDs.

## Replay, lineage and verification

The offline Pipeline Replay preserves calibrated frames, measured coordinates, vertex IDs and the existing 3D controls. V31 views cover frozen E3, the B2 diagnostic and official side transfer. Cases with supported C1-conditioned paths also expose the sweep diagnostic. The measured vertex inspector shows echo frame IDs, lane count, direction diversity and raw-to-fused spread. S2 top and emitted maps are separate. The reference overlays are loaded by the Reference control.

| Execution | HiPerGator job | Verified result |
|---|---|---|
| Fitting and inner echo features | 55708409 | Completed in 1:07 |
| Observation feature probes | 55708614 | Completed in 0:34 |
| Four-fold B1/B2 training | 55708759 | Completed in 2:42 |
| Inner actors and checkpoint evaluation | 55716526, 55717158, 55717159 | All shards completed. Longest actor shard 1:35 |
| Held observation provenance | 55716640 | Completed in 0:24 |
| Relative verifier | 55717154 | Four shards completed in 0:42–0:46 |
| Final D28 B2 diagnostic training | 55717523 | Completed in 1:18 |
| Held reconstruction of arm-local graph inputs and decisions | 55717832 | Twelve shards completed. Longest 1:55 |
| Final fixed and native scoring and summary | 55718996, 55718997 | Eight scoring shards completed in 0:07–0:10. Summary 0:16 |
| Final regression | 55719991 | 468 landmark and 12 reconstruction tests pass |
| Pipeline Replay and Chromium | 55719021 | Completed in 4:02. All 44 cases and separate evaluator loading pass |

An early actor job used the wrong nested artifact path and aborted before an actor was emitted. Two viewer preflights identified missing archived embeddings and a default method mismatch. The final replay hides unavailable embeddings and chooses the configured V31 method. An initial native score pass admitted unknown-part rows with a vertebral owner. Final scoring restores the existing qualified TP/SAP/SP predicate and includes a regression for that predicate. Fixed-domain outputs were identical before and after the native correction.


Execution used the anest-dept allocation, at most four concurrent CPU cores and one L4 for training. The source base is 88fd9a128d0b7a00a8af5198be9d6352ce7b3a32. Training used AdamW and PyTorch 2.5.1+cu121. The package includes training curves, checkpoint receipts, fixed evaluator masks, actor seal references, and scheduler logs. Open viewer/index.html in the offline package. The package is staged on Orange at /orange/lampotan/shared/vinhnguyen1/sonogym-v31/MODEL_B_V31_OBSERVATION_AWARE_ANATOMY_REVIEW.zip.

## Reproducibility files

- [Per-cohort metrics](PHASE1_MODEL_B_V31_PER_COHORT.csv)
- [Per-anatomy metrics](PHASE1_MODEL_B_V31_PER_ANATOMY.csv)
- [Preservation and paired intervals](PHASE1_MODEL_B_V31_PRESERVATION.csv)
- [Pointwise preservation upper bound](PHASE1_MODEL_B_V31_PRESERVATION_BOUND.csv)
- [Observation correspondence](PHASE1_MODEL_B_V31_OBSERVATIONS.csv)
- [Semantic confusions](PHASE1_MODEL_B_V31_SEMANTIC.csv)
- [Per-case joint bottlenecks](PHASE1_MODEL_B_V31_CEILINGS.csv)
- [Split lineage](PHASE1_MODEL_B_V31_LINEAGE.csv)
- [Checkpoint hashes](PHASE1_MODEL_B_V31_CHECKPOINTS.csv)
- [Signed relationship verifier](PHASE1_MODEL_B_V31_RELATION.csv)
- [Sequence support](PHASE1_MODEL_B_V31_SEQUENCE.csv)
- [Comparable sequence pairs](PHASE1_MODEL_B_V31_SEQUENCE_PAIRS.csv)
- [Instance partition proposals](PHASE1_MODEL_B_V31_PARTITION.csv)
- [Observation probe receipt](PHASE1_MODEL_B_V31_OBSERVATION_GATE.json)
- [Locked checkpoint selection](PHASE1_MODEL_B_V31_SELECTION.json)

The demonstrated component gain is geometric side with legacy fill. The hard-example training and observation models do not justify an end-to-end replacement. A larger, independent set of reliable semantic hard examples and observations that distinguish nearby instances or plausible absolute shifts are the principal missing evidence.

Retain Model A V3 A2, archived E0 and official R2/G0. Clinical validation remains NOT_ESTABLISHED. Phase 1 remains open.
