# Phase 1 Model A V2

## Decision

Retain archived Model A and V16.4 P2 with V14.1 A1 fallback. None of the three trained detectors or the multi-view fusion arm met the reconstruction gate. The selected detector's frozen downstream pipeline lost correctly numbered support on the fixed physical domain in D28, calibration and retrospective. The gain on selected retrospective cases did not carry over to the cohort. Keep R2/G0 official, R2/H0 as the scientific reference, and C1/U3 experimental.

## Archives, baseline and lineage

The archive contains 37,405 synchronized 150 × 200 B-mode frames from the 44 development-exposed anatomies. The preparation job checked the image and pose hashes, frame correspondence, calibrated image-to-probe-to-base projection, ray geometry and per-frame pixel mapping. Computed raw points and 1.5 mm voxel representatives reproduced the archived clouds exactly for all 44 anatomies. MA0 follows the actual archive routing. F7 served 38 anatomies and the six original cross-fitted anatomies used F1–F6. F7 has 23,570 parameters and uses threshold 0.53, with six historical fitting, selection and calibration dependencies. Its checkpoint SHA-256 is `d496f3c393c5a1603faf08053dc0022c68590d8db0450b11f3937ad36771d7bb`.

E0 replays the frozen J-Long neural outputs and G0 memberships, checks discrete arrays at the original vertex indices, and recovers the exact archived P2 map. Neural score and embedding comparisons use the logged numerical tolerance. The original evaluator totals are 30,713/34,023, 5,934/6,268 and 11,625/14,083. The common reconstructed-point transfer reproduces calibration and retrospective totals and changes qualification on seven D28 anatomies. The resulting E0 D28 total is 30,506/33,796. The common-transfer values below use the same procedure for all E arms. The archived denominators remain available in the per-anatomy results.

The 5,610,750 archived columns supply 3,498,625 POSITIVE, 1,493,330 NONE and 618,795 IGNORE targets. The archive contains 4,105,302 geometric hits and 3,521,779 R2 matched echo rays. The supervision recipe imposes additional validity and echo checks. It leaves ambiguous columns ignored. Model selection and threshold calibration used two separate D28 fitting-side anatomy partitions of two anatomies each. The four outer models used 17 fitting anatomies and seven held per fold. The historical model used 24 D28 fitting anatomies and kept all 16 historical anatomies outside optimization, checkpoint selection and threshold calibration. All networks started from scratch. The frozen Model B lineage overlaps the existing development archive, so Model A's anatomy-held-out results cannot be interpreted as complete-pipeline prospective generalization.

## Reconstruction experiment

MA1 reused the original U-Net and masked categorical cross-entropy. MA2 added a 0.08-weighted absolute depth cost in millimeters for probability mass on qualified positive columns. MA3 used 46,382 parameters with wider skip stages and a dilated bottleneck, keeping the original depth-plus-NONE interface and classification loss. Each was trained for six epochs with 80 frames per anatomy per epoch. The D28 fits used 8,160 frame exposures and 510 updates per fit. The historical fit used 11,520 exposures and 720 updates. The seal records exact positive, NONE and IGNORE exposure per run. The winning detector was MA3 on folds 0, 2, 3 and the historical fit, and MA1 on fold 1. MA4 kept each strong single-view return, adding lower-confidence detections only with a nearby stronger return from a separate recorded lane and at least 5 mm probe baseline. The spatial tolerance was 1.5 mm. Fusion on the same selected detector isolates this policy.

The table reports pooled echo-matched F1 and coverage of fixed echo-supported spatial samples within 2 mm. The per-anatomy receipts also include precision and recall curves, confidence reliability, NONE specificity, ignored-column acceptance, median/P90/P95 depth error, registered surface distances and identity-specific coverage. The median of per-anatomy matched-depth medians remained 0 mm at the archived 0.5 mm raster spacing.

| Arm | D28 F1 / 2 mm echo cover | Calibration F1 / 2 mm echo cover | Retrospective F1 / 2 mm echo cover |
|---|---|---|---|
| MA0 | 94.57% / 99,226 of 101,691 | 96.98% / 16,635 of 16,975 | 95.04% / 44,725 of 45,750 |
| MA1 | 88.68% / 94,517 | 92.81% / 16,298 | 90.31% / 43,347 |
| MA2 | 87.93% / 93,671 | 92.07% / 16,066 | 89.56% / 42,585 |
| MA3 | 90.91% / 97,124 | 94.19% / 16,345 | 91.93% / 43,574 |
| MA4 | 91.14% / 97,250 | 94.19% / 16,349 | 91.94% / 43,596 |

On D28 the selected detector's single-view fusion recovered 929 echo-supported bins and lost 2,925. MA4 reduced the net loss from 1,996 to 1,976 bins. It increased fused points from 343,268 to 345,655 and points farther than 5 mm from the registered reference from 23,825 to 24,245. The archived count was 18,771/343,711. On retrospective, the selected detector recovered 277 echo bins and lost 1,428 despite reducing the outlier count from 7,680/156,530 to 7,076/150,980. Neither variant improved coverage by the frozen 0.5 percentage point margin or preserved 99% of baseline echo-covered support.

### Where information was lost

The evaluator retains separate counts for geometric hit, verified echo, NONE prediction at a qualified echo, depth mismatch, threshold rejection, 3D correspondence and fusion. The same-ray projection is checked against the original measurements. The entire annotated posterior target surface, first-hit faces and verified echo samples are separate fixed domains. V16.1's D28 12,208/20,055 and retrospective 5,166/8,845 count **qualified, same-instance occupancy of first-hit bins**. The earlier 98.4% R5 benchmark was macro distance coverage of a fixed, echo-supported R2 set on nine matched anatomies. Our 2 mm first-hit coverage uses nearest distance to face samples with cross-part proximity allowed. Our echo cover uses verified echo locations. These more permissive geometric coverage metrics cannot be interpreted as V16.1 qualified bin retention. All quantities describe simulator measurements.

The largest demonstrated Model A opportunity consists of verified echo support missing from the reconstructed archive. None of the attempted changes recovered this support consistently. Acquisition coverage and unsupported geometric rays bound the opportunity before detector error. The per-anatomy 3D tables retain additional support and losses even when net improvement is absent. In E1, s0727 gained five first-hit bins near left L5 SAP and lost one, s1372 gained four near right L3 TP, and s1123 gained eleven near L3 SP and lost two. These are registered, distance-based coverage observations.

## End-to-end evaluation

E1 and E2 reran frozen J-Long, G0, A1, E2 graph construction, signed edge estimation, constrained H2 and historically authorized H3 routing, S2 and P2. P2 falls back to A1 recomputed on the respective new geometry. Frozen official R2/G0 was also applied to each new cloud. The run made no fitting-only compatibility adjustment because none of the reconstruction arms passed the reconstruction gate and all supported the original feature interface.

Native points use the V8/V8.1 qualification and ownership transfer. Shared support uses the intersection of fixed 3 mm identity-qualified echo bins whose measured neighbors are within 2 mm in both reconstructions. The fixed metric requires that the nearest measure within 2 mm has the correct part, level and side. Carried Sacrum has separate part identity and no lumbar level. A missing measurement and an unresolved lumbar result both fail the fixed task. No nearest neighbor evaluation reuses a baseline vertex index on a new cloud.

| Cohort | Arm | Native correct / qualified | Fixed part, level and side | Fixed lumbar only | Shared gains | Shared damage | Shared preservation |
|---|---|---|---|---|---:|---:|---:|
| D28 | E0 | 30,506/33,796 | 45,058/51,113 | 12,607/17,592 | 0 | 0 | 100% |
| D28 | E1 | 27,270/31,176 | 43,734/51,113 | 11,764/17,592 | 1,291 | 1,940 | 95.61% |
| D28 | E2 | 24,542/31,218 | 42,274/51,113 | 10,311/17,592 | 972 | 3,078 | 93.04% |
| Calibration | E0 | 5,934/6,268 | 7,221/8,190 | 2,198/2,998 | 0 | 0 | 100% |
| Calibration | E1 | 5,618/5,811 | 6,920/8,190 | 1,953/2,998 | 210 | 441 | 93.80% |
| Calibration | E2 | 5,609/5,813 | 6,910/8,190 | 1,939/2,998 | 206 | 448 | 93.71% |
| Retrospective | E0 | 11,625/14,083 | 20,103/23,485 | 4,874/7,548 | 0 | 0 | 100% |
| Retrospective | E1 | 10,833/12,855 | 19,943/23,485 | 4,908/7,548 | 923 | 783 | 96.03% |
| Retrospective | E2 | 10,623/12,879 | 19,747/23,485 | 4,698/7,548 | 704 | 761 | 96.14% |

E1's higher native retrospective accuracy, 84.27% against 82.55%, accompanies a loss of 1,228 qualified reconstructed points. On the fixed full-identity domain the change is −0.68 percentage points with a paired anatomy-bootstrap 95% interval of [−2.62, +1.44]. The D28 change is −2.59 [−4.49, −1.13] and calibration is −3.68 [−10.39, +0.59]. The retrospective lumbar-only improvement is 34 fixed bins. The full fixed domain recorded no newly catastrophic anatomy under the 20% threshold. On fixed lumbar-only support, s0720 newly crosses it in E1 and s0058, s0720 and s1379 cross it in E2. On s1379, E2 has 0/1,747 qualified lumbar points correct under a one-level shift. Sacrum correctness masks the severity in the combined score.

On retrospective, the E0/E1/E2 Perfect Cluster Oracle totals are 13,428/14,083, 12,236/12,855 and 12,224/12,879. The completed actor candidate ceilings are 12,268, 11,335 and 11,241 on these respective denominators. On D28 the corresponding ceilings are 32,290, 29,392 and 28,301. The evaluator qualification for E2 edges differs with the reconstructed geometry. Correct qualified offsets changed from 953/970 to 909/932 and 892/916 on D28, and from 390/415 to 350/367 and 370/388 on retrospective. Local relation accuracy can therefore remain high while the usable graph and absolute hypotheses degrade. Original R2/G0 scored 28,358/34,023, 6,014/6,268 and 11,633/14,083. On the selected detector, R2/G0's fixed full-identity counts were 42,108, 6,663 and 19,761, and with MA4 they were 42,275, 7,227 and 19,298. These belong to the corresponding fixed denominators above.

### Difficult cases

| Anatomy | Archived P2 | E1 native | E2 native | E0 → E1 fixed full identity |
|---|---|---|---|---|
| s0727 | 548/765 | 577/708 | 571/716 | 1,335 → 1,300 |
| s1372 | 104/1,168 | 351/1,072 | 110/1,078 | 1,390 → 1,522 |
| s1233 | 770/1,443 | 925/1,316 | 876/1,321 | 1,558 → 1,666 |
| s1395 | 684/916 | 465/805 | 558/805 | 1,306 → 1,365 |
| s1391 | 0/885 | 0/857 | 0/855 | 750 → 720 |
| s1123 | 368/1,125 | 572/1,097 | 329/1,096 | 437 → 504 |
| s1405 | 763/1,436 | 739/1,290 | 774/1,293 | 1,835 → 1,827 |

- s0727 improves on native points but loses fixed support. The ceiling remains close to the chosen map and the earliest remaining bottleneck is representation.
- s1372 improves in E1 before P2 replacement. Its 515/1,072 candidate ceiling remains far below the 981/1,072 cluster ceiling. E2 removes most of the actual E1 benefit despite similar native representation. Candidate grouping and selection remain consequential.
- s1233 reaches the available E1 ceiling of 925. The 1,195-point cluster oracle shows remaining opportunity in generating feasible assignments. The previously reported 878-point R2/G0 and 844-point experimental results use the original domain.
- s1395 loses native target support and accuracy. Its gain on combined fixed identity includes Sacrum and cannot establish better lumbar labeling. Its E1 native point count is below the archived 754-point experimental result on the original domain.
- s1391 retains a systematic absolute shift. The best existing experimental C1/U3 result, 884/885, belongs to the archived original-geometry comparator and was separate from this pipeline.
- s1123 improves when the selected detector changes the measured inputs to A1. E2's reduced candidate ceiling and change in emitted labels show the sensitivity to additional fused evidence.
- s1405 remains limited by candidate availability. E1 corrects 739/1,290 while its completed candidate ceiling is 741 and the cluster ceiling is 1,179.
- The 44-case CSV records native and fixed counts, changes of support, oracle gaps, graph feasibility, strict and high-coverage instance recovery, and previous official results for each anatomy.

## Execution and release

| Stage | HiPerGator job | Result |
|---|---:|---|
| Archived data audit and supervision | 55268363 | Completed in 1m45s |
| Fifteen fits and synchronized surface inference | 55268427 | Completed in 4m23s on one NVIDIA L4 |
| Frozen downstream inference on E0–E2 | 55268940 | Completed in 8m05s |
| Common-domain scoring | 55270005 | Completed in 4m28s |
| Review data and matched-domain tables | 55270637 | Completed in 1m46s |
| CPU regressions | 55270422 | 37 passed |

The final physical evaluation fixes unsigned input subtraction in archived image column projection. The initial evaluator attempts failed on an import and a metric field name. A completed preliminary evaluation with unsigned projection was retained separately, and every fixed-domain result in this report comes from the corrected rerun. Actor reconstructions had already used signed columns. Peak recorded CUDA allocation by fit and exact fit/inference times are in the receipts. Chromium verified the existing offline viewer, the 44-case catalog, geometry switching, the original V16.4 review layers, E2 graph display, each reconstruction's vertex alignment and on-demand evaluator loading.

View `review/viewer/index.html` from the extracted ZIP. The archive contains the original viewer with a reconstruction switch, the E1/E2 graph and numbering data, and complete raw and fused measured data in `clouds`. The browser displays a stride sample in the raw-points mode. The NPZ payload retains every original measurement. The experimental review is separate from the archived scan-to-numbering replay.

## Next research decision

Prioritize reconstruction validation on the observable anatomy: preserve F7-supported geometry while measuring the marginal value of candidate detections on qualified fixed lumbar support. Keep frozen J-Long as a comparator until a reconstruction clears that gate. The present experiment does not establish that retraining Model B will remedy these failures. All 44 anatomies remain development-exposed. Clinical validation is `NOT_ESTABLISHED`. Phase 1 remains open and Phase 2 remains outside scope.
