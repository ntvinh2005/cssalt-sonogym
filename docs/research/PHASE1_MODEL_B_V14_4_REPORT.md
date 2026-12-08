# Phase 1 Model B V14.4

Offline, one-round rescan replay compares targeted stations with raster continuation on the same archived acquisition. The pilot uses the frozen V14.3-selected numbering policy, Model A frame-level returns, the J-Long checkpoint and the existing G0 decoder.

## Result

**Offline gate fails.** Compared with raster continuation, targeted replay changes correct initial qualified raw returns by -9,278. It changes them by -8,791 versus the initial scan and damages 10,753/16,157 initially correct returns. 1 anatomies have both newly revealed qualified support and more correct initial returns than raster continuation.

## 1. Archived acquisition and measured replay

**Criterion.** Verify synchronized B-mode, pose/calibration records, station success and failure receipts, frozen frame-level Model A returns and raw-to-fused correspondence. Compare D1 and D2 at equal attempted station cost and require D2 to improve initial evidence quality against D0 and D1, show useful targeted benefits in at least two anatomies, and damage at most 1% of initially correct returns.

### 1.1 Method

Withhold lanes whose ID is 1 modulo 3. Fuse only Model A returns belonging to valid initial stations at the original 1.5 mm resolution. Rerun frozen recognition, clustering and numbering from those measurements. Initial observations alone determine Sacrum, absolute shift and relative association triggers. Convert a disputed region to planned station coordinates via an affine fit on observed synchronized contacts. Rank unrevealed stations by proximity and pose diversity. Request at most 32 stations once. D1 reveals the same number in raster order, including failed attempts. If no request triggers, both arms retain the initial map at zero cost. D3 uses all archived observations after the requests are sealed.

The archive broker holds withheld returns and station success flags. The targeting function receives only planned nominal station coordinates, observed initial contacts and initial derived anatomy. Supplementary returns first become available after the selected station IDs are recorded. The live setup in the archived acquisition used inherited simulator contact and transit assistance.

Full replay verifies original Model A fusion XYZ. A stable raw return ID maps to its original qualified full-raster voxel label and to its representative in each newly fused result. Initial-domain comparisons use the identical raw return IDs across arms. The added and expanded domains have their own denominators and are reported separately. This is a repeated-observation metric with voxel-projected qualification. Fused vertex indices can differ across acquisitions. Correct L5 requires a first group labeled L5 whose projected qualified support is predominantly L5.

### 1.2 Setup

Five prespecified exposed anatomies include three D28 development sessions and two retrospective diagnostic sessions. Their image and pose checksums and frozen Model A raw cache hashes are verified. Model A output from each valid frame is replayed once from the original archive. J-Long and G0 rerun independently on each reconstructed map. Replay job `54699603` uses three CPUs on `anest-dept`. Inventory job `54698683` sealed all 44 rows and stopped while printing a counter. Replay resumed from that sealed inventory. [Reproduce the run](../../experiments/multi_anatomy/stage1_model_b_v14_3_v14_4/REPRODUCE.md).

| Archive component | Available | Exposed sessions |
| --- | --- | --- |
| b_mode | 44 | 44 |
| capture_summary | 44 | 44 |
| poses | 44 | 44 |
| raw_correspondence | 44 | 44 |
| raw_returns | 44 | 44 |
| station_receipts | 44 | 44 |

| Anatomy | Cohort | Valid initial frames | Matched attempts | Trigger |
| --- | --- | --- | --- | --- |
| s1391 | D28 | 372 | 32 | B |
| s1123 | D28 | 584 | 0 | — |
| s0703 | D28 | 603 | 32 | A |
| s1372 | retrospective | 566 | 32 | B |
| s1233 | retrospective | 568 | 32 | B |

### 1.3 Results

| Arm | Correct initial raw returns | Correct new raw returns | Valid extra frames | Previously correct preserved | Previously correct damaged |
| --- | --- | --- | --- | --- | --- |
| D0 | 16,157/36,872 (43.8%) | — | 0 | 16157 | 0 |
| D1 | 16,644/36,872 (45.1%) | 815/2,267 (36.0%) | 121 | 16028 | 129 |
| D2 | 7,366/36,872 (20.0%) | 49/222 (22.1%) | 109 | 5404 | 10753 |
| D3 | 17,142/36,872 (46.5%) | 7,098/14,483 (49.0%) | 1274 | 13331 | 2826 |

| Anatomy | Cohort | Trigger | Arm | Extra attempts | Valid extra frames | Initial correct | New correct | Expanded correct | Qualified voxels | Correct initial preserved | Correct initial damaged | Anchor valid · profiles | Correct eligible L5 | CPU s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s1391 | D28 | B | D0 | 0 | 0 | 4/6,957 (0.1%) | — | 4/6,957 (0.1%) | 752 | 4 | 0 | True · 3 | True | 2.24 |
| s1391 | D28 | B | D1 | 32 | 29 | 0/6,957 (0.0%) | 0/762 (0.0%) | 0/7,719 (0.0%) | 798 | 0 | 4 | True · 3 | False | 2.01 |
| s1391 | D28 | B | D2 | 32 | 23 | 4/6,957 (0.1%) | 0/44 (0.0%) | 4/7,001 (0.1%) | 764 | 4 | 0 | True · 3 | True | 2.08 |
| s1391 | D28 | B | D3 | all | 170 | 0/6,957 (0.0%) | 0/1,944 (0.0%) | 0/8,901 (0.0%) | 885 | 0 | 4 | True · 3 | False | 2.91 |
| s1123 | D28 | — | D0 | 0 | 0 | 947/4,413 (21.5%) | — | 947/4,413 (21.5%) | 786 | 947 | 0 | True · 3 | True | 2.91 |
| s1123 | D28 | — | D1 | 0 | 0 | 947/4,413 (21.5%) | — | 947/4,413 (21.5%) | 786 | 947 | 0 | True · 3 | True | 0.00 |
| s1123 | D28 | — | D2 | 0 | 0 | 947/4,413 (21.5%) | — | 947/4,413 (21.5%) | 786 | 947 | 0 | True · 3 | True | 0.00 |
| s1123 | D28 | — | D3 | all | 262 | 1,771/4,413 (40.1%) | 551/1,948 (28.3%) | 2,322/6,361 (36.5%) | 1125 | 947 | 0 | True · 3 | True | 3.93 |
| s0703 | D28 | A | D0 | 0 | 0 | 8,883/9,683 (91.7%) | — | 8,883/9,683 (91.7%) | 1265 | 8883 | 0 | True · 3 | True | 3.73 |
| s0703 | D28 | A | D1 | 32 | 32 | 8,899/9,683 (91.9%) | 430/430 (100.0%) | 9,329/10,113 (92.2%) | 1274 | 8861 | 22 | True · 3 | True | 3.38 |
| s0703 | D28 | A | D2 | 32 | 29 | 91/9,683 (0.9%) | — | 91/9,683 (0.9%) | 1265 | 0 | 8883 | True · 3 | False | 3.75 |
| s0703 | D28 | A | D3 | all | 299 | 8,982/9,683 (92.8%) | 4,373/4,561 (95.9%) | 13,355/14,244 (93.8%) | 1575 | 8836 | 47 | True · 3 | True | 4.66 |
| s1372 | retrospective | B | D0 | 0 | 0 | 9/6,473 (0.1%) | — | 9/6,473 (0.1%) | 942 | 9 | 0 | True · 3 | False | 3.87 |
| s1372 | retrospective | B | D1 | 32 | 29 | 5/6,473 (0.1%) | 0/543 (0.0%) | 5/7,016 (0.1%) | 956 | 5 | 4 | True · 3 | False | 3.96 |
| s1372 | retrospective | B | D2 | 32 | 26 | 5/6,473 (0.1%) | 0/111 (0.0%) | 5/6,584 (0.1%) | 946 | 5 | 4 | True · 3 | False | 3.95 |
| s1372 | retrospective | B | D3 | all | 253 | 623/6,473 (9.6%) | 185/2,703 (6.8%) | 808/9,176 (8.8%) | 1168 | 5 | 4 | True · 3 | True | 5.19 |
| s1233 | retrospective | B | D0 | 0 | 0 | 6,314/9,346 (67.6%) | — | 6,314/9,346 (67.6%) | 1263 | 6314 | 0 | True · 3 | True | 3.25 |
| s1233 | retrospective | B | D1 | 32 | 31 | 6,793/9,346 (72.7%) | 385/532 (72.4%) | 7,178/9,878 (72.7%) | 1276 | 6215 | 99 | True · 3 | True | 3.27 |
| s1233 | retrospective | B | D2 | 32 | 31 | 6,319/9,346 (67.6%) | 49/67 (73.1%) | 6,368/9,413 (67.7%) | 1269 | 4448 | 1866 | True · 3 | True | 3.26 |
| s1233 | retrospective | B | D3 | all | 290 | 5,766/9,346 (61.7%) | 1,989/3,327 (59.8%) | 7,755/12,673 (61.2%) | 1443 | 3543 | 2771 | True · 3 | True | 4.39 |

### 1.4 Reading it

- The four triggered cases received 128 attempts per arm. Targeted returns provided only 222 new qualified raw observations, versus 2,267 for ordinary replay. Targeted accuracy on shared initially observed returns fell sharply.
- **s0703** triggered on competing Sacrum evidence despite 8,883/9,683 correct initial returns. Targeted acquisition recovered 29 frames and zero new qualified target returns, then reduced initial correctness to 91. Of the 8,883 formerly correct returns, 8,862 shifted by one level. Ordinary replay achieved 8,899 correct with the same 32 attempts.
- **s1123** achieved 947/4,413 initially and emitted no request. It had a valid anchor with three agreeing profiles. D3 raised comparable correct returns to 1,771. The trigger missed a low-quality result even though the full bank contained useful evidence.
- **s1391** triggered on absolute ambiguity. D2 preserved four correct initial returns compared with zero for D1 and added 44 qualified returns, all numbered incorrectly. This is the only targeted advantage over D1 on the original domain and leaves the initial failure unresolved.
- **s1233** gained five correct initial returns with D2 and lost 1,866 previously correct assignments. Ordinary replay gained 479 net. **s1372** stayed at five initial correct returns with both policies. The full archive reaches 623 on its fixed initial domain, showing that the tested small targeted batch failed to recover evidence available elsewhere in the archive.
- The live branch remains gated off. The evidence comes from archive replay.

### 1.5 Files

`replay_inventory.json` inventories public artifacts. `replay_decision.json` records the offline gate and the per-anatomy results. The actor and evaluator review pages show initial coverage, disputed target, planned requests, returned contacts, newly revealed measurements and the updated maps with original measured XYZ retained in the NPZ files.

Phase 1 remains open. All cohorts retain development exposure. Phase 2 is outside scope and clinical validation is `NOT_ESTABLISHED`.
