# Model B V13.4-A per-anatomy results and failure mechanisms

**Track-first alignment reduced extreme errors on R2 in isolation. The combined verifier and conservative map did not retain that improvement.** These are the twelve development-exposed anatomies. The tracked counts use evaluator-only qualified owner labels after actor sealing.

## 1. Method and setup

The denominator contains all qualified TP, SAP and SP target points. The same exact point indices enter every rule on an anatomy. The Perfect column is the maximum target-point count given one level per frozen cluster. Conditioned B5 counts the B5-correct points inside the exact Perfect Oracle mask. The whole-case verifier pool selects one frozen candidate map per anatomy with reference assistance. Strict counts use the frozen 85%-purity, 50%-coverage matching. s1404 is the previously fixed positive control.

## 2. Results

| Anatomy | Qualified points | R2/B0 correct | R2/B2 correct | R2/B3 correct | R2/B5 correct / assigned | R2/B5 best correct | B5 correct in Perfect mask / mask size | Pool correct | B0 → B5 strict / eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s0344 | 1,462 | 4 | 913 | 913 | 0 / 0 | 4 | 0 / 1,447 | 1,430 | 0 → 0 / 23 |
| s0727 | 765 | 443 | 334 | 336 | 345 / 363 | 436 | 345 / 534 | 444 | 11 → 9 / 17 |
| s0912 | 1,310 | 1,246 | 1,161 | 1,041 | 1,039 / 1,040 | 1,246 | 1,039 / 1,295 | 1,289 | 20 → 14 / 21 |
| s0963 | 1,056 | 919 | 842 | 842 | 1,028 / 1,034 | 1,029 | 1,028 / 1,034 | 1,029 | 19 → 20 / 20 |
| s0965 | 942 | 905 | 736 | 736 | 905 / 906 | 905 | 905 / 918 | 905 | 22 → 22 / 22 |
| s1233 | 1,443 | 775 | 580 | 580 | 183 / 953 | 183 | 163 / 1,300 | 775 | 11 → 2 / 23 |
| s1287 | 904 | 870 | 617 | 674 | 812 / 832 | 872 | 812 / 875 | 872 | 15 → 12 / 17 |
| s1372 | 1,168 | 84 | 271 | 271 | 6 / 817 | 86 | 1 / 1,051 | 416 | 1 → 0 / 19 |
| s1383 | 1,715 | 1,635 | 1,559 | 1,473 | 1,635 / 1,646 | 1,636 | 1,635 / 1,643 | 1,636 | 20 → 20 / 21 |
| s1387 | 1,412 | 1,335 | 1,160 | 1,208 | 1,335 / 1,340 | 1,335 | 1,335 / 1,380 | 1,335 | 18 → 18 / 20 |
| s1395 | 916 | 634 | 614 | 614 | 617 / 747 | 617 | 612 / 779 | 634 | 11 → 10 / 17 |
| s1404 | 990 | 980 | 859 | 859 | 859 / 860 | 889 | 859 / 985 | 980 | 18 → 13 / 19 |

| Case | Earliest supported limitation in V13.4-A | Measured evidence |
| --- | --- | --- |
| s0344 | Ranking and conservative absolute confidence | On R2, B2 and B3 numbered 913/1,462 correctly, including 197/229 true L5 points. The sealed C4 candidate numbered 1,430 points and was present in the verifier pool. The best-estimate B5 followed an incorrect map and recovered only 4 points. Conservative B5 abstained on the entire anatomy. The alternative existed and the verifier failed to favor it. |
| s1372 | Multi-track alignment before absolute numbering | The independent hypotheses retained all four qualified L3 track clusters, IDs 91, 92, 97 and 99. B1 offered one clean single-track L3 observation. Each of B2 and B3 contained 24 retained L3-containing groups with mixed qualified owners and no clean group. B2 still corrected 138/321 L3 points and reached 271/1,168 overall. B5 selected no correct L3 points. The whole-case verifier pool reached 416 correct points against a 1,051-point membership ceiling. |
| s1233 | Relative association and candidate ranking | B2 improved correct L2 points from 8 to 23 while reducing correct L3 points from 203 to 116. It did not preserve the baseline caudal segment. Correct L5 and L4 points fell from 276 and 288 to 240 and 201. B5 reduced them to 75 and 9. The verifier pool selected the archived baseline with 775 points. V13.3 reference-assisted grouping previously reached 1,293 points, which shows room for better grouping. |
| s1395 | Abstention trade-off | R2/B5 labeled 747/916 points and numbered 617 correctly. V13.3 C4 assigned zero. The V13.2 R2/B0 benchmark was stronger at 634 correct points over 704 assignments. JH/B5 best-estimate reached 781/916, but JH/B5 conservative reached 208/916. |
| s1404 | Preservation loss on a successful control | R2/B5 retained 859/990 correct points and 13/18 strict structures, compared with 980/990 and 18/18 on R2/B0. The verifier pool contains a 980-point alternative. |

## 3. Interpretation and evidence

The measured s1372 result distinguishes preservation of independent ordinal observations from successful cross-track association. The search retained useful input observations and lost the clean grouping before choosing an absolute start. s0344 had a materially correct whole-map alternative and failed at the later recognition and confidence decisions. s1233 needs better preservation of the caudal segment and a candidate that resolves the L2/L3 overlap. On s1395 the new rule avoided the previous complete abstention with a smaller number of correct labels than the original selected baseline.

On s0344, the shared verifier scored the wrong V13.2 candidate 0.9046 and the 1,430-point V13.3 candidate 0.9017. Both fell within the frozen 0.025 margin. The latter alternative was second among 18 unique maps. The disagreement made B5 abstain, and the best estimate followed the higher-ranked wrong map. On s1233, the 775-point archived R2 candidate was seventh among 17 unique maps. The top map had 183 correct points and a score of 0.8895. On s1372 the best 416-point map was sixteenth among 18. These are shared scores within each anatomy and configuration.

`failure_cases.json` contains the exact per-level qualification and the point and strict-instance confusion matrices for all four representations. The separate evaluator review displays these matrices and the whole-case and Perfect Oracles. The actor review displays the same measured geometry with no reference arrays.

[Main V13.4-A report](PHASE1_MODEL_B_V13_4A_REPORT.md) · [Archived failure audit](PHASE1_MODEL_B_V13_3_FAILURE_CASES.md)
