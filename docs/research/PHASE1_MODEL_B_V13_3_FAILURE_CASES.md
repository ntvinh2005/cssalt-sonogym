# Model B V13.3 failure cases

This audit reproduces the frozen V13.2 numbering on all twelve development-exposed anatomies. It traces three named failures and a successful control without fitting any association parameters.

## Result

**The three cases failed at different decisions.** s0344 had a complete compatible sequence in the beam and chose a displaced start after anchor scoring. s1372 had no owner-compatible L3 candidate. s1233 started correctly and ranked a mixed L2/L3 sequence above fully compatible alternatives.

| Anatomy | Correct target points | Incorrect assigned | Unassigned | Strict numbering / recovered clusters | Earliest confirmed failure |
| --- | ---: | ---: | ---: | ---: | --- |
| s0344 | 4/1,462 (0.3%) | 1,207 | 251 | 0/23 | Anchor cost reversed the relative ranking |
| s1372 | 84/1,168 (7.2%) | 728 | 356 | 1/15 | Cross-track grouping admitted no unmixed L3 candidate |
| s1233 | 775/1,443 (53.7%) | 369 | 299 | 11/22 | Sequence ranking preferred a mixed L2/L3 group and a weak fifth position |
| s1404 | 980/990 (99.0%) | 1 | 9 | 18/18 | Successful control |

## 1. Reproduce the frozen V13.2 baseline

`workflows/multi_anatomy/stage1_landmark_v133_diagnose.py` replays the archived methods and computes the offline case traces.

**Criterion.** Reproduce the original per-point maps and per-case numerical scores using the exact measurements and memberships. Use the V13.2 configuration selected on calibration.

### 1.1 Method

- Verify V12 memberships, measured coordinates and vertex indices through the frozen scene loader. Verify the V13.2 selection, evaluator repair receipt, actor freeze, per-case actor hashes and dependent source manifests.
- Compare absolute-level, relative-slot, side and flag arrays against the frozen actor files. Compare the complete score records against the sealed retrospective benchmark.
- Use V8 strict one-to-one membership matching at 0.50 coverage without a level constraint for the matched-instance confusion matrices. Use all originally qualified target points, including unassigned points, for the point matrices.
- Select the successful control by maximum overall target accuracy among R2/B4 cases with an exact observed chain and outside the three specified failures. Break ties by lexicographically greatest ID.

### 1.2 Setup

| Item | Setting |
| --- | --- |
| Evaluation job | `54584168`, `anest-dept`, two CPU cores, 12 GB |
| Frozen V13.2 release | `$root/stage1-model-b-v13-2-20261207` |
| Prior and actor measurements | `$root/stage1-model-b-v13-1-20261207`, V10.1, V11.1 and targeted V12 |
| Selected comparison | R2/B4, consensus margin 0.25 |
| Replay accounting | 12 anatomies × 4 clustering inputs × 5 numbering arms, no cases dropped |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
out="$root/stage1-model-b-v13-3-20261207"
cd "$out/checkout"
sbatch --account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=12G \
  --time=00:20:00 --job-name=sg-v133-diagnose --output="$out/diagnose-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$project-runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v133_diagnose "$root" "$out"
```

### 1.3 Results

**Pass.** All 240 method–input–anatomy results match the archived maps and scores. The original 14,083 target points and 239 eligible anatomy instances are preserved.

| Frozen input | V13.2 method | Correct / assigned target points | Strict / 75% numbering |
| --- | --- | ---: | ---: |
| A0 | B0 | 7,804/9,677 | 128/239 and 120/239 |
| A0 | B2 | 6,994/7,267 | 118/239 and 107/239 |
| A0 | B3 | 6,682/8,149 | 109/239 and 96/239 |
| A0 | B4 | 7,867/9,555 | 128/239 and 114/239 |
| A0 | B4/best | 10,274/12,080 | 169/239 and 153/239 |
| J0 | B0 | 8,904/9,899 | 139/239 and 129/239 |
| J0 | B2 | 8,296/10,707 | 139/239 and 130/239 |
| J0 | B3 | 8,569/10,995 | 144/239 and 135/239 |
| J0 | B4 | 9,727/12,260 | 162/239 and 150/239 |
| J0 | B4/best | 9,727/12,260 | 162/239 and 150/239 |
| JH | B0 | 9,656/10,659 | 155/239 and 150/239 |
| JH | B2 | 8,337/9,676 | 140/239 and 133/239 |
| JH | B3 | 8,500/9,864 | 143/239 and 136/239 |
| JH | B4 | 9,498/11,423 | 159/239 and 150/239 |
| JH | B4/best | 10,388/12,586 | 172/239 and 162/239 |
| R2 | B0 | 7,650/8,534 | 132/239 and 120/239 |
| R2 | B2 | 8,293/10,136 | 141/239 and 131/239 |
| R2 | B3 | 8,614/10,457 | 144/239 and 134/239 |
| R2 | B4 | 9,830/12,294 | 166/239 and 152/239 |
| R2 | B4/best | 9,940/12,500 | 167/239 and 153/239 |

### 1.4 Reading it

- V13.2 B0 is the previous anchor-only comparator. The V13.3 experiment names the locked V13.2 B4 method as its B0.
- The three specified cases account for 2,304/2,464 (93.5%) of wrong assigned target points. The nine-case complement remains a post-hoc concentration diagnostic.
- The fixed control is s1404. Its target accuracy is 980/990 (99.0%).

### 1.5 Files

| File | Contents |
| --- | --- |
| `failure_cases.json`, `failure_cases.sha256` | Whole-cohort replay records, source hashes, original selection lineage and the four diagnostic cases |
| `diagnose-54584168.log` | Completed replay across all twelve anatomies |

## 2. Trace the first failing decision

**Criterion.** Attribute a stage only when the frozen replay or a single-stage intervention supports it. Separate alternate search from changes to measurement and group support.

### 2.1 Method

A qualified cluster owner requires at least three target points with at least 85% owner agreement. A group agrees with one owner if all of its resolved cluster owners share the level. Unresolved owners supply no evidence for purity. An owner-compatible chain uses one such group per eligible reference level, preserves order and the original gap rules, and reuses no member. Check feasibility without the frozen beam, retaining distinct used-member prefixes. Replay the original beam and one wider beam with unchanged position candidates and objective. A pure shift changes only emitted labels, keeps relative positions, and makes levels outside L1–L5 unassigned.

### 2.2 Setup

| Setting | Value |
| --- | --- |
| Original beam per position and search limit | 4 and 32 |
| Wider beam per position and search limit | 16 and 128 |
| Candidate seed radius | 9.52 mm, 0.33 × 28.84 mm fitting spacing |
| Fitting L5 gap | 38.46 mm |
| Anchor residual cutoff and scale | 2.6 standard units and 9.41 mm combined edge and gap scale |
| Consensus margin | 0.25 |
| Diagnostic scope | Three exposed failures and successful control s1404 from §1 |

Reproduce using the same command in §1.2.

### 2.3 Results

**Widening the beam changed none of the four target-point or strict-numbering counts.** The exact feasibility check distinguishes a missing compatible group from a surviving sequence ranked below the winner.

| Case | Qualified tracks at L5 / L4 / L3 / L2 / L1 | Correct-start absolute rank | Full compatible relative paths, frozen / wider | Full compatible absolute rank, frozen / wider | Selected group owners, caudal first |
| --- | --- | ---: | ---: | ---: | --- |
| s0344 | 5 / 5 / 4 / 5 / 5 | 3 | 2 / 4 | 3 / 3 | L4 → L3 → L2 → L1 → unqualified |
| s1372 | 5 / 4 / 5 / 5 / 5 | 13 | 0 / 0 | — / — | L4/L5 → L2/L3 → L1/L2 → unqualified → unqualified |
| s1233 | 5 / 5 / 5 / 5 / 4 | 1 | 9 / 30 | 13 / 38 | L5 → L4 → L2/L3 → L1 → unqualified |
| s1404 | 5 / 5 / 4 / 4 / 3 | 1 | 1 / 1 | 1 / 1 | L5 → L4 → L3 → L2 → L1 |

| Case | Original edge (mm) | S1 edge (mm) | Qualified measured edge (mm) | S1 signed / absolute error (mm) | Fitting-derived interval (mm) | Qualified L5 points / eligible instances | Emitted start |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| s0344 | -32.56 | -52.33 | -61.11 | +8.78 / 8.78 | [-64.81, -39.85] | 229 / 5 | L5 |
| s1372 | -27.53 | -47.29 | -52.73 | +5.44 / 5.44 | [-59.77, -34.82] | 145 / 3 | L5 |
| s1233 | -29.35 | -49.12 | -53.06 | +3.94 / 3.94 | [-61.60, -36.64] | 337 / 5 | L5 |
| s1404 | -51.91 | -71.68 | -57.00 | -14.68 / 14.68 | [-84.16, -59.20] | 375 / 5 | L5 |

All four corrected anchors are valid. The qualified measured edge is a geometric proxy for the transition. The s1404 control succeeds with a larger absolute edge residual than any of the three failures.

| Case and hypothesis | Rank | Relative score | Anchor cost | Reverse cost | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| s0344 selected | 1 | 14.969 | 0.416 | 0.000 | 14.553 |
| s0344 compatible full | 3 | 15.185 | 0.942 | 0.000 | 14.243 |
| s1372 selected | 1 | 14.691 | 0.006 | 0.000 | 14.685 |
| s1372 compatible start only | 13 | 13.846 | 0.967 | 0.380 | 12.500 |
| s1233 selected | 1 | 14.691 | 1.102 | 0.000 | 13.589 |
| s1233 compatible full | 13 | 14.430 | 1.398 | 1.140 | 11.892 |

**s0344.** The original R2 clusters recover all 23 eligible instances. The winning path starts at an owner-compatible L4 group, emits L5 there, and fills its fifth slot with a cranial group that has no qualified owner. The existing true L5 group starts at −26.79 mm and leads a complete path present at rank 3. That path leads the selected path in the relative score by 0.216. Its additional anchor cost of 0.526 reverses the ranking, and the final 0.310 score deficit exceeds the 0.25 consensus margin. The corrected anchor is 8.78 mm cranial to the qualified measured edge and makes the wrong first group closer to the 38.46 mm expected L5 gap. The primary error is absolute start selection with omission of the available L5 group. The represented L4 through L1 order is coherent. A −1 relabeling restores 1,207 points and 18 strict structures. Correcting the edge or first represented level allows the search to restore the omitted group and recover 1,430 points and all 23 structures.

**s1372.** The first group mixes L4 and L5 ownership, the second mixes L2 and L3, and the third mixes L1 and L2. The last two groups lack qualified owners. Four qualified L3 clusters survive track eligibility and same-track suppression. Every candidate with an L3 owner mixes adjacent L2 ownership, leaving no unmixed L3 candidate before the beam search. A correct-start path survives at rank 13 and still contains mixed groups. The 9.52 mm radius admits 11/60 direct adjacent-owner cross-track representative pairs and only 21/36 measured same-owner pairs. These are proximity counts. They do not identify the contribution of the fitted offset separately. Correcting only the measured edge leaves all results unchanged. Changing the start or grouping partly recovers the sequence, and a uniform −1 shift recovers 406 points while a −2 shift recovers 322. The remaining gap under the combined interventions leaves unresolved score, search and representation effects. The frozen ceiling of 1,051/1,168 points and 15/19 instances allows substantial improvement within current memberships.

**s1233.** The selected L5 and L4 groups have correct owners. The next selected group combines L2 and L3, then a true L1 group is assigned L2 and an unsupported cranial group occupies the last slot. The fully compatible chain survives at rank 13. It has a lower relative score, a larger anchor cost and a 1.140 reverse penalty. In the wider replay an owner-compatible competitor has the exact first group and anchor cost of the winner, but still loses on the relative and reverse terms. Pure shifts reduce accuracy. The result is a partially correct sequence with an internal grouping error. Correcting the measured edge or first identity leaves 775 correct points, and reference grouping raises recovery to 1,293 points and 22 strict instances.

| Shift applied to V13.2 B4 emitted labels | s0344 correct / strict | s1372 correct / strict | s1233 correct / strict |
| --- | ---: | ---: | ---: |
| -2 | 0 / 0 | 322 / 4 | 0 / 0 |
| -1 | 1,207 / 18 | 406 / 7 | 352 / 5 |
| +0 | 4 / 0 | 84 / 1 | 775 / 11 |
| +1 | 0 / 0 | 0 / 0 | 17 / 0 |
| +2 | 0 / 0 | 0 / 0 | 0 / 0 |

| V13.2 evaluator intervention | s0344 correct / strict | s1372 correct / strict | s1233 correct / strict |
| --- | ---: | ---: | ---: |
| A | 1,430 / 23 | 84 / 1 | 775 / 11 |
| Start | 1,430 / 23 | 336 / 7 | 775 / 11 |
| Relative | 1,445 / 23 | 306 / 7 | 1,293 / 22 |
| A+Relative | 1,445 / 23 | 306 / 7 | 1,293 / 22 |
| Start+Relative | 1,445 / 23 | 306 / 7 | 1,293 / 22 |
| C | 1,462 / 23 | 0 / 0 | 1,289 / 21 |
| AC | 1,462 / 23 | 477 / 10 | 1,289 / 21 |
| Perfect | 1,447 / 23 | 1,051 / 15 | 1,300 / 22 |

Oracle A supplies the qualified measured Sacrum edge. Start supplies the qualified first level. Relative builds owner-compatible groups with privileged support and reward. C supplies anonymous qualified memberships, and AC also supplies the measured edge. C and AC can change the set of assignable vertices, so their scores can exceed the frozen-cluster ceiling. These interventions have overlapping effects.

| Case | B3 correct / incorrect | B4 correct / incorrect | Newly correct / newly incorrect | Previous correct retained | B4 unassigned |
| --- | ---: | ---: | ---: | ---: | ---: |
| s0344 | 1 / 1,032 | 4 / 1,207 | 3 / 175 | 1 | 251 |
| s1372 | 60 / 532 | 84 / 728 | 24 / 196 | 60 | 356 |
| s1233 | 711 / 199 | 775 / 369 | 64 / 170 | 711 | 299 |
| s1404 | 958 / 0 | 980 / 1 | 22 / 1 | 958 | 9 |

### 2.4 Reading it

- The wider beam retained more compatible paths for s0344 and s1233 and kept the same failed winner in all three cases.
- s0344 motivates retaining and comparing alternate starts with the existing relative evidence. s1372 and s1233 motivate checking adjacent-level anatomy before awarding multi-track support and treating reverse agreement as relative evidence.
- Propagation added 541 incorrect and 91 correct assignments across the three failures. It preserved the existing correct assignments and amplified missing or incorrect upstream associations.
- Each failed case had a majority of qualified anatomical tracks at every vertebral level. Case evidence supports testing association and start ranking before changing clustering or acquiring more data.

### 2.5 Files

| File | Contents |
| --- | --- |
| `failure_cases.json` | Candidate group members and owners, full scored start lists and search ranks, 5-track support, per-cluster extent and confidence, propagation transitions, Oracle maps and shift results |
| Evaluator case comparison pages | Frozen labels, new labels, separate Oracle views and qualified reference overlays |

## 3. Confusion and five-track inventory

**Criterion.** Account for all qualified target points and all successfully matched frozen instances. Keep unassigned labels in the denominator.

### 3.1 Method

Each row is a reference level. Each cell gives its count and percentage of the row. The matched-instance matrix gives one vote per frozen strict match counted without a level constraint. A zero-support row shows zero percentages. The track inventory lists qualified reference vertex count, frozen R2 strict match ID, and its B4 level. A dash in the last two entries indicates unavailable strict match or no emitted level, respectively. Full per-cluster extent, ownership and confidence stay in the companion JSON.

### 3.2 Setup

Use the frozen R2/B4 outputs and the verified procedure in §1.2. Exact data accounting for the four cases appears below.

### 3.3 Results

**Pass.** The point and matched-instance matrices each sum to their recorded denominator. The case inventory separates measured reference support from strict R2 recovery and final numbering.

#### s0344

**Successfully matched frozen instances**

| Reference | L1 | L2 | L3 | L4 | L5 | UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 0 (0.0%) | 4 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| L2 | 0 (0.0%) | 0 (0.0%) | 5 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| L3 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 4 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| L4 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 5 (100.0%) | 0 (0.0%) |
| L5 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 5 (100.0%) |

Signed errors among assigned labels, +1 18.

**Qualified target points**

| Reference | L1 | L2 | L3 | L4 | L5 | UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 0 (0.0%) | 275 (99.3%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 2 (0.7%) |
| L2 | 0 (0.0%) | 0 (0.0%) | 353 (99.2%) | 0 (0.0%) | 0 (0.0%) | 3 (0.8%) |
| L3 | 0 (0.0%) | 0 (0.0%) | 1 (0.3%) | 282 (94.0%) | 0 (0.0%) | 17 (5.7%) |
| L4 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 297 (99.0%) | 3 (1.0%) |
| L5 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 3 (1.3%) | 226 (98.7%) |

Signed errors among assigned labels, +0 4, +1 1,207.

**Five-track inventory**

| Reference | TP-A | TP-B | SAP-A | SAP-B | SP |
| --- | --- | --- | --- | --- | --- |
| L1 | 92 / 57 / L2 | 58 / 54 / L2 | 5 / — / — | 14 / 46 / L2 | 108 / 60 / L2 |
| L2 | 67 / 65 / L3 | 110 / 63 / L3 | 16 / 20 / L3 | 24 / 59 / L3 | 139 / 27 / L3 |
| L3 | 85 / 70 / L4 | 132 / 68 / L4 | 0 / — / — | 12 / 18 / L4 | 71 / 71 / L4 |
| L4 | 107 / 76 / L5 | 68 / 80 / L5 | 20 / 74 / L5 | 37 / 73 / L5 | 68 / 82 / L5 |
| L5 | 59 / 85 / — | 83 / 87 / — | 17 / 15 / — | 40 / 83 / — | 30 / 33 / — |

#### s1372

**Successfully matched frozen instances**

| Reference | L1 | L2 | L3 | L4 | L5 | UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 0 (0.0%) | 0 (0.0%) | 2 (66.7%) | 0 (0.0%) | 0 (0.0%) | 1 (33.3%) |
| L2 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 2 (66.7%) | 0 (0.0%) | 1 (33.3%) |
| L3 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 4 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| L4 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 3 (100.0%) | 0 (0.0%) |
| L5 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (50.0%) | 1 (50.0%) |

Signed errors among assigned labels, +0 1, +1 7, +2 4.

**Qualified target points**

| Reference | L1 | L2 | L3 | L4 | L5 | UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 0 (0.0%) | 6 (1.9%) | 230 (71.9%) | 0 (0.0%) | 0 (0.0%) | 84 (26.2%) |
| L2 | 0 (0.0%) | 0 (0.0%) | 29 (9.5%) | 92 (30.1%) | 0 (0.0%) | 185 (60.5%) |
| L3 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 301 (93.8%) | 0 (0.0%) | 20 (6.2%) |
| L4 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 2 (2.6%) | 70 (92.1%) | 4 (5.3%) |
| L5 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 82 (56.6%) | 63 (43.4%) |

Signed errors among assigned labels, +0 84, +1 406, +2 322.

**Five-track inventory**

| Reference | TP-A | TP-B | SAP-A | SAP-B | SP |
| --- | --- | --- | --- | --- | --- |
| L1 | 51 / 79 / L3 | 80 / 78 / — | 11 / — / — | 2 / — / — | 176 / 84 / L3 |
| L2 | 70 / 93 / L4 | 104 / — / — | 26 / 25 / L4 | 12 / — / — | 94 / 94 / — |
| L3 | 54 / 99 / L4 | 107 / 92 / L4 | 2 / — / — | 37 / 91 / L4 | 121 / 97 / L4 |
| L4 | 1 / — / — | 26 / 102 / L5 | 0 / — / — | 35 / 21 / L5 | 14 / 101 / L5 |
| L5 | 76 / 106 / L5 | 44 / — / — | 5 / — / — | 17 / 103 / — | 3 / — / — |

#### s1233

**Successfully matched frozen instances**

| Reference | L1 | L2 | L3 | L4 | L5 | UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 0 (0.0%) | 2 (66.7%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 (33.3%) |
| L2 | 0 (0.0%) | 0 (0.0%) | 3 (60.0%) | 0 (0.0%) | 0 (0.0%) | 2 (40.0%) |
| L3 | 0 (0.0%) | 0 (0.0%) | 2 (40.0%) | 0 (0.0%) | 0 (0.0%) | 3 (60.0%) |
| L4 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 4 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| L5 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 5 (100.0%) | 0 (0.0%) |

Signed errors among assigned labels, +0 11, +1 5.

**Qualified target points**

| Reference | L1 | L2 | L3 | L4 | L5 | UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 0 (0.0%) | 119 (77.3%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 35 (22.7%) |
| L2 | 0 (0.0%) | 8 (2.6%) | 205 (66.8%) | 0 (0.0%) | 0 (0.0%) | 94 (30.6%) |
| L3 | 0 (0.0%) | 0 (0.0%) | 203 (62.5%) | 20 (6.2%) | 0 (0.0%) | 102 (31.4%) |
| L4 | 0 (0.0%) | 0 (0.0%) | 6 (1.9%) | 288 (90.0%) | 8 (2.5%) | 18 (5.6%) |
| L5 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 11 (3.3%) | 276 (81.9%) | 50 (14.8%) |

Signed errors among assigned labels, -1 17, +0 775, +1 352.

**Five-track inventory**

| Reference | TP-A | TP-B | SAP-A | SAP-B | SP |
| --- | --- | --- | --- | --- | --- |
| L1 | 34 / 59 / — | 43 / 56 / L2 | 0 / — / — | 5 / — / — | 72 / 61 / L2 |
| L2 | 62 / 70 / — | 46 / 72 / L3 | 17 / 68 / — | 35 / 67 / L3 | 147 / 76 / L3 |
| L3 | 92 / 75 / L3 | 60 / 85 / — | 23 / 79 / — | 20 / 81 / — | 130 / 83 / L3 |
| L4 | 82 / 86 / L4 | 69 / 5 / L4 | 39 / 88 / L4 | 27 / — / — | 103 / 91 / L4 |
| L5 | 46 / 99 / L5 | 51 / 97 / L5 | 51 / 21 / L5 | 87 / 95 / L5 | 102 / 98 / L5 |

#### s1404

**Successfully matched frozen instances**

| Reference | L1 | L2 | L3 | L4 | L5 | UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 3 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| L2 | 0 (0.0%) | 3 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| L3 | 0 (0.0%) | 0 (0.0%) | 4 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| L4 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 4 (100.0%) | 0 (0.0%) | 0 (0.0%) |
| L5 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 4 (100.0%) | 0 (0.0%) |

Signed errors among assigned labels, +0 18.

**Qualified target points**

| Reference | L1 | L2 | L3 | L4 | L5 | UNKNOWN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 79 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| L2 | 0 (0.0%) | 135 (97.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 4 (2.9%) |
| L3 | 0 (0.0%) | 0 (0.0%) | 161 (99.4%) | 0 (0.0%) | 0 (0.0%) | 1 (0.6%) |
| L4 | 0 (0.0%) | 0 (0.0%) | 1 (0.4%) | 231 (98.3%) | 0 (0.0%) | 3 (1.3%) |
| L5 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 374 (99.7%) | 1 (0.3%) |

Signed errors among assigned labels, -1 1, +0 980.

**Five-track inventory**

| Reference | TP-A | TP-B | SAP-A | SAP-B | SP |
| --- | --- | --- | --- | --- | --- |
| L1 | 22 / 62 / L1 | 19 / 10 / L1 | 0 / — / — | 0 / — / — | 38 / 65 / L1 |
| L2 | 20 / 72 / L2 | 71 / 5 / L2 | 0 / — / — | 4 / — / — | 44 / 71 / L2 |
| L3 | 28 / 83 / L3 | 109 / 81 / L3 | 0 / — / — | 8 / 75 / L3 | 17 / 80 / L3 |
| L4 | 86 / 88 / L4 | 71 / 89 / L4 | 2 / — / — | 24 / 85 / L4 | 52 / 90 / L4 |
| L5 | 127 / 93 / L5 | 107 / 96 / L5 | 27 / 92 / L5 | 42 / 91 / L5 | 72 / — / — |

### 3.4 Reading it

- s0344 has 226/229 qualified L5 points unassigned and almost all assigned points at the other levels one label too high.
- s1372 has substantial two-level errors on L1/L2 and retains correct measurements at L5 despite the mixed first group.
- s1233 retains predominantly correct L3–L5 labels and predominantly shifted L1/L2 labels.

### 3.5 Files

| File | Contents |
| --- | --- |
| `failure_cases.json` | Exact matrices, row denominators, signed-error counts and five-track records |
| `PHASE1_MODEL_B_V13_3_REPORT.md` | Controlled V13.3 actor comparison and engineering gates |

## V13.3 matched interventions

The following controlled R2 maps use the shared V13.2 margin of 0.25. The retained selection is B0. C3 and C4 correct the global shift on s0344 and degrade the remaining two case-study anatomies.

| Case | Target points | B0 correct / assigned | C1 correct / assigned | C2 correct / assigned | C4 correct / assigned | C4 strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| s0344 | 1,462 | 4/1,211 | 0/0 | 0/0 | 1,430/1,449 | 23/23 |
| s1372 | 1,168 | 84/812 | 6/757 | 84/812 | 6/757 | 0/19 |
| s1233 | 1,443 | 775/1,144 | 183/953 | 775/1,144 | 170/596 | 2/23 |
