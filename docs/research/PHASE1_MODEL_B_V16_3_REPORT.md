# Phase 1 Model B — V16.3 Anatomically Constrained Global Graph Optimization

V16.3 tests whether the original E2 graph and sealed V16.2 signed relationship
probabilities produce useful vertebral groups when optimization enforces the
same anatomical rule as the downstream validator. Selective connectivity is
a separate ablation. All 44 anatomical cases have development exposure.

## Result

**V16.3 fixes structural feasibility and improves relative grouping. It
does not pass the A1 replacement gate.** H2 returns 44/44 independently
admissible certified solutions. On D28, it gains 3,542 correct points
under ideal translation and 1,730 with measured Sacrum versus V16.2 R3.
H4 emits 30,342/34,023 correct, down 11 from A1. It gains 529 and damages
540 previously correct points, and introduces one catastrophic case.

## 1. Structural reproduction — Why did V16.2 reject its optima?

**Criterion.** Reproduce the measured graph, signed probability orientation,
solver outcomes, original vertex indices, actor maps and candidate ceilings.

### 1.1 Method

Rebuild E2 from archived descriptors. Replay the signed probability head in
both orientations and use the archived arrays for all solves. Compare V16.2
objectives, bounds and gaps at absolute tolerance 1e-8 and reconstruct the
original forest, R3, S2 replacement and R4. Compare emitted maps and
preservation at the original measured vertices against the sealed evaluator
archive. The structural audit locates every inverted same-track pair, records
its shortest active path, and includes measured positions, slots, spacing,
reliability and oriented probabilities.

### 1.2 Setup

| Item | Resolved setting |
|---|---|
| Reference commit | `7683b49854121c2edb623e67488263220ad29aa5` |
| Measured graph, prior and oracle | `artifacts/stage1-model-b-v16-1-20261210/` |
| Probabilities, actor maps, evaluator receipts | `artifacts/stage1-model-b-v16-2-20261211/` |
| Job | `55231195` completed in 2m06s, four CPUs, `anest-dept` |

```bash
rt=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
out="$root/stage1-model-b-v16-3-20261211"
sbatch --job-name=sg-v163-repro --time=00:10:00 --output="$out/reproduce-%j.log" \
  hpg/jobs/stage1_model_b_v16_3.sbatch "$rt" "$root" "$out" reproduce
```

### 1.3 Results

| Reproduced quantity | Result |
|---|---:|
| Exact A1, R3 and R4 measured maps | 44/44 |
| D28 E2 nodes / links / qualified links | 1,285 / 3,110 / 973 |
| D28 same / adjacent / distant qualified links | 568 / 403 / 2 |
| D28 E2 measured-anchor / ideal-translation oracle | 31,530 / 32,779 |
| D28 V15.5 union / union with measured E2 oracle | 32,438 / 32,692 |
| Rejected V16.2 principal optima | 44/44 |
| Ordering violations on direct edges / indirect paths | 190 / 203 |

**Verdict.** The sealed baseline reproduced. The archived and reconstructed
primary probability arrays matched exactly in this CPU environment. Signed
accuracy remains 956/973, and geometry remains 900/973 on the same domain.

### 1.4 Reading it

- The original soft ordering penalty applies to direct edges. The structural validator checks every same-track pair in a component.
- Of 393 inversions, 203 connect indirectly. A direct-edge-only constraint leaves those paths unprotected.
- The qualified subset is used for evaluation. The actor keeps the complete measured E2 graph.

### 1.5 Files

`baseline_lock.json`, `reproduction/`, `structural_audit/`, `ordering_violations.csv`.

## 2. Constrained inference — Does the same objective yield admissible groups?

**Criterion.** Return only independently admissible constrained incumbents.
Target 44 principal solutions with the original budget. Relative advancement
requires at least 171 additional D28 points under ideal translation and
improvements on two or more anatomies.

### 2.0 Quantities

| Symbol | Meaning | Source |
|---|---|---|
| \(s_i,d\) | Corrected longitudinal position and fitted vertebral spacing in mm | Frozen descriptors and priors |
| \(x_{i,t},u_i\) | Node slot and unresolved indicators | V16.0 six-state model |
| \(c_{ij}(a,b)\) | Frozen weighted compatibility cost with the soft ordering term | `stage1_landmark_v160_graph.costs` |
| \(z_e\) | Binary deactivation of an assigned-endpoint edge | H3 only |
| \(w_e,p_e\) | Existing normalized edge weight and archived signed probabilities | V16.2 |
| \(P\) | Active path joining an applicable same-track pair | Assigned-node graph |

### 2.1 Method

Keep the original objective in H2. Along the measured cranial coordinate
numerical slots cannot increase for an applicable same-track pair whose
position difference reaches 0.65 fitting spacings. Equal slots, gaps,
unresolved nodes and independently translated components remain legal.

For each applicable pair \(i,j\), seed one deterministic shortest path
\(P\) in E2. At each slot threshold \(t\in\{0,1,2,3\}\), impose

$$
\sum_{a=0}^{t}x_{i,a} + \sum_{b=t+1}^{4}x_{j,b}
\le 1 + \sum_{k\,\mathrm{internal\ to}\,P}u_k + \sum_{e\in P}z_e .
$$

H2 fixes the deactivation term to zero. The direct case forbids inverted
active edge marginals. If a relaxed incumbent disconnects the seeded path
but still joins the inverted endpoints, add a constraint for the newly
observed path. Independently validate the retained solution and every
alternative before running translation. All installed constraints are
valid for the full problem. For minimization, the relaxation's bound is
a lower bound for the full problem. Certification requires an admissible
incumbent with relative gap at most 1e-7.

H3 replaces the edge cost for deactivation with
\(1.5w_e(0.5+0.5\max p_e)\). Its positive penalty prices deactivation
in the same units as the compatibility score. The frozen unresolved
penalty still applies. Removed edges do not convey connectivity. An
unresolved endpoint also breaks a path. As in V16.2, singleton clusters
receive no standalone absolute assignment.

### 2.2 Setup

| Setting | Value |
|---|---|
| Solve budget | 30 seconds cumulatively across iterations, one solver thread, at most 24 relative hypotheses |
| Probability floor / soft ordering cost / unresolved cost multiplier | 0.001 / 0.5 / 3.0 |
| H3 trigger | At least two fitting-side validation cases with admissible H2 solutions have ≥20% measured cluster support in five-slot components lacking a preferred Sacrum start |
| H4 selection | H3 reduces mean blocked support ≥5 percentage points, loses ≤5 percentage points of represented support and retains ≥70% of E2 edges on the same fitting subset |
| Fitting sample | Original first inner validation subset of each outer fold, seven anatomies, with the archived inner fitting priors |
| Historical choice | Strict majority of the four fitting-side decisions, with a tie retaining H2 |

The fitting selection uses measured support, relative connectivity and
Sacrum residuals. The diagnostic uses the saved outer relation head, whose
training included these fitting validation anatomies. It uses no outer held
reference ownership. Outer held inference consumes exactly the archived
probabilities. All four fitting choices are locked before new held
predictions. D28 actor hashes are sealed before evaluation and the
historical protocol is locked after D28.

```bash
sbatch --job-name=sg-v163-study --output="$out/study-%j.log" \
  hpg/jobs/stage1_model_b_v16_3.sbatch "$rt" "$root" "$out" study
```

### 2.3 Results

| Held solver coverage | Principal admissible | Certified admissible | Uncertified admissible | Forest fallback | Invalid final |
|---|---:|---:|---:|---:|---:|
| V16.2 principal MILP, 44 | 0/44 | 0 | 0 | 40 | 44 |
| H2, 44 | 44/44 | 44 | 0 | 0 | 0 |
| H3, triggered 14 | 13/14 | 7 | 6 | 1 | 0 |

The V16.2 row counts principal rejections. Four cases used independently
valid alternatives and 40 used the learned forest. H2 used 49
optimization calls with 9,587 seeded paths and 29 added paths. Its
total solve and decoder time was 35.07s and the maximum was 7.58s. H3
used 18 calls with 2,848 seeded paths and 65 added paths. Its total time
was 321.45s. HiGHS was given the remaining time of the 30s cumulative
budget on each call. Measured wall time reached 30.22s including solver
return, construction and validation overhead. H3's uncertified
incumbents had gaps between 12.8% and 95.3%. On s1373 no admissible
H3 principal solution survived the cap and the learned forest was used.
No invalid solution was sent to translation.

| D28 grouping | Exact / covered qualified relationships | Cross-level covered | Components | Unresolved nodes | Ideal translation | Measured Sacrum |
|---|---:|---:|---:|---:|---:|---:|
| Archived R3, 28 | 923 / 955 of 973 | 388/405 | 52 | 6 | 24,712 | 23,423 |
| H2, 28 | 932 / 970 of 973 | 404/405 | 29 | 4 | 28,254 | 25,153 |
| H3, triggered 14 | 431 / 451 of 467 | 190 | 27 | 24 | 15,104 | 15,104 |

For the same 14 cases, R3 gives 13,402 ideal and 12,113 measured
points. H2 gives 14,313 ideal and 13,001 measured. H3 directly retains
440 qualified edges. Coverage through active paths can also imply a
relative difference for an edge left inactive. H2 loses 18 previously
correct R3 relations while gaining 27. H3 loses 23 correct R3
relationships on its matched subset.

**Verdict.** H2 meets the structural target and the D28 relative
advancement target. H3 supports selective connectivity on its triggered
subset. The matched improvement does not establish a full-cohort policy.

### 2.4 Reading it

- On D28 H2 closes 3,542 of 8,067 points (43.9%) between the V16.2 R3 ideal-translation result and the E2 ideal oracle, with ideal-translation gains on 13 D28 cases. Twelve H2 cases gain measured-anchor points over A1, but H2 also abstains on several heavily supported components.
- H2's gap between ideal and measured translations grows to 3,101 points from 1,289 for archived R3. Reliable relative ordering alone leaves substantial absolute ambiguity or inadmissible Sacrum starts.
- H3 lowers blocked support from 28.53% to 7.32% in the fold-1 fitting subset and retains 82.33% of measured edges on average. In fold-3 it raises blocked support from 28.57% to 30.82%; H4 uses H2 there. Folds 0 and 2 each have one blocked case and skip H3.
- H3 on the 14 matched D28 cases improves relative utility by 791 points and measured-anchor numbering by 2,103 relative to H2. Both quantities are measured after freezing the H4 method. H3's aggregate has one forest fallback, and the result covers only the activated folds.
- The point-level evaluator verifies graph outcomes, legal translations and qualified offsets independently. A qualified edge may remain correct even when the larger component loses the necessary absolute translation.

### 2.5 Files

`fitting/`, `solvers.csv`, `relative_grouping.csv`, `components.csv`, `actor/`.

## 3. Numbering and preservation — Can frozen S2 use the constrained candidates?

**Criterion.** H4 requires at least 30,524 D28 correct points, a gain of 171
on two or more anatomies, 99% preservation with at most 303 damaged
A1-correct points, zero newly catastrophic cases and all four original
engineering checks. Official replacement is evaluated separately.

### 3.1 Method

H0 is exact A1. H1-R3 and H1-R4 are the archived V16.2 graph and final
outputs. H2 and H3 emit graph decisions with the original measured Sacrum
translations. H4 integrates the fitting-selected graph into the original
A1 pool. Use the frozen S2 head, confidence margin, cautious propagation
and exact A1 fallback. Use the original anchor inventory, residual,
translation margin and S1 correction. Recompute joint pool-dependent
features and track raw and completed assignment keys separately. Report
the measured emitted maps, actual candidate ceilings and evaluator-only
ideal translations. Use the original 20% threshold for new catastrophic
cases.

### 3.2 Setup

Use the CPU command in §2.2 and the original measured vertices and masks.
Report 2,000 paired anatomy bootstrap replicates with seed 61. Compare H3
with matched H2 cases in its triggered folds. H4 includes all 44 anatomies.

### 3.3 Results

| Arm | D28 / 34,023 | Calibration / 6,268 | Retrospective / 14,083 | D28 gained | D28 damaged |
|---|---:|---:|---:|---:|---:|
| H0 · A1 | 30,353 | 5,928 | 11,609 | 0 | 0 |
| H1 · archived R3 | 23,423 | 6,061 | 10,906 | 1,335 | 8,265 |
| H1 · archived R4 | 30,396 | 6,061 | 11,454 | 1,014 | 971 |
| H2 · hard ordering | 25,153 | 3,164 | 5,587 | 920 | 6,120 |
| H3 · selective edges | 15,104 / 16,936 (14 cases) | — | — | 1,556 | 1,165 |
| H4 · frozen S2 and A1 fallback | 30,342 | 5,934 | 11,439 | 529 | 540 |

H2 ideal translations obtain 6,061/6,268 in calibration and
9,683/14,083 retrospectively. Archived R3 gives 6,061 and 10,911.
Calibration isolates the measured-anchor shortfall, while retrospective
also loses relative utility. H4 gains six with zero damage in calibration
and gains 27 while damaging 197 retrospectively.

| D28 metric | A1 | H4 |
|---|---:|---:|
| Overall accuracy, minimum 80% | 30,353/34,023 (89.21%) | 30,342/34,023 (89.18%) |
| Assigned accuracy, minimum 90% | 30,353/32,568 (93.20%) | 30,342/33,112 (91.63%) |
| Eligible L5 starts, minimum 80% | 25/28 (89.29%) | 26/28 (92.86%) |
| Systematic shifts, maximum 10% | 1/28 (3.57%) | 2/28 (7.14%) |
| Assignment coverage | 95.72% | 97.32% |
| Anatomy-macro accuracy | 88.64% | 88.60% |
| Correct part and level | 30,106 | 30,093 |
| Strict / high-coverage numbered instances | 468 / 455 | 469 / 457 |
| Worst / median anatomy accuracy | 0.00% / 97.20% | 0.00% / 97.65% |
| Raw / completed candidate ceiling | 31,378 / 31,937 | 31,577 / 32,004 |
| Completed ceiling with frozen V15.5 union | 32,438 | 32,505 |
| Ranking regret | 1,584 | 1,662 |

H4 accepts 12 replacements and falls back on 16 D28 cases. Of the
fallbacks, 12 have an archived top-ranked S2 hypothesis and four have
no distinct graph candidate. The diagnostic H4 union gains 67 points
over the frozen V15.5 pool, compared with 75 for V16.2 R4. The paired
H4 minus A1 micro difference is −0.032 percentage points with a 95%
interval of [−1.596, +1.492]. The anatomy-macro interval is
[−1.607, +1.477] percentage points.

**Verdict.** H4 passes the four engineering checks and improves six
D28 cases. It fails net improvement, preservation and the new-catastrophe
test. It preserves 29,813/30,353 (98.22%) A1-correct labels and causes
one newly catastrophic case, s1123. Against the official R2/G0 baseline
it damages 835/28,358 (2.94%) previously correct labels, above the 1%
limit. The official accuracy, macro accuracy, structure and failure
guards pass. H4 remains below the 95% scientific target of 32,322 points.

### 3.4 Reading it

| Case | Learned exact / qualified edges | A1 | H2 ideal / measured | H3 ideal / measured | H4 | Failure attribution |
|---|---:|---:|---:|---:|---:|---|
| s1391 /885 | 16/16 | 0 | 0 / 0 | 689 / 689 | 0 | Over-connection restricts H2. Frozen S2 retains A1 after H3 restores a useful start. |
| s1123 /1,125 | 17/17 | 368 | 199 / 199 | 934 / 934 | 199 | H2 merges two R3 components. H3 restores useful shifts and remains 173 below the E2 ideal oracle. H4 uses fitting-selected H2 here. |
| s1405 /1,436 | 26/32 | 763 | 785 / 0 | — | 763 | H2 merges the two original components. Its only legal start fails Sacrum. No distinct candidate reaches S2. |
| s1372 /1,168 | 15/24 | 104 | 487 / 0 | — | 104 | Edge errors leave a 399-point relative gap to E2; measured translation abstains and fallback preserves A1. |
| s1233 /1,443 | 32/46 | 770 | 763 / 763 | — | 763 | Relative edge errors remain. The graph supplies a candidate ceiling of 824, while S2 accepts a 763-point map and damages 15 labels. |
| s0344 /1,462 | 47/47 | 1,437 | 1,329 / 1,329 | — | 1,329 | Principal validity improves and S2 still accepts a damaging proposal. Damage drops from 277 to 108. |
| s1379 /1,916 | 43/43 | 1,858 | 1,582 / 1,582 | 1,571 / 1,571 | 1,858 | Legal measured starts remain, but both constrained groupings lose 287 A1-correct points before S2. The fallback preserves all 1,858. |
| s0519 /1,236 | 40/40 | 1,088 | 1,235 / 1,235 | — | 1,235 | The constrained incumbent retains the useful translation. S2 accepts and gains 147 with zero damage. |
| s0727 /765 | 14/14 | 548 | 333 / 0 | — | 548 | V16.1 measured 318 of 739 geometrically visible bins. Limited support and failed translation persist despite accurate qualified edges. |
| s1395 /916 | 19/19 | 673 | 684 / 0 | — | 684 | V16.1 measured 342 of 598 visible bins. Principal translation abstains; a valid alternative enters the pool and gains 11 with zero damage. |
| s0703 /1,575 | 40/40 | 1,468 | 1,557 / 1,557 | 1,358 / 1,358 | 1,358 | Connection removal changes a useful grouping into a poorer one. This deployment choice loses 110 points. |

- s1391's R3 component contains 29 nodes, excludes node 20 and has only start 1, which fails the measured residual. H2 includes all 30 nodes without creating another legal start. H3 deactivates seven of 75 edges and splits the 30 nodes into 15-node components of spans three and two. The first component admits start 1 at residual 0.983. The second admits no measured start. All 11 qualified original nodes agree on the illegal shift of two in H2. After the split, eight qualified nodes agree on start 1 and three would still require the illegal start 5. The H3 candidate recovers 689/885, while the archived A1 pool already has an 884-point alternative and S2 still retains the zero-point A1 output.
- s1123 loses all 368 A1-correct labels under H4 and gains 199. H3 splits the 65-node H2 component into groups of 39 and 26. One passes the frozen Sacrum test and its 934 correct points precede S2. This is evidence for selective connectivity on that case under the triggered diagnostic, with no basis to change the fitting-side arm choice retrospectively.
- s1405's constrained solver returns a valid 52-node component. It has 785 attainable ideal-translation points and no admissible anchor start. The V16.2 mechanism that permitted an S2-selected shift damaging all 763 A1-correct labels is absent in H4 because the graph candidate is unavailable. A1 is preserved exactly.

### 3.5 Files

`per_anatomy.csv`, `per_cohort.csv`, `candidate_inventory.csv`,
`development.json`, `paired_bootstrap.json`, and `evaluated_maps/`.

## 4. Review and verification — Can the results be reproduced and inspected offline?

**Criterion.** Include all 44 cases at their original vertex indices,
separate evaluator layers, reproducible results and verified checksums.

### 4.1 Method

Extend the V16.2 viewer. Select archived and constrained maps, active
relationships, original inversions, relative groups, measured Sacrum and
legal translations. Inspect node and edge evidence and the component
translation record. The evaluator payload contains reference levels,
ideal translations and point-level preservation.

### 4.2 Setup

```bash
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  -m unittest discover -s tests -p 'test_stage1_landmark_v1*.py'
sbatch --job-name=sg-v163-review --cpus-per-task=1 --time=00:15:00 \
  --output="$out/review-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  experiments/multi_anatomy/stage1_model_b_v16_3/review.py "$root" "$out" review
/apps/nodejs/22.12.0/bin/node experiments/multi_anatomy/stage1_model_b_v16_1/verify_viewer.js \
  /apps/chrome/bin/chrome "$out/review/viewer/index.html" "$out/review/figures/viewer.png"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
  experiments/multi_anatomy/stage1_model_b_v16_3/review.py "$root" "$out" package
```

### 4.3 Results

| Check | Measured result |
|---|---|
| Regression suite | 207 passed |
| Chromium 156.0.8078.73 | 44-case catalog, original vertex alignment, graph and translation controls, on-demand evaluator loading and case changes passed |
| Structural reproduction, job 55231195 | Completed, exit 0, 2m06s |
| Fitting and D28 prediction, job 55231446 | All D28 predictions sealed. The evaluation wrapper stopped with exit 1 because a local score variable shadowed the control arm argument. |
| Resumed score and historical inference, job 55232229 | Completed, exit 0, 1m11s. Consumed the original sealed D28 predictions. |
| Review export, job 55232381 | Completed, exit 0, 37s |

**Verdict.** Review and regression checks pass. The evaluation restart
changed no actor decision, fitting threshold, source probability or
held split.

The study used Python 3.10.22, NumPy 1.26.4, SciPy 1.15.3 and
Matplotlib 3.10.9 in the existing CPU environment. To resume after the
D28 actor seal, run the same study wrapper with the final argument
`score` and the existing output directory.

### 4.4 Reading it

- Open `review/viewer/index.html` after extracting the ZIP.
- All anatomical cases have prior development exposure. The held folds do not establish independent prospective generalization.
- Clinical validation is `NOT_ESTABLISHED`. Phase 1 remains open. Phase 2 remains outside scope.

### 4.5 Files

`MODEL_B_V16_3_REVIEW.zip`, the external SHA-256 file, `START_HERE.md`,
`tests.log`, `viewer-verification.log` and `review/figures/all_44_accuracy.png`.

## Decision

Retain V14.1 A1 for research, R2/G0 as the official method and R2/H0 as
the scientific reference. C1/U3 remains a separate experimental
comparator with its archived 884/885 result on s1391.

The study supports hard constraints for solver feasibility and useful
relative grouping. Selective connectivity helps on triggered folds,
though some solutions have substantial optimization gaps and H3 loses
qualified relationships. The earliest remaining graph failure is mixed-support
connectivity that constrains where useful substructures can translate.
Measured anchoring and frozen S2 then block some good candidates and
accept damaging ones. First isolate candidate acceptance with both
already-sealed H2 and H3 candidate sets and measure the achievable
preservation-versus-recovery trade-off under the same evaluation domains.
No settings should be selected from the named failure cases. This study
did not start a follow-up campaign.
