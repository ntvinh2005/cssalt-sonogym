# Model B V13.4-A — Track-First Ordinal Consensus and Multi-Hypothesis Numbering

**Phase 1 remains open. Clinical validation is NOT_ESTABLISHED.**

## 1. Method

**V13.4-A tests whether solving relative order on each measured anatomical track first preserves useful numbering hypotheses.** The five tracks are TP-A, TP-B, SAP-A, SAP-B and SP. A and B denote geometric sides. Each forward and reverse track search keeps several monotone ordinal paths, with transitions for fragments, missing positions and outliers. The alignment offsets those paths within the five lumbar slots, retains alternatives, and gives each track at most one vote per position. The family cap limits the effect of correlated bilateral evidence. The five slots can remain partly empty. The search uses local spacing penalties and the existing fitted family offsets.

| Rule | Measured evidence and decisions |
| --- | --- |
| B0 | Sealed V13.2 B4 maps, loaded through the verified V13.3 receipt |
| B1 | Strongest track by relative path score, with deterministic tie handling. Its retained paths receive independent Sacrum-based starts. |
| B2 | Monotone alignment of the independent tracks with reliability-weighted consensus and longitudinal pair evidence |
| B3 | B2 with soft 3D pair evidence. The common verifier also considers cluster extent and measured support. |
| B4 | B3 plus archived V13.1 anchor-only, V13.2 B4 and V13.3 C4 hypotheses, including the archived V13.3 best-estimate maps. The common verifier can also score local substitutions. |
| B5 | B4 plus confidence-aware level propagation to the remaining frozen clusters |
| B5/best | Most plausible B5 assignment when a meaningful start exists, with explicit uncertainty flags |

All candidate maps use the same actor-only verification score within a comparison. It combines ordinal agreement, capped votes and coverage, geometry, local spacing, labeled support, and compatibility with the S1 Sacrum edge and fitting uncertainty. Reliable unexplained caudal observations incur a penalty. An absolute start must fit within the five identities and the admissible Sacrum residual. The verifier preserves alternatives with conflicting global starts. Local substitutions require agreement on at least two unaffected levels and preserve those exact cluster labels. Conservative output leaves competing levels unresolved. Additional conservative propagation requires agreement across the retained hypotheses and local anatomical compatibility. All level assignments are a layer on the original memberships.

The Perfect Oracle gives a frozen cluster the level with greatest qualified target support. Ties choose the lowest numeric L level. The evaluator seals exact original vertex indices and the mask of correct Perfect Oracle points before benchmarking. Oracle-conditioned target accuracy counts only actor-correct vertices inside that mask. Whole-case candidate-pool selection chooses one complete frozen map by target correctness per anatomy, with ties resolved by input order. It can select an archived candidate or an ordinal candidate. Its use of reference evidence makes it diagnostic.

## 2. Setup

| Item | Setting |
| --- | --- |
| Base | `9d83377063f343b66e26696f8743bf32886c8321` |
| Fitting | Existing D16, with the existing J0 fitting evidence transferred where R2 fitting memberships are unavailable |
| Calibration | s0885, s0915, s0928 and s1206 |
| Retrospective | Twelve development-exposed anatomies, 14,083 qualified target points and 239 eligible structures |
| Representations | A0, J0, JH and R2, with frozen V12 memberships and semantics |
| Search | Four track paths per span during search, eight retained per direction, fourteen alignment beam entries and twelve retained alignments |
| Selection | Compare all four representations with a verifier margin of 0.025 or 0.055. Require the four engineering criteria, a one-point accuracy gain, preserved strict and high-coverage recovery, at most 4% damage to previously correct points, and no increase in severe cases. |
| Engineering criteria | Overall target accuracy at least 80%, assigned-only accuracy at least 90%, eligible L5 start accuracy at least 80%, and systematic global shifts at most 10% |
| Resampling | 10,000 paired anatomy bootstrap resamples, seed 6134 |
| Runtime | HiPerGator `hpg-default`, `anest-dept` allocation, `anest-dept-b` QoS and pinned SonoGym runtime. Two cores per job. |
| Scope | V13.4-A only. D12-Graph, reserved cases and fresh sources are excluded. |

The source audit verified the released V12–V13.3 manifests, selected rules, per-anatomy prediction seals and original input paths. Spacing uses the median across per-anatomy fitting medians. The partial leave-one-out sensitivity analysis refits spacing, offsets and anchor bias. The archived V13.3 anatomical relationship distributions still pool D16. The selection and code hashes were sealed before retrospective inference. Retrospective evaluator masks opened after the full actor freeze.

The target-point domain includes abstentions. Strict recovery uses the existing V8 one-to-one rule at 85% qualified purity and 50% coverage, with a separate 75%-coverage evaluation. Sorted absolute L1–L5 labels have no dependence on global Home position, patient placement, source CT transforms or reference labels during actor inference.

[Reproduction commands](../../experiments/multi_anatomy/stage1_model_b_v13_4a/REPRODUCE.md) · [Frozen method settings](../../experiments/multi_anatomy/stage1_model_b_v13_4a/protocol.json)

## 3. Results

**Retain R2/B0.** Calibration kept the archived method even though the JH/B5 candidate passed the four calibration engineering criteria. It scored 5,902/6,268 correct target points and 74/84 strict numbered structures. R2/B0 scored 5,997/6,268 and 82/84. JH/B5 also scored 70 high-coverage structures against 78 for R2/B0 and changed the outcome on 222 previously correct target points. All four leave-one-calibration-out comparisons named JH/B5 at margin 0.025 and retained R2/B0. The comparison was locked before retrospective evaluation. The reproduced retrospective R2/B0 baseline was 9,830/14,083 overall, 9,830/12,294 assigned, 166/239 strict and 152/239 high-coverage, with 8/12 correct L5 starts.

### Controlled retrospective comparisons

Every row uses the same 14,083 qualified target points and 239 eligible structures. Values in the last column are the counts below 20%, 50% and 80% per-anatomy target accuracy, followed by anatomies with no assigned target points.

| Input | Rule | Correct / assigned points | Overall | Assigned accuracy | Strict / 75% | L5 | Shifts / informative | Below 20% / 50% / 80% / no assignments |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A0 | Anchor | 7,804 / 9,677 | 55.4% | 80.6% | 128 / 120 | 9/12 | 1/10 | 4 / 5 / 6 / 2 |
| A0 | B0 | 7,867 / 9,555 | 55.9% | 82.3% | 128 / 114 | 9/12 | 1/10 | 3 / 5 / 7 / 2 |
| A0 | B1 | 2,021 / 2,129 | 14.4% | 94.9% | 28 / 27 | 8/12 | 0/9 | 7 / 12 / 12 / 3 |
| A0 | B2 | 5,867 / 9,731 | 41.7% | 60.3% | 92 / 82 | 8/12 | 3/12 | 5 / 8 / 10 / 0 |
| A0 | B3 | 6,682 / 9,757 | 47.4% | 68.5% | 100 / 91 | 9/12 | 2/12 | 5 / 7 / 10 / 0 |
| A0 | B4 | 8,121 / 8,717 | 57.7% | 93.2% | 133 / 122 | 11/12 | 1/11 | 2 / 5 / 8 / 1 |
| A0 | B5 | 8,296 / 8,951 | 58.9% | 92.7% | 137 / 126 | 11/12 | 1/11 | 2 / 4 / 7 / 1 |
| A0 | B5/best | 10,735 / 12,482 | 76.2% | 86.0% | 174 / 159 | 12/12 | 0/12 | 0 / 2 / 4 / 0 |
| A0 | C4 | 11,251 / 12,314 | 79.9% | 91.4% | 181 / 167 | 11/12 | 1/12 | 1 / 1 / 3 / 0 |
| A0 | C4/best | 11,361 / 12,581 | 80.7% | 90.3% | 182 / 167 | 11/12 | 1/12 | 1 / 1 / 3 / 0 |
| J0 | Anchor | 8,904 / 9,899 | 63.2% | 89.9% | 139 / 129 | 8/12 | 0/9 | 4 / 4 / 6 / 3 |
| J0 | B0 | 9,727 / 12,260 | 69.1% | 79.3% | 162 / 150 | 8/12 | 1/12 | 2 / 3 / 5 / 0 |
| J0 | B1 | 2,013 / 2,243 | 14.3% | 89.7% | 24 / 23 | 6/12 | 2/10 | 8 / 12 / 12 / 1 |
| J0 | B2 | 8,372 / 10,080 | 59.4% | 83.1% | 136 / 131 | 8/12 | 2/12 | 3 / 5 / 8 / 0 |
| J0 | B3 | 7,417 / 8,430 | 52.7% | 88.0% | 110 / 105 | 7/12 | 1/12 | 4 / 6 / 7 / 0 |
| J0 | B4 | 8,702 / 10,814 | 61.8% | 80.5% | 146 / 135 | 7/12 | 1/12 | 3 / 4 / 7 / 0 |
| J0 | B5 | 9,081 / 11,338 | 64.5% | 80.1% | 150 / 139 | 7/12 | 1/12 | 3 / 4 / 5 / 0 |
| J0 | B5/best | 9,703 / 12,638 | 68.9% | 76.8% | 160 / 148 | 7/12 | 1/12 | 2 / 3 / 5 / 0 |
| J0 | C4 | 9,766 / 12,494 | 69.3% | 78.2% | 163 / 151 | 8/12 | 1/12 | 2 / 3 / 5 / 0 |
| J0 | C4/best | 9,773 / 12,553 | 69.4% | 77.9% | 163 / 151 | 8/12 | 1/12 | 2 / 3 / 5 / 0 |
| JH | Anchor | 9,656 / 10,659 | 68.6% | 90.6% | 155 / 150 | 9/12 | 1/9 | 3 / 4 / 5 / 3 |
| JH | B0 | 9,498 / 11,423 | 67.4% | 83.1% | 159 / 150 | 9/12 | 2/11 | 3 / 3 / 5 / 1 |
| JH | B1 | 1,367 / 1,643 | 9.7% | 83.2% | 17 / 16 | 6/12 | 2/9 | 9 / 12 / 12 / 2 |
| JH | B2 | 8,255 / 9,896 | 58.6% | 83.4% | 129 / 119 | 8/12 | 1/11 | 4 / 4 / 8 / 0 |
| JH | B3 | 7,467 / 9,264 | 53.0% | 80.6% | 118 / 109 | 8/12 | 1/11 | 3 / 5 / 9 / 0 |
| JH | B4 | 8,513 / 10,541 | 60.4% | 80.8% | 140 / 131 | 9/12 | 1/12 | 2 / 4 / 7 / 0 |
| JH | B5 | 8,673 / 10,929 | 61.6% | 79.4% | 141 / 132 | 9/12 | 1/12 | 2 / 3 / 6 / 0 |
| JH | B5/best | 10,514 / 12,963 | 74.7% | 81.1% | 171 / 160 | 9/12 | 1/12 | 2 / 2 / 4 / 0 |
| JH | C4 | 10,068 / 12,502 | 71.5% | 80.5% | 166 / 156 | 10/12 | 2/12 | 2 / 3 / 4 / 0 |
| JH | C4/best | 10,387 / 12,960 | 73.8% | 80.1% | 168 / 158 | 10/12 | 2/12 | 2 / 3 / 4 / 0 |
| R2 | Anchor | 7,650 / 8,534 | 54.3% | 89.6% | 132 / 120 | 7/12 | 0/8 | 4 / 6 / 7 / 4 |
| R2 | B0 | 9,830 / 12,294 | 69.8% | 80.0% | 166 / 152 | 8/12 | 1/12 | 2 / 2 / 5 / 0 |
| R2 | B1 | 2,131 / 2,479 | 15.1% | 86.0% | 30 / 29 | 6/12 | 2/10 | 7 / 12 / 12 / 2 |
| R2 | B2 | 9,646 / 11,012 | 68.5% | 87.6% | 159 / 148 | 8/12 | 0/12 | 0 / 3 / 8 / 0 |
| R2 | B3 | 9,547 / 11,051 | 67.8% | 86.4% | 148 / 137 | 8/12 | 0/12 | 0 / 3 / 9 / 0 |
| R2 | B4 | 8,175 / 9,817 | 58.0% | 83.3% | 130 / 122 | 7/12 | 1/11 | 3 / 4 / 7 / 1 |
| R2 | B5 | 8,764 / 10,538 | 62.2% | 83.2% | 140 / 130 | 7/12 | 1/11 | 3 / 4 / 6 / 1 |
| R2 | B5/best | 9,238 / 12,416 | 65.6% | 74.4% | 153 / 142 | 7/12 | 2/12 | 3 / 3 / 5 / 0 |
| R2 | C4 | 9,817 / 11,079 | 69.7% | 88.6% | 167 / 158 | 8/12 | 1/11 | 3 / 4 / 4 / 1 |
| R2 | C4/best | 10,573 / 12,393 | 75.1% | 85.3% | 178 / 168 | 8/12 | 1/12 | 2 / 2 / 4 / 0 |

**Independent order helped the difficult tail, with a cost on previously reliable cases.** The proximity-first regression merges two nearby TP observations in the archived rule. The new independent solver retains their separate slots through the alignment. On measured R2 clouds B2 raised the worst anatomy from 0.3% to 23.2%, reaching 9,646/14,083 overall and avoiding all <20% cases and target-domain global shifts. Anatomy-macro accuracy fell from 71.0% to 67.6%, median accuracy fell from 90.8% to 73.2%, and numbered strict recovery fell from 166 to 159. The paired interval for the point-micro difference is −12.77 to +14.55 percentage points. B2 preserved 8,241 of the 9,830 previously correct target points, corrected 914 previously wrong points and recovered 491 previously unassigned points.

**Soft 3D was not a reliable improvement.** R2/B3 fell from 9,646 to 9,547 correct points and selected 75 adjacent-owner pairs, up from 47 for B2. Same-owner precision fell from 84.3% to 75.1% and recall from 54.5% to 48.0%. Both retained 306 of 523 eligible same-owner pairs in at least one evaluated alignment. The 3D change improved point counts on A0 and reduced them on J0, JH and R2. On the partial J0 fitting holdout sensitivity check, B0, B2, B3 and B5 achieved 15,396, 12,758, 11,447 and 14,413 correct points respectively out of 18,328. The existing 3D distributions and their weighting do not support promotion.

**Common verification lost useful hypotheses.** Combining the generators in B4 increased R2 cross-track same-owner precision to 87.0%, yet overall accuracy fell to 58.0% and three cases were below 20%. Local association agreement alone was insufficient to select the right absolute sequence. For R2, disabling ordinal alignment in the B5 comparison scored 9,241 points, using the longitudinal variant scored 9,008, and ordinary voting scored 8,850. The full B5 scored 8,764. These are bounded diagnostics and the all-candidate audit below keeps reference-assisted selection separate.

**Propagation recovered useful labels from B4 while spreading some errors.** On R2, conservative propagation added 721 assignments, with 589 correct and 132 incorrect. It preserved all 8,175 B4-correct points and added ten strict and eight high-coverage numbered structures. Against B0, R2/B5 preserved 8,558 correct points, damaged 1,272 and introduced 578 errors at previously correct or unassigned points. Its point-micro change was −7.57 points (paired 95% interval −16.29 to −0.86). JH/B5 propagation added 388 assignments, of which 160 were correct. On R2, ordinary propagation gave 8,807 correct points and 10,588 assignments compared with 8,764 and 10,538 for confidence-aware propagation. The loss of 43 correct labels outweighed the seven wrong labels avoided in that matched comparison. The separate JH/B5 best-estimate map achieved 74.7% overall and 81.1% assigned accuracy. Its point-micro change from JH/B0 was +7.21 points (paired 95% interval −0.20 to +20.21). The calibration-designated conservative JH/B5 achieved 61.6% and 79.4% on the same retrospective cohort. The highest exploratory comparator remains the archived A0/C4 best estimate at 80.7% and 90.3%. It had a case below 20%.

**End-to-end structure and level metrics tell the same story.** R2/B0, B2 and B5 correctly numbered 166, 159 and 140 of 217 strictly recovered structures. Overall same-level association for these methods was 292/333, 224/333 and 281/333. Exactly observed chains were recovered on 7/12, 6/12 and 7/12 respectively. R2/B0, B2 and B5 correctly assigned both part and level on 9,704, 9,569 and 8,694 target points. On the broader 48,624-point owner mask, they assigned 21,328, 20,818 and 18,918 correctly.

### Frozen-membership ceiling

Actor accuracy within the exact Perfect Oracle mask is 9,791/13,241 (73.9%) for R2/B0, 9,615/13,241 (72.6%) for R2/B2 and 8,734/13,241 (66.0%) for R2/B5. JH/B5 reaches 8,649/13,398 (64.6%). R2/B0 correctly labels 39 additional target points outside the mask. Dividing all 9,830 correct points by 13,241 would conflate those populations. Representation-specific masks have different denominators.

| Frozen input | Perfect points / 14,083 | Perfect strict / 239 | Whole-case verifier pool correct points | Whole-case verifier pool strict |
| --- | ---: | ---: | ---: | ---: |
| A0 | 12,825 (91.1%) | 196 | 11,669 | 190 |
| J0 | 13,217 (93.9%) | 213 | 11,695 | 194 |
| JH | 13,398 (95.1%) | 211 | 12,296 | 202 |
| R2 | 13,241 (94.0%) | 217 | 11,745 | 197 |

s0727 is below the 80% Perfect ceiling on all four inputs. Its per-input ceilings are 63.8%, 69.3%, 79.0% and 69.8% for A0, J0, JH and R2. The other eleven anatomies exceed 80% on each input. The primary benchmark retains all twelve.

The expanded evaluator audit includes every retained principal-generator map and the final maps from all ablations. One whole-map pick per anatomy reaches 11,726, 11,695, 12,384 and 11,745 correct points on A0, J0, JH and R2 respectively. It reaches 191, 194, 203 and 197 strictly numbered structures. On R2, the broader pool raises none of the four investigated cases above their narrower verifier-pool maxima. On JH, the B2 generator supplies an alternate s1233 map with 1,131 correct points and 17 strict structures. The gap between the actor and these whole-map picks measures room to improve ranking within the observed pool. The remaining gap after those picks reflects limited candidate availability under the implemented search and evidence.

### Development-side stress tests

B3 was rebuilt from perturbed observations, without archived numbered maps masking changes in ordinal inference. Removing all track observations at one interior level changed ten surviving fitting-cluster labels and removed 64 labels across 15 informative fitting cases. On the four informative calibration cases it changed no surviving labels and removed 15. Complete abstention occurred on two calibration cases after the caudal observations were removed, and on one after reducing cranial coverage. Anchor shifts of ±4 or ±8 mm produced no complete abstention or full systematic shift in the informative fitting or calibration cases. They did change three fitting cluster labels at +4 mm and removed some assignments. These perturbation differences use the unperturbed actor labels and measure sensitivity rather than accuracy against new geometry.

## 4. Reading the results

- Track-first order preserves candidate information that the older proximity step can erase. This was demonstrated under a direct regression and by retaining all four qualified L3 observations on s1372. The new alignment still mixed their level with neighboring owners. The largest clean multi-track L3 group was absent in all retained R2/B2 and R2/B3 alignments.
- Majority alignment helped s0344 and s1372 with the R2 input. It did not reliably prevent internal compression on s1233 or preserve the strong results on s1404. The shared ranker did not recognize the near-Perfect s0344 map already available in its pool.
- The best supported frozen experimental comparator remains R2/B0 under the calibration decision. Among new conservative principal comparisons, R2/B2 achieved the highest retrospective point count and a better worst case. JH/B5 best-estimate was the highest new best-estimate comparison, while A0/C4 best-estimate retains the highest exploratory retrospective point count across all tested and archived comparisons. Retrospective ordering does not change the calibration decision.
- Keep the independent ordinal search as a diagnostic generator. The adopted V13.3 3D weights and absolute ranking should not be carried forward unchanged. Propagation is useful where sequence and start are already independently supported. Current confidence handling also removes some correct labels on viable maps.
- A separately approved V13.4-B could test whether more development anatomies improve candidate recognition and calibration. The case mechanism suggests separating pure cross-track group availability from absolute-start and rank failures. The current evidence supports this targeted research question while giving no basis to promote B5 or infer clinical performance.

The per-anatomy companion gives exact counts for all twelve R2 cases and explains the four investigated failures. It distinguishes generation failure on s1372 from the later ranking failure on s0344. [Per-anatomy and failure-case report](PHASE1_MODEL_B_V13_4A_FAILURE_CASES.md)

## 5. Files and verification

The release directory is `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-4a-20261207`. The report and companion case tables are versioned with the implementation. The HiPerGator review bundle contains the fitted statistics, per-anatomy metrics, masks, exact measured maps, review pages and SHA-256 inventory.

| Artifact | Contents |
| --- | --- |
| `source_manifest.json`, `fitting_statistics.json` | Authorized cohort roles, source hashes and anatomy-balanced spacing estimates |
| `selection.json`, `actor_freeze.json`, `actor/` | Calibration decision, frozen experiment code hashes, geometry-aligned predictions and retained hypotheses |
| `retrospective.json`, `levels_per_anatomy.csv` | All B0–B5 comparisons, archived comparators, comparative ablations and paired uncertainty |
| `oracle_masks_manifest.json`, `oracle_masks/`, `evaluator_oracles.json` | Evaluator-only exact-index masks, denominators, Perfect and verifier-pool maps |
| `candidate_pool.json`, `all_candidate_pool.json`, `failure_cases.json` | Candidate ranking diagnostics, expanded whole-map audit and exact case confusion |
| `robustness.json`, `fitting_leave_one_out.json` | Development-only perturbations and partial leave-one-out sensitivity |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Separate indexed measured reviews and four paired failure-case comparisons |
| `review/review_manifest.json`, `regression.txt`, `slurm_accounting.psv` | Exact export checks, regression receipts and scheduler provenance |
| `MODEL_B_V13_4A_REVIEW.zip`, `MODEL_B_V13_4A_REVIEW.zip.sha256` | Verified review archive and archive digest |

The review covers 210,962 original measured points across all 16 calibration and retrospective anatomies. The manifest verifies 1,920 exact-index NPZ, CSV and PLY files and 64 evaluator mask files. All 290 landmark regression tests passed. Jobs 54589216 and 54589652 built the fitting priors and ran the sealed benchmark. Jobs 54589980, 54590025 and 54590271 produced the case, perturbation and complete candidate-pool diagnostics. Job 54589981 built the final review and produced six existing native Chromium receipts, including all four failure-case comparisons.

V13.4-A ends with the archived comparator retained. V13.4-B has not started.
