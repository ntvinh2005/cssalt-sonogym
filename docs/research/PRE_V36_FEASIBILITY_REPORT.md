# Phase 1 Pre-V36 — Evidence before training

**NO-GO for a V36 training campaign.** Observable evidence reduces the candidate set, with zero preservation-compatible recoveries uniquely attributable to that evidence. The simplest tested frozen recovery raises held direct-pose GAP precision from 19.41% to 35.90%, reduces spurious tracks from 29 to three and correctly numbers one physical event. It changes zero measured map vertices. The proposed acquisition fails its prerequisite evidence screen and remains unexecuted. The current emitted benchmark remains **23,272/28,138 (82.71%)**.

The benchmark has 28,138 fixed lumbar and 82,788 full-domain bins under the original 2 mm correspondence rule. V30 E0 + S1 and the V34 incumbent are preserved exactly. All 44 anatomies are development-exposed. The eight V35 held allocations test the frozen policy lock and do not establish clinical generalization. Phase 1 remains open. Clinical validation remains **NOT_ESTABLISHED**.

## 1. Candidate distinguishability — what would an observation actually resolve?

`workflows/multi_anatomy/pre_v36_candidates.py` and `pre_v36_surfaces.py` compare sealed V32/V34 complete maps through physically registered evidence signatures.

**Criterion.** A specific evidence source must support approximately 300 preservation-compatible recoverable lumbar bins across at least three anatomies before it justifies a larger investment. The near-term target is +646 actual bins to exceed 85%.

### 1.0 Quantities

| Quantity | Meaning |
|---|---|
| `best` | Highest evaluator utility among compatible whole maps |
| `low` | Lowest evaluator utility in the same compatibility group |
| Regret | `best - low` within unresolved hypotheses |
| Conservative recovery | Emission requires one distinct compatible measured identity map that explains every supplied observation, then applies the case-local preservation check |
| Constrained ceiling | Evaluation-only optimization with one whole map per anatomy, published cohort preservation, non-lost support, anchor and catastrophe limits |

### 1.1 Method

Recompute the archived candidate scores with the original 2 mm fixed-domain evaluator. Deduplicate exact identical measured clouds and pointwise part, side and level maps for distinguishability. Preserve multiple proposal and anchor provenances for the constrained score. Compare the distinct maps in the original fixed correspondence domain. Categories overlap and include coherent common-support offset, relative grouping, part/side/anonymous partition or correspondence disagreement and incomplete assignment. Candidate footprint columns and category maxima can overlap across alternatives. A uniform shift is inferred only where assigned labels have a shared offset on comparable measured support.

For a longitudinal L5–S1 signature, two actual qualified interface endpoints must bind to coherent candidate anatomical groups within 2 mm, on at least three qualified frames and two registered lanes, with at least 80% modal pair agreement. For a local relationship, the relative label difference is interrogated on analogously observed ordinary lumbar margins. This correspondence uses V15.4 visibility records with status 6, which include echo/interface evidence. V21 C1 predictions use their eligible frozen detector route in O0. Archived V34/V35 echo pairings provide additional local surface-supported questions. The echo match uses the original calibrated geometry, registered corroboration and paired witnesses. An evaluator owner check qualifies the measured support. Same-event frames and alternate evidence routes to the same event provide one vote for the two- or three-event rung. V34 bilateral observations contribute only if the measured evidence spans two spatial stations and the side is independently checked on its matched support. No unlabeled instance, unseen landmark, or hidden reference midpoint becomes an observation.

The possible candidate answers are absolute cranial group number, signed adjacent level difference or side of a registered group. Unknown signatures are retained as compatible. A contradiction can eliminate a candidate, while survivors with missing candidate-specific support cannot win by default. Anchorless relative support cannot by itself resolve a uniform absolute shift. O1 tests a single available L5–S1 event. O2 tests the most-supported single local relationship. O3 uses up to three distinct verified events. O4 combines all qualified signatures available to this audit. O5 records the nearest public measured Sacrum-to-SP witness as a prospective target and retains the separate mathematical utility bound. A possible target provides no observed information gain. Hypothesis membership is sealed before opening complete-map correctness.

The evaluator-only case-local conservative check compares to both incumbents and is sufficient for the relevant preservation tests. The constrained ceiling also keeps incumbent fallback and uses the released joint cohort oracle against each comparator. This ceiling may still choose within an ambiguous compatibility group and is reported as capacity. The actual O0 route remains the previously locked V34 incumbent. O1–O4 are diagnostic and no evaluator-qualified observation is supplied to the actor.

### 1.2 Setup

| Input | Source |
|---|---|
| Candidate inventory and masks | `sonogym-v32/{inventory,repairs,repair-scores}` |
| V34 incumbent and repair candidates | `sonogym-v34/repair/actor_seal.json` |
| Recorded landmarks | V15.4 annotations and V21 frozen C1 evidence |
| Local witnesses | V34 registered echo archive, V35 sealed observation arrays and V34 bilateral evidence |
| Domain and preservation | V17 fixed references and the V32 preservation protocol |
| Run | 55794618 · `68cb0f9145e55fae364129dd2422f5bb447ad75c` |

```bash
export r=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime
export a=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts
export w=/orange/lampotan/shared/vinhnguyen1
export h=$w/sonogym-pre-v36
sbatch --dependency=afterany:55794533 --time=00:08:00 \
  --chdir=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym --job-name=sono-pre-v36-surfaces \
  --output="$h/audit-%j.log" hpg/jobs/pre_v36_feasibility.sbatch "$r" "$h/surface-source.tar.gz" \
  "$a" "$w" "$h/surfaces" A --revision 68cb0f9145e55fae364129dd2422f5bb447ad75c
```

The full fixed audit retains all 44 anatomies. Cases without registered or attributable evidence remain in every denominator.

### 1.3 Results

The 44 inventories have 19,562 archived candidates and 13,763 distinct measured identity maps. The V32 candidate scores and the V34 aggregate capacity reproduce. Within distinct maps, 337 have a common-support absolute shift, 11,973 have a relative regrouping flag, 12,246 have a representation flag and 13,084 have an incomplete-assignment flag. These categories overlap. The five largest headrooms sum to 1,626 bins. The V34 joint headroom to perfect level on its own part-side assignments is 2,605 bins. The unrestricted whole-map delta is 2,823.

| Information | Eligible anatomies | Alternatives eliminated | Unique or robust recoverable bins | Damage | Upper gain among locally safe compatible maps in anatomies with eliminations |
|---|---:|---:|---:|---:|---:|
| O0 frozen held C1 measurement | 1 | 29 | 0 | 0 | 399 |
| O1 one observed absolute landmark | 9 | 245 | 0 | 0 | 512 |
| O2 one observed local relationship | 22 | 677 | 0 | 0 | 638 |
| O3 up to three observed events | 23 | 1,218 | 0 | 0 | 687 |
| O4 all qualified signatures in this audit | 25 | 1,313 | 0 | 0 | 687 |
| Bilateral side evidence only | 4 | 0 | 0 | 0 | 0 |

Alternatives eliminated counts distinct measured maps contradicted within a case. Each case contributes at most one candidate's bin utility. Upper gains in the last column remain ambiguous and are neither additive across rows nor actor outputs. O3 contains 14 anatomies with at least two qualified observations and O4 contains 16. O4 reduces 22 anatomy groups and still identifies no unique safe replacement. It eliminates 95 additional alternatives beyond O3 with zero incremental recoverable bins. None of the compatible hypotheses supports a guaranteed positive bin gain across its entire surviving group. Ordinary margin pairs and paired measured surfaces provide local relationship evidence, including fragments of different measured groups. There is no independently qualified additional instance-membership or part modality here. Missing measured correspondence remains unavailable. The paired-surface audit uses 23 route-event witness records before deduplicating routes to the same event. [Surface witnesses](PRE_V36_SURFACE_WITNESSES.csv)

| Case | V34 actual | Best existing | O4 compatible / eliminated | Utility range of the survivors | Locally safe best among survivors |
|---|---:|---:|---:|---:|---:|
| s1391 | 0 | 401 | 366 / 23 | 0–401 | 302 |
| s1123 | 212 | 600 | 309 / 59 | 0–600 | 245 |
| s1372 | 49 | 397 | 188 / 14 | 0–397 | 112 |
| s1233 | 358 | 609 | 346 / 0 | 0–609 | 391 |
| s1405 | 279 | 517 | 152 / 81 | 0–517 | 283 |

Absolute-only evidence on s1391 leaves a locally safe 399-bin contender, while the combined check leaves a locally safe 302. The observed relationship and anchor signatures can disagree with a high-utility map. The anchor hypothesis is genuinely discriminating against some alternatives, while its survivors still span the entire utility range. s1233 has no qualified bound signature in the audit. s1123, s1372 and s1405 retain candidates occupying both ends of wide utility ranges.

The unrestricted inventory gives **26,095**. The full-inventory constrained scores are **25,356** against either E0 + S1 or V34, **25,142** against archived E0 and **25,401** against official R2/G0 separately. O4 reduces the constrained capacity against E0 + S1 and V34 to **25,339**. This remains an evaluator optimizer inside the unresolved groups. The simultaneous E0 + S1, archived E0 and official three-comparator system remains infeasible for every evidence tier. The actual frozen O0 incumbent gives 23,272, or +52 with zero damage relative to exact E0 + S1.

**Verdict: FAIL.** All qualified evidence leaves zero conservative recoveries on zero anatomies, below the approximately 300-bin and three-anatomy screen.

### 1.4 Reading it

- The 687-bin ambiguity-conditioned upper delta shows there are preservation-compatible candidates after evidence screening. Selecting those maps would still require evaluator utility.
- Absolute identity and coupled number shifts account for some of the largest case-level candidate gaps. A single measured anchor can remove alternatives while leaving large differences in downstream maps. Adjacent-gap evidence has little leverage over a uniform shift.
- A defensible lower bound is zero for the tested evidence signatures and safety criteria. The ceiling of all possible physical observations remains open. Candidate-specific registration that lacks an attributable measured link remains unavailable in this audit.

### 1.5 Files

[Headroom](PRE_V36_CANDIDATE_HEADROOM.csv) · [Disagreements](PRE_V36_CANDIDATE_DISAGREEMENTS.csv) · [Evidence signatures](PRE_V36_EVIDENCE_SIGNATURES.csv) · [Evidence capacity by anatomy](PRE_V36_EVIDENCE_CAPACITY.csv) · [Preservation by evidence](PRE_V36_PRESERVATION_BY_EVIDENCE.csv) · [Marginal utility](PRE_V36_MARGINAL_UTILITY.csv) · [Prospective screen](PRE_V36_PROSPECTIVE_OBSERVATION.csv)

## 2. Frozen Model C — can calibration yield usable anatomical evidence?

`workflows/multi_anatomy/pre_v36_frozen.py` and `pre_v36_run.py` process the archived V35 predictions with fixed classifiers, paired heads and geometric controls.

**Criterion.** Seek approximately 80% GAP precision with material physical-event coverage. An increase in precision alone must be accompanied by useful event, absolute numbering or fixed joint-map gains.

### 2.1 Method

Reproduce the anatomy/class sampling sequence from the sealed V35 fitting data and seed. Validation probability diagnostics compare the original probabilities, training-sampler-to-validation prior adjustment and a bounded scalar temperature. Temperatures are selected by held-out negative log likelihood inside the validation split. Leave-one-validation-anatomy-out estimates choose among the original C4-Relative, C4-Image with 3D distance, C4-Image with the frozen learned geometry head, and C4-Image with C4-Association. The only acceptance thresholds tested are 0.50, 0.80 and 0.95. Select the highest adjudicated frame precision among validation choices retaining at least 30% of observed physical GAPs, with physical retention and counting used as tie breakers. Freeze the selected and geometry-only comparison policies before evaluating any held labels. Executed robot sweeps are reported independently. They use the direct-pose policy transfer and have too few validation anatomies to select a separate robot policy. The descriptive robot calibration uses leave-one-robot-validation-anatomy-out.

Classwise held-out precision–recall and reliability use adjudicated frames. Compare the class-conditional GAP score distributions between two anatomy-separated validation halves as a stability diagnostic for prior adjustment. The two halves cannot identify a causal label shift between sampled fitting and deployment cohorts.

The bounded counter keeps tracks that lack repeated, distinct measured support as unresolved. Supported tracks consume calibrated 3D geometry or a frozen association score, and conditional adjacency uses the archived predicted relationships when supplied. The local first-gap route requires an observed Sacrum, registered spatial continuity, a repeated GAP track and no nearer unresolved competitor. An absolute claim is applied only after a measured surface link supports the incumbent instance repair, with the original whole-chain and local safeguards. A retained unsupported track consumes no absolute ordinal. An anatomy with too many supported tracks can still abstain. We compare separately the precise frame, physical event, track, ordinal and emitted measured-map endpoints.

### 2.2 Setup

| Input | Source |
|---|---|
| Frozen predictions and split | `sonogym-v35/models`, `sonogym-v35/dataset/dataset.json` |
| Calibrated measurements and fixed truth | Sealed V35 observation and supervision arrays and V17 fixed references |
| Actor baseline | Archived V34 incumbent on the original measured reconstruction |
| Policy | `B_policy_lock.json` written before held opening |
| Run | 55794691 · `a159187eab28984c6730547fc27a1b089c62d89e` |

```bash
sbatch --dependency=afterany:55794618 --time=00:12:00 \
  --chdir=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym --job-name=sono-pre-v36-frozen \
  --output="$h/audit-%j.log" hpg/jobs/pre_v36_feasibility.sbatch "$r" "$h/frozen-source.tar.gz" \
  "$a" "$w" "$h/frozen" B --revision a159187eab28984c6730547fc27a1b089c62d89e
```

The original V35 test roles assign eight validation and eight held anatomies to direct pose. One held case has no prepared capture. Two per role also have executed sweeps. The missing direct-pose attempt stays in the overall denominator and emits the unchanged incumbent. Original C1 results are used only for lineage-eligible frozen records. Transverse C1 is a cross-modality L5–S1 reference with no separate full-count role.

### 2.3 Results

C4's replayed 18,000 classification draws contain 5,748 Sacrum, 5,026 GAP and 7,226 Bone exposures. GAP rises from 421/2,960 qualified fitting images (14.22%) to 5,026/18,000 draws (27.92%). Qualified direct-pose validation has 150/1,236 GAP frames (12.14%). The validation halves have C4-Image conditional GAP-score histogram total variation of 0.29 on Sacrum, 0.48 on GAP and 0.29 on Bone. The class-prior adjustment acts as a useful reweighting on this validation sample. The observed variation and few independent anatomies leave the label-shift hypothesis unverified.

The locked selection is frozen C4-Image with the prior adjustment, GAP floor 0.50 and C4-Association links. The geometric comparator matches the classifier, calibration, threshold and outlier rule, with 3D-distance links. The selected validation LOO region has 43.09% precision and retains 11/25 physical gaps. C4-Image at threshold 0.80 with no calibration has 73.17% precision and retains seven of 25 gaps. With prior adjustment at 0.80, it reaches 100% precision while retaining only one of 25 gaps.

| Held frozen policy | Domain | GAP precision | GAP recall | Physical gaps retained | Spurious tracks | Correct ordinal frames / physical events | Actual lumbar gain / damage |
|---|---|---:|---:|---:|---:|---:|---:|
| Published C4-Relative | Direct pose | 46/237 | 46/68 | 12/18 | 29 | 0 / 0 | 0 / 0 |
| C4-Image with 3D-distance links | Direct pose | 28/78 | 28/68 | 8/18 | 3 | 3 / 1 | 0 / 0 |
| C4-Image with C4-Association links | Direct pose | 28/78 | 28/68 | 8/18 | 4 | 3 / 1 | 0 / 0 |
| Published C4-Relative | Executed robot | 7/12 | 7/9 | 2/2 | 1 | 0 / 0 | 0 / 0 |
| C4-Image with 3D-distance links | Executed robot | 2/2 | 2/9 | 1/2 | 0 | 0 / 0 | 0 / 0 |
| C4-Image with C4-Association links | Executed robot | 2/2 | 2/9 | 1/2 | 0 | 0 / 0 | 0 / 0 |

Held direct-pose C4-Relative places more than five supported tracks on five of seven measured cases. Both frozen recoveries reduce this to two cases. The geometry control has 11 confirmed tracks out of 14 adjudicated, compared with 11/15 for learned association. The geometric and learned alternatives each number one physical event correctly and assign absolute ordinals incorrectly on eight and six adjudicated frames respectively. Those frame errors include non-GAP frames. Each still has three duplicate tracks. The observed absence or inadequacy of several anchors and the lack of verified links to existing instances persist after excess track removal. The small robot sample's perfect precision consists of two true frames on one retained physical event.

Each actor, unrestricted or safeguarded, has zero qualified 3D group claims and changes zero vertices. Validation direct holds at 4,386/4,776 lumbar bins. Held direct holds at 3,532/4,821 including the missing s0010 fallback. Validation and held executed sweeps hold at 1,406/1,461 and 785/1,318 separately. Both fixed scopes preserve 100% of incumbent correctness on the evaluated domains, with zero new catastrophic outcomes. Archived C1's transverse direct reference detects 1/17 held first-gap frames and has 37 false positives. The compatible original longitudinal landmark route remains a narrow localized comparison.

**Verdict: FAIL for anatomical repair.** Calibration and measured track rejection improve useful partial evidence in specific tests. The frozen outputs establish zero new fixed joint identities.

### 2.4 Reading it

- The simpler 3D distance association matches the selected learned model on held event coverage and correct absolute ordinals with one fewer spurious track. Both preserve the incumbent exactly.
- The precision improvement trades away 18 true GAP frames and four physical gaps on held direct observations. It leaves enough false GAP observations and missed transitions to prevent an end-to-end gain.
- The marginal obstacle is a combination of qualified SACRUM-to-first-gap-to-surface evidence and false positive hard negatives. More paired examples among already-qualified GAPs leave that missing support unresolved.
- C4-Relative and the recovery policies have zero exact complete counts. All eight held direct attempts include the missing capture and all seven incomplete measured direct sequences. Every measured held robot sequence is also incomplete. Complete-sequence accuracy on held therefore lacks an eligible denominator.

### 2.5 Files

[Calibration counts](PRE_V36_FROZEN_CALIBRATION.csv) · [Prior-shift audit](PRE_V36_PRIOR_SHIFT.csv) · [Physical operating points](PRE_V36_PHYSICAL_OPERATING_POINTS.csv) · [Decoder diagnostic](PRE_V36_DECODER_FAILURES.csv) · [Map outcomes](PRE_V36_FROZEN_MAP_RESULTS.csv) · [Map summary](PRE_V36_FROZEN_MAP_SUMMARY.csv) · [C1 reference](PRE_V36_C1_FROZEN_REFERENCE.csv)

[Precision–recall curves](PRE_V36_validation_precision_recall.png) · [GAP reliability](PRE_V36_validation_gap_reliability.png) · [Track retention tradeoff](PRE_V36_validation_track_tradeoff.png)

## 3. Conditional acquisition — does the experiment justify a matched pilot?

**Criterion.** Identify a particular missing observation, concrete competing anatomical predictions, sufficient downstream utility and a public way to obtain it.

### 3.1 Method

Apply the frozen screen to Experiment A. Candidate-directed virtual poses require verified plausible utility and a specific distinguishing observable. Fixed-lane trajectory geometry is an engineering question distinct from that utility gate.

### 3.2 Setup

Use the actor-visible measured Sacrum and SP geometry as prospective evidence only. A matched pilot, if justified, would be four development anatomies with up to 24 contact-compatible pose requests per arm, on at most one GPU and four CPU cores. No controller redesign is in scope.

### 3.3 Results

**Verdict: NOT ACTIVATED.** All 44 cases have the simple public proximity witness for a prospective Sacrum/SP target. This says nothing about whether an additional view would separate the high-utility alternatives. A lacks a validated missing observation with at least about 300 preservation-compatible identifiable bins across three cases. No C0/C1 poses, acquisitions, matched-budget information comparison or GPU allocations occurred. Additional observation value remains unknown.

### 3.4 Reading it

- A records prospective targets separately from observed anatomy. The four-case matched budget remains a design ceiling only.
- The C decision follows Experiment A. Frozen calibration outcomes do not trigger acquisition.

### 3.5 Files

[Prospective observation screen](PRE_V36_PROSPECTIVE_OBSERVATION.csv) · [Investment decisions](PRE_V36_INVESTMENT.csv)

## 4. Investment and provenance — what is the cheapest useful next test?

**Criterion.** Advance only a specific mechanism with substantial measurable utility, a credible anatomy-separated test and a bounded alternative that can falsify it.

### 4.1 Method

Compare plausible research directions using the identical fixed identities and original preservation policy. Freeze official and research model roles.

### 4.2 Setup

| Allocation | State | Elapsed |
|---|---|---:|
| 55794479 | Failed before scoring. Corrected archive card binding | 0:13 |
| 55794533 | Completed initial A. B stopped at the manifest path | 2:45 |
| 55794618 | A with archived surface witnesses completed | 2:00 |
| 55794691 | Frozen B completed | 0:25 |

The four-CPU allocations used 5:23 total elapsed and **21 CPU-core-minutes 32 seconds**, with zero GPU allocations. Recorded application runtime is 114.86 s for final A and 18.67 s for B. The first retry verified the repair-card and measured map lengths on s0010. The B retry verified the original event replay on s0519 before submitting. The B manifest correction retains the frozen method and validation recipe. No network parameters were fitted or changed.

```bash
"$r/envs/sonogym/bin/python" -m workflows.multi_anatomy.pre_v36_export "$h" docs/research
```

Full actor/evaluator receipts, policy lock, source archives, unaggregated contradictions and arrays are under `$h` on HiPerGator. Replay examples use the existing V34/V35 offline viewer. No frontend change is required.

### 4.3 Results

| Proposed direction | Supporting evidence | Contradicting evidence | Recoverable utility | Required resources | Principal risk | Decision |
|---|---|---|---:|---|---|---|
| Train another event classifier or association head | Frozen calibration recovers one correct held physical ordinal | Precision/coverage tradeoff and geometry matches learned held counting | 0 actual bins | Requires new qualified hard negatives and complete anchor-to-surface supervision | Learning scan conditions or improving precision at negligible coverage | NO-GO |
| Train a complete-map selector or expand inventories | 2,823 bins in unrestricted capacity | O4 eliminates 1,313 maps and selects zero replacements. Simultaneous preservation is infeasible | 0 identifiable bins | Independent observed discrimination before any fitting | Learning evaluator or lineage proxies | NO-GO |
| Add a single absolute landmark or additional local relation | s1391 retains 399 locally safe bins with O1, and some recorded O4 relation checks remove alternatives | The inventory remains ambiguous, including s1391's 0–401 range. Observed paired surfaces only add 24 to the conditional upper delta over the longitudinal/bilateral audit | 0 recoverable. 687 conditional upper bins across O4 groups | Archived measured evidence check only | Landmark/instance misassociation and high-utility alternatives with unrelated differences | NO-GO for training |
| Additional sweeps or controller redesign | Measured Sacrum/SP neighborhoods on 44 cases | No specific public waypoint mechanism meets the utility screen | Unmeasured | If a gate passes, 4 cases, 24 requests per arm, at most 1 GPU and 4 CPU | Coverage gains without hypothesis discrimination | NO-GO |
| Broader side, instance or representation training | Representation is a frequent whole-map difference | Bilateral evidence eliminates zero maps. There is no new verified support disambiguating a specific part or instance change | 0 via tested cues | Obtain aligned qualified point/interface evidence first | Global numbering masks representation changes | NO-GO |

### 4.4 Reading it

- The only narrow follow-up worth falsifying is an **observed anchor-to-instance correspondence and a second independently observed boundary relationship**, evaluated with archived calibrated material and the frozen candidate groups. It targets the unresolved absolute shift and incompatible caudal assignments, especially where one anchor already excludes some alternatives.
- A bounded follow-up would select at most six development anatomies using actor-visible candidate disagreement and existing coverage, split them into three design and three untouched evaluation cases, and require both physical supports to survive view and provenance checks. Use at most four CPU cores for ten minutes, with zero GPU, zero new acquisitions and zero fitting. Record the ability to exclude the remaining high-utility alternatives with a comparison to 3D geometry alone. If evidence qualification fails or the conditional lower gain remains below the 300-bin and three-anatomy screen, retire this line as a training proposal.
- Model A V3 A2, archived E0, V30 E0 + S1, the V34 research incumbent and official R2/G0 retain their roles. V36 has not been launched.

### 4.5 Files

[Investment decision table](PRE_V36_INVESTMENT.csv) · [Job accounting](PRE_V36_JOBS.csv) · [Source and output hashes](PRE_V36_PROVENANCE.csv) · [Replay diagnostic examples](PRE_V36_REPLAY_EXAMPLES.csv)
