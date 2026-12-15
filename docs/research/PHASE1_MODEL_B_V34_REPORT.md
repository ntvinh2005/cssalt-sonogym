# Phase 1 Model B V34 — Anatomical repair and spatial level counting

V34 held the original 2 mm fixed-domain correspondence, all 28,138 lumbar bins, and all 82,788 full-domain bins fixed. The measured actor gained 52 lumbar identities without damaging an E0 + S1 identity. The gain came from baseline-anchored repair on one calibration anatomy. The original 44 anatomies remain development-exposed. Clinical validation is **NOT_ESTABLISHED**. Phase 1 remains open.

## Original benchmark

| Actor | Correspondence | Part | Side | Level | Part and side | Lumbar joint | Full joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| V30 E0 + S1 | 27,610 | 26,561 | 26,129 | 24,175 | 25,877 | 23,220 | 75,923 |
| V34 anchored repair | 27,610 | 26,561 | 26,129 | 24,227 | 25,877 | 23,272 | 75,975 |

The V34 actor achieved 82.70% pooled joint accuracy, 81.44% anatomy macro, 47.47% weakest-quartile macro, and zero on its worst anatomy. Twenty-five of 44 anatomies strictly exceeded 90%. Measured SP/Sacrum support and all already numbered E0 + S1 vertices were retained. Two anatomical maps were edited, affecting 119 vertices in s0912 and 239 in s1206. s0912 had no change on the fixed joint outcome. The 52 correct fills occurred on s1206, which improved from 729/809 to 781/809. D28 remained at 14,775/17,592, calibration improved from 2,699 to 2,751/2,998, and retrospective remained at 5,746/7,548. The 85% and 90% actual milestones were missed.

[Per anatomy](PHASE1_MODEL_B_V34_PER_ANATOMY.csv) · [Per cohort](PHASE1_MODEL_B_V34_PER_COHORT.csv)

## Acquisition and observed events

The direct-pose experiment and guarded motion experiment were run separately. The native raster controller starts from its original contact checks, rotates in place in increments bounded by 12°, and maintains the target transverse plane during translation once within its existing 5° heading error allowance. Scan coordinates came from the public contact grid, the measured E0 + S1 SP center and Sacrum extent, and the archived public pose calibration. No reference coordinates set the primary pilot waypoints.

The locked pilot used five fitting and three inner-validation anatomies. The forward pass used 3 mm nominal separation. A shorter pass reversed direction with a 3 mm lateral offset. The fitting virtual control also used interleaved 1.5 mm samples. The ultrasound-plus-pose study used relative image-coordinate displacement and orientation rather than absolute workspace position. The three classes were Sacrum, Gap, and Vertebral Bone. Unknown and ambiguous frames remained masked for supervision.

The qualification branch verified Model A cortical returns within three native pixels of the first registered bone interface. For GAP, a candidate location must cross a previously annotated posterior gap chord, show an open posterior window with deeper measured return support, and have registered first-interface evidence at both adjoining cortices across the observed route. V15.4 chords localized possible windows and supplied geometry for evaluator checks. Labels required new measured image evidence. The longitudinal margin annotations were not used as transverse frame classes on their own.

The approach follows the published SLIDE abstract's transverse ultrasound classification and state-machine principle. The accessible text did not provide the complete implementation, and the classifier, gap tracker, and coverage rules here are SonoGym implementations. The original abstract reports 88% classification and recognition of all levels in 17 of 20 test scans. The cited clinical endpoints do not measure fixed-bin anatomical identity. [SLIDE](https://doi.org/10.1007/s11548-017-1575-8) · [SLIDE follow-up](https://pubmed.ncbi.nlm.nih.gov/35941333/) · [Structured localization](https://pubmed.ncbi.nlm.nih.gov/41701612/) · [Lumbar sonoanatomy](https://pmc.ncbi.nlm.nih.gov/articles/PMC3474051/)

| Acquisition | Calibrated frames / requests | Qualified plane | Angle min / median / max |
|---|---:|---:|---:|
| Executed transverse | 544/567 | 527 | 57.68° / 89.20° / 90.00° |
| Virtual transverse at nominal 3 mm | 567/567 | 532 | 49.09° / 89.10° / 90.00° |
| Additional dense virtual samples at 1.5 mm | 286/286 | 280 | 63.10° / 89.55° / 90.00° |
| Virtual longitudinal control | 567/567 | 567 longitudinal | 0.00° / 0.00° / 0.00° |

Seven of eight executed forward sweeps met the 80% acceptance gate. A valid forward sweep covered 152.62–177.67 mm in achieved poses. Gaps between accepted poses and some direction deviations remained, with the longest forward gap 23.12 mm. s1373 covered 156.29 mm with 42/56 qualified forward frames, below the engineering threshold. Across both passes, 23 requests failed to converge and 17 further calibrated acquisitions fell below the 80° plane criterion.

The matched comparison keeps 532 valid same-waypoint pairs and finds 87 qualified GAP frames in virtual transverse images versus 13 in the virtual longitudinal controls. Counting distinct gaps within each anatomy, the arms support 28 versus 10 events. This demonstrates more usable event evidence in the tested transverse planes. It does not establish a better final anatomical map.

[Acquisition results](PHASE1_MODEL_B_V34_ACQUISITION.csv) · [Achieved pose records](PHASE1_MODEL_B_V34_PROBE_POSES.csv) · [Matched observation pairs](PHASE1_MODEL_B_V34_PAIRED_OBSERVATIONS.csv) · [Event coverage](PHASE1_MODEL_B_V34_EVENT_COVERAGE.csv)

## Counting and anatomical decisions

O1 counts only recognized gap events after a Sacrum observation, with a bone reset. O2 collapses repeat observations into physical tracks and uses measured order with interruption checks. O3 also requires a verified observed Sacrum before assigning absolute ordinals. It cannot receive a missing intermediate gap. A continuous robot motion can still contain registration or visibility discontinuities. The source uses 25–26 for sacral observations and 27–31 for lumbar structures. The pilot has no independently adjudicated numerical or transitional variant set. Local sequences with unresolved numbering conventions receive no absolute label. Exact sequence success includes both the complete observed subset and all attempted sequences.

| Observations | Qualified gap frames | O1 correct | O2 correct | O3 correct | O3 exact, eligible | O3 exact, attempted |
|---|---:|---:|---:|---:|---:|---:|
| Executed transverse | 89 | 40 | 16 | 16 | 0/2 | 0/8 |
| Virtual transverse, matched density | 87 | 40 | 31 | 31 | 1/1 | 1/8 |
| Virtual dense plus nominal transverse | 125 | 70 | 17 | 17 | 0/2 | 0/8 |
| Virtual longitudinal | 14 | 2 | 1 | 1 | 0/0 | 0/8 |

Compared with O1, the spatial version assigned markedly fewer robot gap frames. It abstained across stretches without resolved evidence, and split recurring evidence for the same physical gap into ten duplicate tracks. Only two robot sequences contained all five qualified events and an observed Sacrum. Neither yielded exact counting even when the event classifications were supplied. In this implementation all qualified Sacrum events already had registered evidence, so the verified-anchor restriction in O3 did not change O2.

[Exact and partial observed-event oracle results](PHASE1_MODEL_B_V34_COUNTING_ORACLES.csv)

### Trained models on three anatomy-separated pilot validation anatomies

| Arm | Qualified frame accuracy | Balanced accuracy | GAP precision | GAP recall | Absolute GAP count correct | Exact eligible / attempted |
|---|---:|---:|---:|---:|---:|---:|
| C3-SLIDE, image only | 98/159 | 57.89% | 14/35 | 14/42 | 2/42 | 0/1, 0/3 |
| C3-Pose | 47/159 | 35.18% | 0/0 | 0/42 | 0/42 | 0/1, 0/3 |
| C3-Spatial | 107/159 | 64.11% | 14/28 | 14/42 | 0/42 | 0/1, 0/3 |
| C3-Spatial with shuffled image–pose association | 43/159 | 21.99% | 7/31 | 7/42 | 0/42 | 0/1, 0/3 |

C3-SLIDE, C3-Pose, and C3-Spatial were trained on four fitting anatomies after the event gate passed. Each arm used 400 AdamW updates and 6,400 anatomy- and event-balanced center draws covering 227 distinct centers. The image-and-pose model uses a convolutional encoder and a four-neighbor SE(3) fusion module. Context comes from physical proximity rather than frame index, and context outside the radius is masked. Sacrum/GAP/bone F1 was 0.795/0.394/0.730 for C3-Spatial, versus 0.718/0.364/0.687 for C3-SLIDE. Relative pose improved classification on this comparison, with identical GAP recall. C3-Spatial missed six distinct true gap events, duplicated nine tracks, and merged two on the three validation anatomies.

C3-Spatial associated 4/10 comparable repeated observations correctly and kept 17/17 comparable distinct-event pairs separate. Reversing the available forward observations after classification left the spatial count unchanged at zero correct, while image-only sequential counting fell from one correct interval to zero. A missing-block control preserved the same limitation. On virtual longitudinal views from these three anatomies, C3-SLIDE and C3-Spatial achieved 20.18% and 21.13% balanced accuracy. The complementary-plane effect is specific to the requested planes and data. C3-Spatial inference took 10.1–13.1 ms per validation sweep on the measured GPU run, excluding model loading and archive decoding.

The first training submission `55778588` failed during its first forward pass because quantile normalization changed the image dtype to double precision. The retry fixed the dtype and used the same locked data, seed, and optimizer. Job `55779660` produced all three trained checkpoints. The V34 90% classification and 85% exact sequence targets were missed. The observation-constrained oracle already showed that sparse evidence and unreliable event association limited counting before training.

[Model comparison](PHASE1_MODEL_B_V34_MODEL_C3.csv) · [Per-anatomy model validation](PHASE1_MODEL_B_V34_MODEL_C3_VALIDATION.csv) · [Sequence and repeat controls](PHASE1_MODEL_B_V34_SEQ_SENSITIVITY.csv) · [Checkpoint hashes](PHASE1_MODEL_B_V34_CHECKPOINTS.csv)

### C1 and measured C3 repair assessment

The comparison used frozen C1 replicas whose original fitting and calibration excluded each tested anatomy. The replications used archived policy scores and required a valid pair of localized margins. On the three inner-validation robot sweeps, C1 assigned no supported L5–S1 detection among nine qualified first-gap frames. C3-Spatial also assigned none correctly and emitted one first-gap false positive. This direct comparison does not establish an absolute-numbering advantage over C1.

The actor associated calibrated robot returns with established E0 instances and required a counted track to connect both observed sides of the transition. It neither estimated ownership from an inter-gap slab nor superseded the baseline with an unrelated map. None of the three cases produced a qualifying group link. The C3-evidence diagnostic searched the sealed alternatives, and the emission retained the exact E0 + S1 identity at 1,381/1,614 fixed lumbar bins, with zero gains and zero damage. This integration result comes from the pilot domain only.

[Same-frame C1 and C3 comparison with actual repair output](PHASE1_MODEL_B_V34_MODEL_C_INTEGRATION.csv)

## Repair generation and preservation

The actor continued to use the exact E0 + S1 reconstruction, part, side, membership, and anchor. Same-reconstruction donor associations first confirmed identical vertex IDs and physical coordinates. Cross-reconstruction proposals needed near and reverse-consistent measured membership support within the original 2 mm distance and accepted only coherent whole-instance level changes. Coupled whole-chain shifts remained separate research hypotheses. The deterministic emission filled unresolved instances only when same-domain and other-domain donors agreed without a competing complete-map assignment. Actor maps were sealed in job `55778127`; evaluator scoring opened the reference in job `55778134`.

| Complete-map inventory | V32 | V34 |
|---|---:|---:|
| Perfect Level Oracle | 26,750 | 26,750 |
| Fixed-cluster Oracle | 26,450 | 26,450 |
| Unrestricted Candidate Oracle | 26,091 | 26,095 |
| E0 + S1 constrained | 25,243 | 25,356 |
| Archived E0 constrained | 25,115 | 25,142 |
| Official R2/G0 constrained | 25,398 | 25,401 |
| All three constraints | Infeasible | Infeasible |

The E0 + S1 constrained inventory exceeds the 25,325 feasibility target by 31 bins. This uses evaluator-perfect selection of complete maps. Five new same-reconstruction proposals entered the optimum under E0 + S1. The only gain in the unrestricted envelope was four bins on s0058. The larger constrained gain came from feasible lower-damage alternatives alongside the original candidate pool. The 26,732 Candidate Oracle objective and 26,000 constrained stretch objective were missed.

| Comparator | Full shared preserved | Lumbar shared preserved | Lumbar gain / damage | Anchor safeguard |
|---|---:|---:|---:|---:|
| E0 + S1 | 75,923/75,923 | 23,220/23,220 | 52 / 0 | 44/44 |
| Archived E0 | 72,382/72,382 | 19,679/19,679 | 3,593 / 0 | 44/44 |
| Official R2/G0 | 71,142/72,288 | 18,526/19,112 | 4,746 / 586 | 37/44 |

There was no lost measured correspondence or newly catastrophic anatomy relative to E0 + S1. The stratified outcome was concentrated in calibration. The ordinary anatomy-paired bootstrap 95% percentile interval for pooled change is 0.00 to 0.59 percentage points across 10,000 resamples. Gains were concentrated on one case and do not meet the multi-anatomy advancement protection. The actor failed both official-route 99% preservation criteria and the official anchor safeguard. No verified repair changed the worst three actual results. s1391 remained at 0/414 with a 401-bin whole-map candidate, s1372 remained at 49/623 with 397 available, and s1123 remained at 212/687 with 600 available. The fill policy cannot replace a fully numbered but shifted map without affirmative evidence for the entire chain.

## Split-compatible candidate generation and learned selection

V34 reused the sealed V33 nested Model A and B checkpoints and route-specific relation fits. The independent case fits retained all seven outer exclusions, and the three fitting-route inventories were evaluated out of fit. V29 bilateral witnesses were added on the same measured clouds, H3 and four bounded V27 trials augmented the original candidate pool, and local proposals required measured support at their repair boundaries. C3 did not supply split-compatible absolute evidence for this comparison. The E0 + S1 benchmark map remained an external development comparator.

| Seven previously opened outer-fold anatomies | Correct lumbar bins / 3,951 |
|---|---:|
| V33 original P2 | 2,617 |
| V34 bilateral P2, before selector | 2,649 |
| V33 Candidate Oracle | 3,130 |
| V34 bilateral Candidate Oracle | 3,161 |
| Add H3 | 3,161 |
| Add V27 | 3,230 |
| Add boundary-supported local repairs | 3,230 |
| V34 unrestricted pairwise | 2,743 |
| V34 unrestricted gain and damage | 2,707 |
| V34 validation-locked safeguarded output | 2,678 |
| E0 + S1 external comparator | 3,242 |

The pairwise and gain/damage models used completed-map utility on 17 out-of-fit cases. There were 8,735 eligible weighted case-local pairs, with 17 independent fitting anatomies. Four separate inner-validations locked the safeguarded pairwise policy before outer diagnostics. The safeguarded output retained all previously correct bilateral P2 bins and gained 29. The original unrestricted V33 pairwise result was 2,805 and surpassed the new unrestricted result. The V34 nested inventory gained 100 oracle bins while still falling 367 bins short of the prior cross-representation inventory on these cases. The published single-arm comparison therefore supports the bilateral and V27 contributions to capacity, and the guarded selector's limited local gain.

[Candidate ablations](PHASE1_MODEL_B_V34_NESTED_ABLATION.csv) · [Actual decision outputs](PHASE1_MODEL_B_V34_NESTED_ACTUAL.csv) · [Anatomy and checkpoint lineage](PHASE1_MODEL_B_V34_NESTED_LINEAGE.csv)

## Transverse-assisted geometric side

Part, membership, geometry and vertebral level stayed fixed. An actor-visible return needed physical proximity to an existing measured structure. Midline hypotheses used supported SP echoes, while bilateral hypotheses required compatible left and right measurements of the same part. The replacement branch could revise a legacy fallback side when its original geometric side was unresolved and three physically distinct stations supported the same direction. The fill-only branch preserved already resolved sides.

| Pilot comparison | Joint / 5,020 | Reversed sides | Gain / damage |
|---|---:|---:|---:|
| E0 + S1 | 4,576 | 34 | 0 / 0 |
| Restore incumbent bilateral geometry | 4,578 | 34 | 2 / 0 |
| Virtual longitudinal additions | 4,578 | 32 | 2 / 0 |
| Virtual transverse additions | 4,580 | 30 | 4 / 0 |
| Executed transverse, fill only | 4,576 | 34 | 0 / 0 |
| Executed transverse, revise weak legacy sides | 4,584 | 26 | 8 / 0 |

Executed transverse observations provided 16 bilateral witnesses versus zero in the virtual longitudinal control. The eight correct side changes were all on validation anatomy s0358. They recovered part of the 36-bin perfect-side headroom on this pilot. The executed-side comparison supports a local effect and retains all prior joint correctness on these cases. The 44-case actor table does not extrapolate this restricted acquisition result.

[Side-only comparisons](PHASE1_MODEL_B_V34_SIDE_PILOT.csv)

## Targeted fitting data

The active fitting-only acquisition selected supported poses using qualified prior ownership or out-of-fit semantic and instance ambiguity. This privileged virtual protocol was separate from the public robot acquisition. All 159 intended direct renders produced valid registered images on eight fitting anatomies. The measurements qualified 6,322 first-interface echoes, corresponding to 3,080 distinct physical surface-and-instance bins. There were 109 surface-and-instance bins with two verified image-plane normals differing by at least 20°.

The semantic funnel produced 119 hard echo draws before spatial deduplication, 78 hard physical-and-instance bins within the new package, and 63 additional physical hard bins when compared on the 1.5 mm grid with the previous verified examples. The old and new evidence combined to 248 unique hard bins across the eight anatomy attempts. The largest case had 61, below the required 64. The 820 raw adjacent-negative pairs reduced to 252 distinct physical pairs representing one independent adjacent-instance pair in s1364. No anatomy met both the hard-count and diversity requirements. The Model B training gate stayed closed.

[Targeted supervision counts](PHASE1_MODEL_B_V34_TARGETED_SUPERVISION.csv) · [Distinct surfaces and adjacent-instance diversity](PHASE1_MODEL_B_V34_HARD_DIVERSITY.csv)

### New fitting assets and unresolved ownership

The unused source pool contained s0477, s0859, s0950, s1086 and s1124. The initial batch prepared s0477 and s0859 in a fitting-only manifest using the pinned licensed source, screened CT hashes, processed 1.5 mm geometry, native coordinate round-trip checks, and existing 915-waypoint contact planning. Each prepared plan had 915 statically admissible waypoints. No newly prepared anatomy entered fitted weights or actor scoring. These geometry packages still need measured echo acquisition and qualified subregion ownership. The other three source assets were left outside the bounded batch. [Licensed source dataset](https://zenodo.org/records/10047263)

The fitting audit sampled up to 12 unexplained vertices per stratum and anatomy, 192 total. Of these, 67 had no same-ray match in the transfer window, 12 additionally lay beyond the surface limit, 36 had a same-ray match without qualified ownership, 17 were boundary exclusions, and 60 matched a qualified ray while structure ownership remained unresolved. No unknown vertex was relabeled. The counts characterize the stratified sample and cannot estimate prevalence across the entire unresolved pool.

[Prepared source assets](PHASE1_MODEL_B_V34_PREPARED_ASSETS.csv) · [Fitting-only ownership audit](PHASE1_MODEL_B_V34_OWNERSHIP_AUDIT.csv)

## Advancement and artifacts

Archived E0, V30 E0 + S1, Model A V3 A2 and the official R2/G0 recipe retain their established roles. V34 provides a research actor and a larger preservation-constrained inventory. The reports distinguish new trained Model C predictions, observed-event oracles, new candidate capacity, and actual emitted anatomical identities. No V35 was launched.

### Verification and reproduction

The campaign used the `anest-dept` allocation, at most four allocated CPU cores at a time, and one L4 for each GPU job. The actor repair generation and scoring ran separately. The nested reconstruction reused completed sealed case work when the initial sequential schedule was replaced by four single-threaded CPU workers preserving the original per-case solver budgets.

All 492 selected regression tests passed. The replay reconciled all 44 measured clouds and 37,405 original frame slots. Chromium verified the exact repair route, registered-frame scrubbing, explicit reference-layer loading, and mobile display. Earlier Chromium attempts exposed a viewport-width assertion and a narrow-layout overflow. The final export fits the counting controls within a 390 px viewport and the browser audit recorded zero script errors.

| Experiment | Slurm jobs |
|---|---|
| Guarded robot and virtual acquisition | `55777977`, `55778184` |
| Event qualification and counting bounds | `55778587` |
| C3 training and validation | `55779660` |
| Baseline repair and sealed fixed-domain evaluation | `55778127`, `55778134` |
| Nested inventories and decision training | `55779884` |
| Frozen-identity side comparison | `55779122` |
| Targeted fitting acquisition and supervision | `55779123`, `55779124`, `55779125` |
| C1 and C3 integration checks | `55779651` |
| New fitting assets and ownership audit | `55780103` |
| Regression, original replay and Chromium | `55779652` regression and fusion; `55784307` final Chromium |

[Slurm job accounting and runtimes](PHASE1_MODEL_B_V34_HPG_JOBS.csv) · [Checkpoint hashes and training runtime](PHASE1_MODEL_B_V34_CHECKPOINTS.csv)

The offline bundle is `/orange/lampotan/shared/vinhnguyen1/sonogym-v34/MODEL_B_V34_ANATOMICAL_REPAIR_AND_SPATIAL_COUNTING_REVIEW.zip`. Extract it and open `viewer/index.html`. **V34 spatial counting** presents achieved probes, frame predictions and gap tracks, and **V34 · Baseline-anchored repair** presents the sealed 3D maps. Both views load the reference layer only on request.
