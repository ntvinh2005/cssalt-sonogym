# Phase 1 Model B V33 — Breaking the Information Bottleneck

V33 tests whether additional simulator views supply missing anatomical evidence and builds an anatomy-nested dataset for training complete-map decisions. The fixed reference domains, 2 mm measured-correspondence tolerance, anatomical ownership, and promotion rules are unchanged.

## Result

**V33 repaired transverse capture and trained two anatomy-nested joint selectors. The safeguarded selector, complementary features and verified hard data did not support end-to-end promotion. Neither final benchmark target was reached.**

| Completion gate | Measured outcome | Decision |
|---|---|---|
| Transverse acquisition | 14/16 robot frames within plane tolerance, 32/32 valid virtual transverse frames | Simulator engineering pass |
| Complementary information | More qualified midline and bilateral frames, with lower or equal discrimination than budget-matched same-plane additions | No integration |
| Verified hard data | 442 points across 17 fitting anatomies, zero anatomies meeting both diversity criteria | Targeted training gate closed |
| Joint selectors | 17 fitting, 4 validation, 7 outer-held. Two models trained. Unrestricted pairwise gains 188 net lumbar bins over nested P2 | Local diagnostic gain, fails preservation and external comparison |
| Original-domain result | 26,091/28,138 Candidate Oracle and 23,220/28,138 best actual research comparator | Both accuracy targets missed |

A lumbar bin requires corresponding measured geometry, anatomical part, side and absolute lumbar level. Unmatched and unresolved bins count as incorrect. The full fixed domain has 82,788 bins. The lumbar domain has 28,138 bins across D28, calibration and retrospective, with 17,592, 2,998 and 7,548 bins respectively. All 44 cases remain development-exposed. Clinical validation remains `NOT_ESTABLISHED`. Phase 1 remains open.

## 1. Transverse acquisition — can the simulator render and the robot reach a complementary plane?

`stage1_landmark_v33_capture.py` locks separately measured virtual and robot workstreams. The capture job uses the existing SonoGym conv renderer and calibrated snapshot interface.

**Criterion.** At least 80% of the predefined robot transverse requests must yield a contact-valid registered image with an unsigned image-plane angle of at least 80° from the corresponding longitudinal image. The target is engineering feasibility in the simulator.

### 1.0 Quantities

| Quantity | Definition |
|---|---|
| Plane angle | Arccosine of the absolute inner product between the two calibrated image-plane normals |
| Verified echo | A public detector return whose registered image ray has a unique supported echo at the first bone interface and qualified CT surface ownership |
| Completed-map utility | Number of gained joint bins minus number of damaged joint bins relative to the baseline on the same fixed domain |

### 1.1 Method

- V32 requested the final yaw at the first intermediate translation waypoint, with up to eight actions per waypoint and a lane stop after four consecutive failures.
- V33 tests two fixed contact positions per anatomy. Translation holds the starting yaw. The guarded rotation then advances through 0°, 30°, 60°, 90°, 60°, 30° and 0°, using increments no larger than 12° and no more than 16 actions per increment. The native command, contact, mapping and final 5° tracking checks remain in force.
- The virtual experiment uses the same public contact grid and native posterior-surface placement as the archived simulator setup. It renders at requested end-effector poses without executing the scan trajectory. A native contact check and independent native-lattice registration check precede export. Anatomical labels supply evaluator evidence after actor capture.
- The virtual arms use twelve paired contact poses per case. Four are longitudinal controls, four target 90° transverse and four target 30° oblique. Pairing uses identical positions and equal frame budgets. The pose category describes intended orientation. It does not confer a TP, SAP or interlaminar identification.
- Sonoanatomy studies motivate complementary windows and transition-first hypotheses. Sequential localization and registered multiview work motivate the information test. These sources describe different acquisition and evaluation settings. [Karmakar et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3474051/) · [Loggia et al.](https://vivo.weill.cornell.edu/display/pubid41701612) · [Hetherington et al.](https://pubmed.ncbi.nlm.nih.gov/28361323/) · [Van Assche et al.](https://doi.org/10.1109/TMRB.2025.3550662) · [MVPNet](https://arxiv.org/abs/1909.13603) · [China et al.](https://pubmed.ncbi.nlm.nih.gov/40516484/)

### 1.2 Setup

| Item | Resolved value |
|---|---|
| Motion and render jobs | `55740510` one-case preflight, `55740972` eight-case batch |
| Capture source revision | `db08862` |
| Fitting pilot | `s0703,s0720,s1267,s1373,s1403` |
| Validation pilot | `s0358,s0726,s1374` |
| Allocation | `anest-dept`, 4 CPUs, 1 NVIDIA L4, driver 580.178.04 |
| Pose lock | `acquisition/capture_plan.json` and per-session SHA-256 seals |
| Runtime | Native SonoGym conv renderer and original package calibration |

```bash
sbatch --job-name=sg-v33-capture --chdir="$out" hpg/jobs/stage1_model_b_v33_capture.sbatch "$out" "$profile" full
```

`out` is `/orange/lampotan/shared/vinhnguyen1/sonogym-v33`. `profile` is the frozen `machine-config.env` under the V10.1 `cases/s1123/capture-job-54497325/context` directory. The batch uses `capture-source.tar.gz` and starts from the V32-paired public contact plans.

### 1.3 Results

| V32 transverse command disposition | Commands |
|---|---:|
| Yaw outside tolerance at timeout | 26 |
| Position and yaw outside tolerance at timeout | 6 |
| Skipped after the lane failure cap | 96 |
| Valid transverse captures | 0 |

All 32 attempted V32 commands retained finite contact proxies, valid command mapping and no terminal guard flag in their last recorded action. Median yaw error at timeout was 24.64°. Median position error was 3.36 mm.

| V33 pilot | Planned | Valid | Within 10° of transverse |
|---|---:|---:|---:|
| Virtual frames, all orientations | 192 | 192 | — |
| Virtual transverse subset | 32 | 32 | 32 |
| Robot captures, all rotations | 112 | 108 | — |
| Robot transverse subset | 16 | 15 | 14 |

Among the fifteen valid robot transverse images, measured plane angles covered 79.83°–85.39° with a median of 82.06°. The 30° and 60° robot groups had median plane angles of 28.35° and 58.68°. Virtual transverse angles covered 81.04°–90.00° with a median of 89.29°. Virtual oblique angles covered 25.58°–35.07° with a median of 29.90°. The model still distinguishes native reduced yaw error from image-plane angle after local contact-normal changes.

**The simulator engineering criterion passed.** The guarded robot acquired 14/16 (87.50%) registered transverse images within tolerance. The two remaining robot transverse outcomes are one motion timeout and one valid but slightly off-angle image.

### 1.4 Reading it

- The V32 controller did not reject a valid calibrated image because of anatomy. It stopped before stable orientation was reached. The bounded fixed-position correction resolves that engineering failure on the predefined pilot.
- Virtual images show rendering capability and calibrated pose changes. The separately executed rotation establishes robot feasibility under the simulator's retained guards.

### 1.5 Files

[Archived transverse command classification](PHASE1_MODEL_B_V33_V32_TRANSVERSE.csv) · [Virtual image-plane verification](PHASE1_MODEL_B_V33_DIRECT_ORIENTATION.csv) · [Executed rotation verification](PHASE1_MODEL_B_V33_ROTATION_ORIENTATION.csv)

## 2. Observation information — do complementary views discriminate anatomical alternatives?

`stage1_landmark_v33_information.py` generates public echo evidence and independently validates its first visible bone interface and registered ownership.

**Criterion.** Assess incremental discrimination against original observations and matched same-plane additions on common measured support. Missing positive or negative classes and missing anatomy-level validation make a contrast inconclusive.

### 2.1 Method

- Original frame and pose IDs are preserved. Public image features use 36 pooled intensity values from a 24 mm window around each measured return.
- Geometry-only, original-image, same-plane addition, complementary addition and shuffled addition controls use identical fixed bins in each comparison.
- Compact regularized probes predict TP versus SAP, lumbar versus Sacrum and same-vertebra relation. The probes are anatomy-separated. No direct absolute-level or left/right model is fitted.
- The first public detector uses the archived cortical echo rule. The recovery experiment uses the new outer-route Model A, fitted without the three pilot validation anatomies, on the exact same virtual images. The published first-interface and local-boundary qualification remains in force.
- The evaluator can inspect observed midline, bilateral and Sacrum interfaces. It cannot count a surface behind the first observed interface. Acquisition and viewpoint placement use the existing anatomy-assisted simulator setup.

### 2.2 Setup

```bash
sbatch --dependency=afterany:55744775 --chdir="$out" hpg/jobs/stage1_model_b_v33_information.sbatch "$runtime" "$root" "$out" "$out/canonical-source.tar.gz" learned training evaluate
```

The archived detector and inventory audit ran as `55743684`. The learned readout and downstream evidence ran as `55744776`. `runtime` is the project `cssalt-sonogym-runtime` directory and `root` is the project artifact directory.

### 2.3 Results

The 32 unchanged virtual-plane controls were pixel-identical. All 32 transverse renders differed from their paired longitudinal images. This verifies that pose changes affect the native renderer under identical contact targets.

| Readout on 96 frames per arm | Same-plane additions | Complementary additions |
|---|---:|---:|
| Archived-rule verified rays | 215 | 165 |
| Scratch MA3 verified rays | 5,122 | 4,792 |
| Scratch MA3 reobserved fixed bins | 1,082 | 843 |
| Scratch MA3 newly corresponding fixed bins | 0 | 0 |
| Qualified midline frames | 21 | 40 |
| Qualified bilateral frames | 0 | 3 |
| Sacrum-supported frames | 44 | 32 |

The archived rule supplied only 13 common-support bins across one fitting and one validation anatomy, too few for a valid binary contrast. Scratch MA3 supplies 602 common-support bins across all eight pilot anatomies, with 234 bins on the three validation anatomies. TP/SAP uses 68 validation bins on those three anatomies. Same-vertebra uses paired evidence on two validation anatomies.

| Scratch MA3 comparison | Geometry only, AUC / balanced accuracy | Original image, AUC / balanced accuracy | Same-plane additions, AUC / balanced accuracy | Complementary additions, AUC / balanced accuracy |
|---|---:|---:|---:|---:|
| TP/SAP | 1.000 / 78.33% | 0.980 / 68.64% | 1.000 / 83.33% | 1.000 / 82.99% |
| Lumbar/Sacrum | 1.000 / 95.75% | 1.000 / 97.50% | 1.000 / 97.71% | 1.000 / 96.08% |
| Same vertebra | 0.880 / 84.65% | 0.897 / 85.55% | 0.944 / 87.63% | 0.901 / 82.53% |

**Complementary planes add observed midline and bilateral evidence. The identity information gate fails in this pilot.** The tested complementary features do not outperform the matched same-plane additions. Saturated AUC in the semantic controls, small independent validation counts, sparse paired support and absent new fixed correspondences limit the conclusion. No scan arm was fed into the original-benchmark actor; predictor output and verified surface evidence are retained separately.

### 2.4 Reading it

- Echo qualification and matched anatomical support are separate from image validity and robot success.
- An anatomy with multiple correlated views contributes one anatomy-level validation example.

### 2.5 Files

[Archived rule probe](PHASE1_MODEL_B_V33_INFORMATION.csv) · [Learned echo readout probe](PHASE1_MODEL_B_V33_LEARNED_READOUT.csv) · [Matched per-anatomy readout](PHASE1_MODEL_B_V33_LEARNED_READOUT_PER_ANATOMY.csv)

## 3. Verified fitting supervision — how much usable anatomical data was constructed?

`stage1_landmark_v33_training_data.py` inventories authorized source assets and writes point, ray, pose, anonymous instance, part, view and pairing records for actual measured fitting data.

**Criterion.** The targeted Model B branch requires at least eight fitting anatomies with at least 64 verified hard semantic points and four eligible distinct instances per anatomy.

### 3.1 Method

- The pinned TotalSegmentator v2.0.1 subset was screened against V10.1, V11.1 and V17 exposures. Reserved case contents were excluded. The full v3 archive is absent from the project cache.
- The hard semantic dataset is extracted from out-of-fit predictions on the 17 fitting anatomies in fold 2. It retains the V26 two-frame matching and 1 mm surface-distance qualifier, removes boundary/conflicting ownership and uses 1.2 mm maximum raw-to-fused RMS.
- The multi-view subset requires genuinely distinct calibrated image normals separated by at least 20° and a 5 mm origin baseline. The semantic dataset has no multi-lane requirement. Qualified virtual corroboration is reported separately from existing registered views.
- Positive pairs are verified same-instance observations separated by at least 6 mm within a 12 mm neighborhood. Negative pairs are verified nearby same-part observations on adjacent levels. The model does not receive absolute labels as prediction targets.

### 3.2 Setup

The fitting dataset in `$out/dataset/training_records` holds point and ray arrays and source seals. Dataset construction runs after the sealed nested actors via the `training` action of `stage1_model_b_v33_information.sbatch`. The public source archive is [TotalSegmentator v2.0.1 subset, Zenodo 10047263](https://zenodo.org/records/10047263).

### 3.3 Results

| Item | Count |
|---|---:|
| CT source IDs indexed | 102 |
| Previously screened compatible source IDs | 46 |
| Reserved IDs handled through metadata only | 11 |
| Screened IDs without prior case artifacts or allocated initial role | 5 |
| Newly prepared CT anatomies | 0 |
| Fitting anatomies with measured training records | 17 |
| Initial labeled hard points | 845 |
| Failed ray provenance or boundary qualification | 403 |
| Additional RMS rejections after ray qualification | 0 |
| Verified hard semantic points | 442 |
| Distinct hard-instance contributions across anatomy records | 55 |
| Hard vertices with distinct registered original views | 6 |
| Hard vertices corroborated by the complementary virtual pilot | 10 |
| Verified same-instance positive pairs | 158,936 |
| Verified adjacent same-part negative pairs | 250 |
| Fitting anatomies passing both point and instance gates | 0 of 17 |

The maximum qualified hard semantic count on one anatomy is 62. A further 39,602 potential-stratum vertices lack qualified ownership, before admission to labeled hard examples. The five screened-unused cases are fewer than the twelve independent fitting/validation cases needed, even before proving new annotation and capture readiness.

**The expanded measured fitting dataset falls short of the targeted-training diversity gate.** The 442 verified hard points are 70 short of the necessary aggregate minimum. Their distribution is also insufficient. The many positive pairs share fitting points and instances, so they do not supply the missing independent hard semantic examples. Scratch J-Long was trained to construct split-compatible selector inputs. The conditional hard-example and observation-aware Model B arms were not activated.

### 3.4 Reading it

- New virtual observations and a verified expanded supervision dataset are separate from acquisition of new patient anatomies.
- Historical CT-subregion transfer remains automated and research-scoped. Registry screening establishes documented source-ID exclusions and does not establish independent clinical populations.

### 3.5 Files

[Source inventory](PHASE1_MODEL_B_V33_ASSETS.csv) · [Hard-example qualification funnel](PHASE1_MODEL_B_V33_HARD_DATA.csv)

## 4. Nested decisions — can valid completed-map data support a learned selector?

`stage1_landmark_v33_nested.py`, `stage1_landmark_v33_candidates.py` and `stage1_landmark_v33_selector.py` construct the missing fold-local upstream fits, candidate inventories, targets and policy outputs.

**Criterion.** At least eight fitting and four validation anatomies with alternative completed maps are required before training. Advancement also requires the existing preservation and catastrophe gates and a positive anatomy-paired actual improvement.

### 4.1 Method

- V17 fold 2 is reused with 17 fitting, four inner validation and seven outer-held anatomies. Three nested groups each exclude their scored fitting anatomies. A distinct upstream stack fitted on the 17 fitting anatomies supplies both the inner and outer inventories.
- Every route trains MA3 from scratch for eight full-frame epochs with fixed threshold 0.50. It uses registered original image and supervision arrays with no archived model predictions in actor inference. Each route trains a scratch J-Long for 72 full-scene passes and chooses one G0 bandwidth factor from 0.75, 1.00 and 1.25 using only its own fitting-side instance recovery.
- Refit anatomical and Sacrum priors, signed E2 relation probabilities and the upstream S2-feature head on the route fitting data. Use existing ordinal hypotheses, H2 generation, cautious completion and P2 acceptance. The nested baseline is the resulting E0-family actor with geometric side and legacy fill. Exact V30 E0 + S1 is retained as the original benchmark comparator.
- The nested selector fits two small anatomy-balanced models on complete joint utility. The pairwise logistic model learns preference under a regularization penalty of 0.1. The weighted ridge model predicts expected gain and damage in both scopes. Both use measured support, semantic support, side, signed edges and Sacrum geometry. Actor feature files contain neither anatomy identifiers as model inputs nor evaluator correctness.
- The safeguard requires predicted lumbar net gain of at least 1% of the local denominator, predicted full and lumbar damage rates no greater than 1%, nondecreasing mean signed-edge support and an available measured Sacrum anchor. The archived P2-style map is a full fallback for that nested representation. Inner validation selects between safeguarded policies. Outer outputs are sealed before opening fixed-domain utility.

### 4.2 Setup

```bash
sbatch --job-name=sg-v33-nested-a --chdir="$out" hpg/jobs/stage1_model_b_v33_nested.sbatch "$runtime" "$root" "$out/nested" "$out/model-a-source.tar.gz" model-a
sbatch --job-name=sg-v33-candidate-maps --chdir="$out" hpg/jobs/stage1_model_b_v33_nested.sbatch "$runtime" "$root" "$out/nested" "$out/candidate-fitting-source.tar.gz" candidates selector
```

Job `55740973` supplies the four reconstruction routes. `55744775` reuses the durable scratch checkpoint after correcting the upstream ranker lookup. Across their respective roles the four MA3 fits process 344,640 frame exposures and 21,533 updates. The four 74,648-parameter J-Long fits process 3,672 scene updates, 15,764,040 semantic point exposures and 4,439,028 eligible sampled instance-point exposures. Repeated routes and passes share observations. The outer MA3 checkpoint is `4327ca5b53b01d0350380fbeae5c742e2770931e2f3fbb41ed5ff4e0adcf5c54` and the outer J-Long checkpoint is `209bc2269738de5aa8b1853c37dc6ca5f7781406fff45f0a73aaf25698681a5f`.

### 4.3 Results

The final dataset contains 381 completed fitting maps on 17 anatomies, 113 validation maps on four anatomies, and 156 outer-held maps on seven anatomies. The pairwise model trained on 3,352 utility-separated fitting comparisons. Both learned models generated unrestricted and safeguarded decisions. Inner validation locked safeguarded pairwise. Its validation output had 1,850/2,431 correct bins, equal to nested P2. Unrestricted pairwise had 1,805 and unrestricted gain/damage had 1,673.

| Actual or diagnostic on seven held anatomies | Lumbar correct / 3,951 | Full correct / 13,285 | Macro | Worst | Tail | >90% | Gained | Damaged |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nested P2 | 2,617 (66.24%) | 11,617 | 68.67% | 0.00% | 19.25% | 2 | 0 | 0 |
| Nested S2 top | 2,756 (69.75%) | 11,756 | 72.31% | 20.12% | 29.30% | 2 | 197 | 58 |
| Unrestricted pairwise | 2,805 (70.99%) | 11,805 | 73.45% | 11.52% | 22.00% | 4 | 238 | 50 |
| Unrestricted gain/damage | 2,754 (69.70%) | 11,754 | 72.21% | 11.52% | 25.01% | 3 | 195 | 58 |
| Either safeguarded selector | 2,617 (66.24%) | 11,617 | 68.67% | 0.00% | 19.25% | 2 | 0 | 0 |
| Nested Candidate Oracle | 3,130 (79.22%) | 12,130 | 82.04% | 38.62% | 51.93% | 4 | 781 | 268 |

Gains and damage use nested P2 as denominator for preservation and the lower quartile is the mean of the lowest two anatomy accuracies. Unrestricted pairwise preserved 98.09% of previously correct local lumbar bins and 99.57% of previously correct local full bins. Neither unrestricted selector caused a new local catastrophe. The anatomy-paired bootstrap interval for the pairwise macro change versus nested P2 is +0.02 to +9.73 percentage points, with seven cases and 2,000 resamples. The pairwise choice raises s0058 from 0 to 59 correct bins, while 453 remain wrong. It loses 47 net bins on s1405. Original E0 + S1 scores 3,242 and official + S1 scores 3,311 on these same 3,951 fixed bins.

**The nested data supported selector training. The trained policies fail promotion.** Unrestricted pairwise improves its nested baseline by 188 joint bins and still misses lumbar preservation. Even perfect selection from this nested inventory would score 112 bins below E0 + S1 on these seven anatomies. The safeguards preserve the nested incumbent without realizing the unrestricted gain.

### 4.4 Reading it

- The outer fold is excluded from all new fitting. Historical fixed cases are outside this experiment. The resulting evidence is development performance on seven previously exposed benchmark cases.
- The 17 nested cases and four inner cases are independent anatomy units for the selector. Many candidate comparisons within one anatomy cannot increase that count.

### 4.5 Files

[Split and checkpoint lineage](PHASE1_MODEL_B_V33_LINEAGE.csv) · [Fitting completed-map supervision](PHASE1_MODEL_B_V33_TRAINING_UTILITIES.csv) · [Inner validation](PHASE1_MODEL_B_V33_VALIDATION.csv) · [Outer per-anatomy outcomes](PHASE1_MODEL_B_V33_PER_ANATOMY.csv)

## 5. Capacity, sequence evidence and promotion

`stage1_landmark_v33_evaluate.py` measures evaluator-only capacity of the existing V32 whole-map inventory augmented with the seven nested inventories.

**Criterion.** Targets remain 27,294 Perfect Level bins, 27,013 fixed-cluster bins, 26,732 Candidate Oracle bins and 25,325 actual fixed lumbar joint bins. Promotion retains the shared full and lumbar 99% condition, off-support loss accounting, strong anatomy and historical safeguards and Sacrum anchor protection.

### 5.1 Method

- Select one complete candidate per anatomy for capacity. The preserved oracle applies the original V32 integer constraints with exact baseline correspondence on the same physical bins.
- Report original benchmark E0 + S1, actual nested policies and the evaluator bounds under their respective measurement domains. A full-benchmark selector is not extrapolated from a single held-fold pilot.
- From recorded registered sweeps, observe continuous segments and measured Sacrum support. Use only fitting-side learned displacement and spacing to nominate potential starts, retain unresolved/null, and compare complete maps on common tracked nodes. Synthetic shifts test sensitivity. No nested Model C route is available.

### 5.2 Setup

The evaluation action verifies V32 fixed-reference hashes and nested actor identities. Runtime outputs include `nested/capacity.json`, `nested/actual_preservation.json` and `nested/sequence.json`.

### 5.3 Results

| Original benchmark diagnostic | V32 | V32 plus V33 nested candidates on seven cases |
|---|---:|---:|
| Measured correspondence | 27,966 | 27,966 |
| Correct part, aggregate maximum | 27,022 | 27,039 |
| Perfect Level Oracle | 26,750 (95.07%) | 26,750 (95.07%) |
| Fixed-cluster Oracle | 26,450 (94.00%) | 26,450 (94.00%) |
| Candidate Oracle | 26,091 (92.73%) | 26,091 (92.73%) |
| E0 + S1 actual comparator | 23,220 (82.52%) | 23,220 (82.52%) |

Best candidate capacity on the seven held cases is 3,597/3,951 when the old and new inventories are both available. This equals the V32 result. The separate nested inventory achieves 3,130, against 3,483 fixed-cluster and 3,572 perfect-level bins on its measured part and side. It observes 3,905 matched bins, with 3,667 correct part and 3,624 correct side. Unrestricted pairwise raises fixed level correctness from 2,741 to 2,952 bins on that same representation. Candidate and actual targets are short by 641 and 2,105 bins on the full benchmark.

| Preservation requirement | Original-domain capacity | Seven-case augmented capacity |
|---|---:|---:|
| E0 + S1 | 25,243 | 3,508 |
| Archived E0 | 25,115 | 3,350 |
| Official R2/G0 | 25,398 | 3,349 |
| All three simultaneously | Infeasible | Infeasible |

| Pairwise comparison on seven held anatomies | Shared full preservation | Shared lumbar preservation | Anchor within safeguard | New catastrophes |
|---|---:|---:|---:|---:|
| Archived E0 + S1 | 93.19% | 81.07% | 5/7 | 1 |
| Archived E0 | 93.30% | 79.14% | 5/7 | 1 |
| Official R2/G0 | 93.15% | 78.94% | 4/7 | 1 |

Unrestricted pairwise loses 625 previously correct lumbar bins against E0 + S1, including 14 outside common measured support. Its paired macro change versus E0 + S1 has a 95% interval of −33.73 to −0.26 percentage points. The locked safeguarded actor preserves 91.96% full and 76.39% lumbar shared labels versus E0 + S1. Its fallback is confined to the independently trained nested route. Exact E0 + S1 remains the full-benchmark reference.

The measured sequence evaluation supplies 285 natural equal-support comparisons with distinct utility across 28 nested inventories, with 222 having common sequence-path evidence. Ten natural uniform-shift comparisons on eight anatomies have measured sequence evidence, versus four on three anatomies in V32. It favors the higher-joint candidate in seven of ten, compared with six of ten for nested S2. The inner validation set contributes zero usable uniform-shift comparisons. The outer-held subset contributes four correct preferences in six comparisons across four anatomies. A further 188 synthetic local shifts test sensitivity, with correlated repeated tracks. No sequence-derived acceptance policy was fitted.

**The capacity and promotion gates fail.** The expanded inventory retains the verified V32 benchmark capacity. Pairwise learning is feasible and improves its local incumbent in unrestricted evaluation. The nested representation and candidate inventory leave too little room to beat the standing comparator, and the measured absolute evidence remains insufficient to safely replace its maps.

### 5.4 Reading it

- Neither a pose success nor a candidate with higher evaluator utility provides an inference-time anatomical decision.
- Report promotion decisions at the original evaluation scope. Retain Model A V3 A2, archived E0, V30 E0 + S1 and official R2/G0 unless the corresponding gates pass.

### 5.5 Files

[Original-domain capacity](PHASE1_MODEL_B_V33_CAPACITY.csv) · [Actual shared preservation](PHASE1_MODEL_B_V33_PRESERVATION.csv) · [Comparable sequence evidence](PHASE1_MODEL_B_V33_SEQUENCE.csv)

## 6. Reproduction, viewer and release

**Criterion.** Retain original calibrated playback, exact measured vertex indexing and independent actor/evaluator layers. The ZIP must pass CRC and SHA-256 verification.

### 6.1 Method

Pipeline Replay adds paired virtual frames, achieved robot rotation views and the executed nested candidate maps. Original 44-case replay and exact E0 + S1 remain available. The Reference control separately loads evaluator errors.

### 6.2 Setup

```bash
sbatch --job-name=sg-v33-review --chdir="$out" hpg/jobs/stage1_model_b_v33_review.sbatch "$runtime" "$root" "$out" "$out/review-source.tar.gz" verify
```

Open `viewer/index.html` in the offline ZIP. Select **Complementary ultrasound** for pilot images and **V33 · Nested fold 2** for its separately measured candidate maps.

### 6.3 Results

| HiPerGator job | Step | State | Elapsed |
|---|---|---|---|
| 55740510 | One-case direct and guarded rotation preflight | COMPLETED | 00:01:01 |
| 55740972 | Eight-anatomy direct and robot capture | COMPLETED | 00:05:48 |
| 55740973 | Four scratch MA3 routes | COMPLETED | 00:08:13 |
| 55742404, 55744354 | Upstream ranker lookup attempts | FAILED and recovered | 00:01:48, 00:01:13 |
| 55743684 | Asset audit and archived-rule echo comparison | COMPLETED | 00:00:49 |
| 55744775 | Upstream candidate maps and both trained selectors | COMPLETED | 00:15:13 |
| 55744776 | Learned readout, hard data, capacity and sequence evaluation | COMPLETED | 00:06:00 |
| 55745269, 55748113 | Initial verification wrapper and overlay validation | FAILED and recovered | 00:00:23, 00:05:00 |
| 55749654 | Regression and full calibrated Chromium coverage | COMPLETED | 00:03:58 |
| 55750529 | Responsive observation control follow-up | V33 browser checks passed | See Slurm receipt |

The first ranker attempts failed because a utility consumer expected string cluster identifiers while the in-memory fitting counts used integers. Correcting the lookup reused the sealed Model B checkpoint. The first verification wrapper invoked an unavailable test runner after unittest. The second run found a missing measured overlay field in the V33-only payload. These are recorded engineering failures. No held metrics were used to change the experimental protocol.

**Regression and Chromium passed.** All 487 regression tests, 44 archived reconstructions with 37,405 frame slots, seven new nested reconstructions with 83,155 measured vertices, and 96 virtual image pairs on eight pilot anatomies were checked. The rerun verified raw-to-replay coordinate identity and separate evaluator loading. The follow-up moved the observation control into the responsive toolbar and rechecked the seven V33 cases and 96 pairs.

### 6.4 Reading it

- Engineering receipts cover source revisions, deterministic role locks and checkpoint hashes.
- Released supervision and reference overlays are evaluator material. The actor candidate fields and calibrated images are separately identified.

### 6.5 Files

`$out/MODEL_B_V33_INFORMATION_FOUNDATION_REVIEW.zip` and the adjacent `.zip.sha256` receipt.
