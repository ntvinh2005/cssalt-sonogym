# Phase 1 Model C V35 — Learning to Count Anatomical Events

V35 isolates Model C on the incumbent measured E0 geometry, part and side. A fixed lumbar identity requires measured correspondence within 2 mm and the correct part, side and level. The original benchmark remains 17,592 D28, 2,998 calibration and 7,548 retrospective lumbar bins, for 28,138 total, and 82,788 fixed full bins. Four robotic acquisition routes and the direct-pose routes below have their own measured denominators. All original cases are development-exposed. Clinical validation is **NOT_ESTABLISHED**. Phase 1 remains open.

**V35 trained and verified both requested Model C heads and did not advance the actual anatomical map.** The supervised dataset grows to 2,960 qualified images and 42 physical gaps across 12 fitting anatomies. The anonymous event oracle improves correct ordinal frames from 16/89 to 65/89 on the sealed V34 robot sequences, and observed relative edges raise that to 69/89. Actual C4 counts zero of three complete validation routes. None of the held routes contains a complete observed sequence. No actual C4 repair changes an incumbent vertex, and fixed joint gain and damage are both zero.

## 1. Reproduce V34 and test the observed-event oracle ladder

**Criterion.** Separate physical gap association, observed relative adjacency, and the link to the retained measured instances.

### 1.1 Method

The track audit gives a reference track identity only to qualified GAP observations. A predicted GAP on qualified Sacrum or Bone is a false frame. A track with no qualified gap and only adjudicated observations is spurious. A track containing unknown evidence and no qualified gap remains unadjudicated. The original metric let ordinal-bearing Bone observations contribute a gap identity.

O1 supplies qualified event classes on the sealed robot observations. O2 builds anonymous track memberships and strips the reference ordinals before decoding. O3 additionally supplies observed adjacency when there is a qualified intermediate Bone observation. O4 tests three associations on matched measured support and then checks paired measured surfaces with coherent part and side. The latter requires observed evidence on both sides of a gap and two witnesses per accepted group. The owner oracle is bounded to the available measured matches.

### 1.2 Setup

The input was the eight sealed V34 executed robot sequences and the three sealed V34 C3-Spatial prediction sequences. The benchmark uses the exact V30 E0 + S1 and V34 anchored candidate receipts. The original reproduction used HiPerGator job 55788185 and the added surface-owner audit used 55789869. The evaluator is `workflows/multi_anatomy/stage1_model_c_v35_evaluate.py`.

### 1.3 Results

| Qualification and counter | Correct ordinal frames | Assigned ordinal frames | Exact / eligible | Exact / attempted | Complete or incomplete with all qualified gap frames correct |
|---|---:|---:|---:|---:|---:|
| O1 V34 sequential | 40/89 | 62/89 | 0/2 | 0/8 | 0 |
| O1 V34 spatial | 16/89 | 29/89 | 0/2 | 0/8 | 0 |
| O2 anonymous event groups | 65/89 | 65/89 | 1/2 | 1/8 | 3 |
| O3 observed relative evidence | 69/89 | 69/89 | 1/2 | 1/8 | 5 |

The original track scoring records nine duplicate tracks, two merged tracks and two spurious tracks on the three C3-Spatial sequences. The corrected track identity rule gives **four duplicates, zero merged tracks and five spurious tracks**. The 14 contradicted GAP frames, six missed physical events and five unadjudicated tracks are unchanged.

| O4 observed-event association | Matched frames | Supported instance links | Lumbar bins gained / damaged |
|---|---:|---:|---:|
| V34 measured association | 193 | 0 | 0/0 |
| Single-owner measured geometric windows | 193 | 0 | 0/0 |
| Qualified evaluator owner on the same single-owner matches | 154 | 0 | 0/0 |
| Paired measured surfaces with O3 ordinal evidence | 521 | 38 | 97/0 |
| Paired surfaces with evaluator owner verification | 521 | 21 | 89/0 |

The paired measured-surface result affects two cases, with +8 on s0358 and +89 on s1374. The owner-verification arm also reaches +89 on s1374. It removes the s0358 changes under its stricter 80% owner-agreement criterion, giving the two policies distinct eligible match sets. Both still use oracle event classes, groups and relations. The 97 corrected bins are a measured-support diagnostic, separate from actual C4 outputs.

### 1.4 Reading

Removing duplicate and merged identities explains +49 correct ordinal frames over the original spatial counter. Qualified observed relationships add four more. The surviving ordinal errors include missing anatomical evidence and unreliable anchoring. The first-stage ledger has 16 event slots that reach the association bottleneck, nine with unadjudicated echo visibility, six with failed classification, four duplicate-gap splits, two missing sacral anchors, two ownership qualification failures and one geometric coverage failure. Unknown annotation and unestablished visibility remain distinct from acquisition outside the qualified geometric range.

### 1.5 Files

[Oracles](PHASE1_MODEL_C_V35_OBSERVED_EVENT_ORACLES.csv) · [V34 track audit](PHASE1_MODEL_C_V35_V34_TRACK_AUDIT.csv) · [First failure by anatomy and event](PHASE1_MODEL_C_V35_V34_FAILURE_LEDGER.csv) · [Measured-instance association](PHASE1_MODEL_C_V35_INSTANCE_ASSOCIATION_ORACLES.csv)

## 2. Build a physical anatomical event dataset

**Criterion.** Obtain qualified visible events across at least 12 fitting anatomies, preserve predictable evaluation roles, and measure independently sampled physical support.

### 2.1 Method

The capture first seals B-mode pixels, calibrated image transforms, physical positions, pass indices and validity. Fitting-only targeting uses qualified V15.4 posterior margin proxies as pose suggestions. Sweep centers and evaluation poses use public contact geometry, including forward and reverse travel with lateral offsets. Earlier V15.4 longitudinal labels were used as geometric and margin evidence, and a transverse GAP additionally requires recorded B-mode signal and two visible margins with suitable depth separation. A chord crossing alone cannot qualify a frame. Native first-visible surfaces within 1.5 mm support the B-mode qualification check. The Model A detector comparison has its own lineage and is outside C4 inputs and targets. Ambiguous and unknown labels are masked. SACRUM and vertebral Bone regions are distinct from physical GAP identities.

### 2.2 Setup

The seed and split are frozen in [protocol.json](../../experiments/multi_anatomy/stage1_model_c_v35/protocol.json). The assignments are 12 fitting, eight validation and eight held D28 anatomies. Model C uses B-mode pixels and relative pose features. Model A and Model B do not supply C4 features. Fitting has no historical-cohort cases. The exact E0 and V34 maps are inherited downstream comparators with development exposure. Frozen C1 is evaluated only on its eligible held lineage. Public capture plans, input seals and dataset dependencies are preserved in the offline bundle.

The two-anatomy preflight used 55787860 for rendering and 55788184 for label qualification. The locked full capture used 55788704 and qualification used 55788705. The preflight image panel includes qualified gaps, reobservations, ambiguous/rejected frames and Model A agreement. Executed robot acquisition and direct-pose simulator rendering are separate arms. The original longitudinal raster remains the frozen reconstruction source.

### 2.3 Results

The preflight rendered 702 valid frames on two anatomies. It qualified 520 images, with 80 GAP images over eight physical gaps. The fitting annotation panel was reviewed before expanding the locked acquisition.

| Role and acquisition | Assigned / measured sequences | Valid frames / requests | Qualified images | GAP images / physical gaps | Complete eligible sequences |
|---|---:|---:|---:|---:|---:|
| Fitting direct-pose | 12/12 | 4,206/4,206 | 2,960 | 421/42 | 4/12 |
| Validation direct-pose | 8/8 | 1,504/1,504 | 1,236 | 150/25 | 2/8 |
| Held direct-pose | 8/7 | 1,316/1,316 | 986 | 68/18 | 0/8 |
| Validation executed | 2/2 | 184/210 | 148 | 26/7 | 1/2 |
| Held executed | 2/2 | 128/210 | 109 | 9/2 | 0/2 |

The fitting set contains 1,305 qualified Sacrum, 421 GAP and 1,234 Bone images. These cover 107 observed anatomical event regions: 11 sacral, 42 gap and 54 vertebral Bone regions. Twenty-four gaps have at least eight qualified observations and extend across a registered pose diameter of at least 4 mm or orientation difference of at least 6°. Ten fitting anatomies contribute qualified GAPs. Across the fitting set, there are 2,845 distinct same-gap observation pairs (1,093 beyond 8 mm), 6,452 different-gap observation pairs, 3,758 verified adjacent-gap observation pairs, and 105 distinct unordered physical pair identities including 40 same-gap events and 31 distinct adjacent-event pairs. The full dataset retains the 497 ambiguous and 749 unknown fitting frames outside supervised class targets.

All 27 scheduled direct-pose acquisitions and all four executed sweep attempts produced registered data. The assigned held anatomy s0010 had no complete prepared route in the locked archive and remains an attempted missing sequence. The only complete validation anatomies are s0519 and s1029. s0519 contributes one complete sequence per acquisition type. No assigned held anatomy has a qualified complete sweep.

### 2.4 Reading

The frame and pair totals measure available supervision. Anatomy and anonymous physical event counts describe its diversity. Complete eligibility requires a qualified Sacrum and all five observed physical gaps before predictions are viewed. Failed captures and incomplete sweeps remain attempted.

### 2.5 Files

[Acquisition and observation coverage](PHASE1_MODEL_C_V35_ACQUISITION.csv) · [Physical event inventory](PHASE1_MODEL_C_V35_EVENTS.csv) · [Pair inventory](PHASE1_MODEL_C_V35_PAIR_INVENTORY.csv) · Offline `review/annotation_panel.png` and `release_receipts/capture_plan.json`

## 3. Learn physical gap association and relative relationships

**Criterion.** Test classification, symmetric association and relative supervision independently on excluded anatomy and identical observation support.

### 3.1 Method

SLIDE motivates event classification followed by counting. The three-class and track methods here are SLIDE-inspired. Only the public paper details were available for this comparison. Structured enumeration and the lumbar sonoanatomy evidence motivate the sacral anchor and event qualification. The cited clinical endpoints cover different datasets and tasks. [SLIDE](https://link.springer.com/article/10.1007/s11548-017-1575-8) · [Loggia et al.](https://pubmed.ncbi.nlm.nih.gov/41701612/) · [Karmakar et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3474051/)

The matched arms use single images, the same four spatially selected contextual images without or with numerical relative pose, learned geometry only, C4 image-only association, C4 image-and-pose association, and C4 association with a directed relationship head. Context is selected within 24 mm without relying on frame index. Associations within 85 mm can span nonconsecutive frames and multiple passes. The pair heads receive calibrated relative displacement and orientation where applicable, use a symmetric link score and exchange the two directed relationship channels on endpoint swap. Supervised relative targets are same, verified cranial or caudal adjacency, and nonadjacent. Unknown adjacency is masked. No head targets absolute levels or left/right labels.

Train for 750 optimizer updates per arm, with batch size 24, AdamW and fixed weights 1, 1 and 0.75 for classification, association and directed relations. Sampling first balances anatomical subjects and event targets, then samples registered frames or pair observations. Pair negatives include adjacent gaps and positives include difficult same-gap links beyond 8 mm. The shuffled control perturbs image alignment to evaluate robustness. C1 is a binary L5–S1 reference rather than a three-class or full-count method.

### 3.2 Setup

HiPerGator job 55788706 used checkpoint-independent fitting on the locked Model C split. Every checkpoint and per-sequence prediction carries a SHA-256 receipt. The C4 validation and held arrays are generated without access to their event targets. The classifier confusion uses argmax on the adjudicated subset. The structured actor uses its predeclared 0.50 class and link thresholds, 0.55 directed adjacency threshold and registered coverage safeguards.

### 3.3 Results

**Both paired heads trained and produced independently evaluated outputs.** Ten fitting anatomies provide same, observed adjacent and nonadjacent supervision. C4-Relative samples 2,874 distinct class centers over 18,000 class draws, and 9,000 same-gap, 3,341 cranial adjacent, 3,342 caudal adjacent and 2,317 nonadjacent pair draws across 105 physical pair identities. Association loss decreases from 0.696 to 0.077 and relative loss from 1.369 to 0.105. Sampled gradient norms are positive at updates 1, 100, 250 and 750. Checkpoint SHA-256 is `9cada10c3449edb5328d273a3cabc24f1fa0b4055a338572a099813ca20ffcd0`. Median C4-Relative forward prediction time is 34 ms per acquired sequence on the L4, including the native and shuffle receipts. This excludes acquisition, labeling and 3D scoring.

| Method | Validation direct balanced accuracy | Held direct balanced accuracy | Held direct GAP precision | Held direct GAP recall |
|---|---:|---:|---:|---:|
| C3-SLIDE | 68.47% | 68.45% | 39/187 | 39/68 |
| C3-Context | 64.43% | 64.62% | 49/275 | 49/68 |
| C3-Spatial | 66.43% | 63.53% | 49/292 | 49/68 |
| Geometry | 33.37% | 34.85% | 0/1 | 0/68 |
| C4-Image | 68.87% | 71.96% | 51/266 | 51/68 |
| C4-Association | 66.97% | 65.56% | 48/278 | 48/68 |
| C4-Relative | 68.21% | 70.33% | 47/252 | 47/68 |
| C4-Relative-shuffled | 26.33% | 18.64% | 13/289 | 13/68 |

C3-Spatial with the same contextual images gains 2.00 percentage points of balanced accuracy over C3-Context on direct-pose validation and loses 1.09 points on held. C4-Image has the best held direct-pose balanced accuracy of the tested arms (71.96%). C4-Relative has held direct-pose Sacrum precision/recall 451/477 and 451/510, and Bone precision/recall 218/257 and 218/408. Its GAP precision is 18.65% and recall 69.12%. On the two held executed sweeps it reaches 83.18% balanced accuracy and 7/12 GAP precision with 7/9 recall, with nine qualified GAP frames on that support. No observed arm reaches the 85% balanced-accuracy target with at least 80% GAP recall on either held acquisition type.

For the raw held direct-pose pair predictions, C4-Relative identifies 100/131 positive pairs and has precision 100/159 (62.89%). C4-Association has 97/126 precision and 97/131 recall. The matched learned geometry-only association has 107/132 precision and 107/131 recall. On the two held executed sweeps C4-Relative labels all 18 positive pairs as same and accepts 11 false links. The structured consistency rule removes these false links on qualified events. Relative relationship accuracy for C4-Relative and the learned geometry-only control is 1,167/2,110 versus 1,094/2,110 on direct validation, 231/410 versus 288/410 on held direct, and 32/36 versus 22/36 on the two held sweeps. The executed held comparison is driven by two physical observed gaps on one anatomy.

On the matched validation direct observations, C1 detects 1/42 qualified L5–S1 frames with 16 adjudicated false positives. C4-Relative assigns the correct first ordinal to 2/42 with eight adjudicated false positive first ordinals. On held direct, C1 detects 1/17 with 37 adjudicated false positives and C4 counts 0/17 with one false positive first ordinal. The held robot sweeps supply zero qualified L5–S1 positive frames, so they cannot estimate C1 or C4 first-gap recall. These shipped C1 checkpoints were trained for longitudinal margin detections. The transverse result is a transfer check, and C1 alone has no full-count output.

[Raw association](PHASE1_MODEL_C_V35_RAW_ASSOCIATION.csv) · [Matched first-gap reference](PHASE1_MODEL_C_V35_MATCHED_LANDMARK_REFERENCE.csv)

### 3.4 Reading

Frame discrimination, physical association, and directional relationships test different failure mechanisms. The matched context-only arm isolates numerical pose from access to neighboring images. Association precision and recall come from decoded track membership on identical qualified or shared predicted detections. Pair counts include correlated observations of the same physical event. Validation and held results are reported separately from fitting.

### 3.5 Files

[Classification by anatomy](PHASE1_MODEL_C_V35_CLASSIFICATION_PER_ANATOMY.csv) · [Classification totals](PHASE1_MODEL_C_V35_CLASSIFICATION_SUMMARY.csv) · [Checkpoint and loss receipts](PHASE1_MODEL_C_V35_CHECKPOINTS.csv) · [C1 landmark reference](PHASE1_MODEL_C_V35_C1_REFERENCE.csv) · Offline `models/<arm>/loss.csv` and `models/<arm>/predictions/`

## 4. Count physical events and test held perturbations

**Criterion.** Avoid fragment duplicates and false counted tracks, recover observed ordinal identities when justified, and abstain when absolute support is missing.

### 4.1 Method and setup

The fixed V34 counter and geometric 3D comparator are evaluated on the same event detections as the learned association controls. The graph merges two groups only if every cross-group link supports the merge and respects the physical extent bound. Above the sacrum, registered track order, sampled coverage and observed intermediate Bone support constrain adjacent counts. The C4-Relative arm also requires the directed learned probability for adjacency. Unsupported links retain increasing ordinal hypotheses with skipped increments. The counter does not create tracks for unobserved events or emit absolute numbering without an observed anchor and supported path. More than five detected tracks cannot be forced into five known identities. The five-ordinal vocabulary is for this benchmark and does not model transitional variants.

HiPerGator job 55789870 scores each arm on own detections and, where applicable, common predicted and qualified labels. The perturbation score restricts the same observations and learned outputs to forward, reverse, low-density and missing-middle subsets, alongside the full set with repeated passes. The reverse subset checks order dependence of the decoder on the same support. The physically executed reverse pass also appears in the main observation bank.

### 4.2 Results

| Held direct, identical qualified GAP observations | Same-gap precision | Same-gap recall | Adjacent gaps kept separate | Correct ordinal frames | Duplicates / merges |
|---|---:|---:|---:|---:|---:|
| V34-spatial | 72/74 | 72/131 | 147/149 | 17/68 | 13/1 |
| 3D-distance | 84/90 | 84/131 | 143/149 | 19/68 | 10/2 |
| Geometry | 98/107 | 98/131 | 140/149 | 7/68 | 6/2 |
| C4-Image | 53/66 | 53/131 | 136/149 | 9/68 | 17/4 |
| C4-Association | 87/89 | 87/131 | 147/149 | 20/68 | 7/1 |
| C4-Relative | 85/94 | 85/131 | 140/149 | 7/68 | 8/2 |

On qualified held executed events, C4-Relative and learned geometry both separate all 18 adjacent pairs and associate all 18 positives with zero duplicate or merged tracks. Both abstain on every qualified ordinal because neither sweep has a qualified observed L5–S1 gap and a usable anchor-to-gap chain. On qualified direct validation, C4-Relative yields 41/150 correct ordinal frames, compared with 54/150 for V34 spatial and 55/150 for the 3D-distance control. On qualified direct held, C4-Association yields 20/68 correct ordinal frames and C4-Relative yields 7/68. The observed directional labels are insufficient to justify the current learned counting policy.

| C4-Relative actual events | Correct / assigned / qualified GAP ordinals | Exact / eligible | Exact / attempted | Duplicates | Merged | Spurious | Unadjudicated tracks | Missed physical gaps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation direct | 2/6/150 | 0/2 | 0/8 | 12 | 2 | 24 | 17 | 7 |
| Validation executed | 0/0/26 | 0/1 | 0/2 | 0 | 0 | 2 | 6 | 2 |
| Held direct | 0/0/68 | 0/0 | 0/8 | 7 | 1 | 29 | 15 | 6 |
| Held executed | 0/0/9 | 0/0 | 0/2 | 0 | 0 | 1 | 2 | 0 |

With actual detections, the direct held classifier marks 46 true GAP and 191 contradicted GAP frames at the actor threshold, with additional unadjudicated observations kept separate. Learned track evidence preserves 52/131 same-gap positive pairs there and wrongly joins two different-gap pairs. No complete or incomplete sequence has all its qualified GAP frames correctly counted under actual C4-Relative predictions. All altered forward, reverse, missing-middle and low-density C4-Relative routes have zero exact counts. On validation direct routes the combined repeated-pass view produces 2/150 correct ordinal frames, while its forward and reverse restrictions each give 0/51. This demonstrates that changing traversal alone leaves the main event and anchoring errors unresolved. The held exact eligible denominator is zero and therefore gives no complete-sequence accuracy estimate. All ten assigned held sequence attempts are included in the route-count denominators.

### 4.3 Files

[Counting and track metrics by anatomy](PHASE1_MODEL_C_V35_COUNTING_PER_ANATOMY.csv) · [Counting summaries](PHASE1_MODEL_C_V35_COUNTING_SUMMARY.csv) · [Direction and missing-frame tests](PHASE1_MODEL_C_V35_DIRECTION_REPEATS_AND_GAPS.csv)

## 5. Connect the counted events to the measured 3D map

**Criterion.** Produce measured and preservation-compatible actual fixed-domain joint gains with frozen reconstruction, semantic and side assignments.

### 5.1 Method and setup

The actor reconstructs acoustic peaks directly from B-mode, registers them with the calibrated pose, and relates eligible returns within 2 mm to confidence-screened incumbent instance support. A counted transition can propose paired support from an observed Sacrum or Bone caudally and compatible measured Bone instances cranially. A coherent fully numbered shift requires coverage of the affected chain, a common offset and at least three observed transitions. Other research changes are local or fill unresolved groups. The safeguarded arm requires corroboration for changes to resolved labels. Measured xyz, vertex identity, membership, parts, side and anchor remain frozen. Each actual map is sealed before scoring. Neither the exact E0 + S1 nor the V34 alternative is reconstructed from new geometry.

### 5.2 Results

**No trained Model C actor improved fixed joint identity.** Every unrestricted and safeguarded map retains the exact measured level assignments of the V34 incumbent. The archived E0 + S1 and V34 maps are byte-identical on these D28 cases.

| Measured acquisition pilot | Anatomies | Fixed level | Fixed lumbar joint | Fixed full joint | Lumbar gains / damage | Lumbar / full preservation |
|---|---:|---:|---:|---:|---:|---:|
| Validation direct | 8 | 4,601/4,776 | 4,386/4,776 | 14,538/15,284 | 0/0 | 100%/100% |
| Held direct | 7 | 3,119/4,121 | 2,852/4,121 | 11,371/12,887 | 0/0 | 100%/100% |
| Validation executed | 2 | 1,413/1,461 | 1,406/1,461 | 4,008/4,134 | 0/0 | 100%/100% |
| Held executed | 2 | 911/1,318 | 785/1,318 | 3,572/4,176 | 0/0 | 100%/100% |

Counting the missing s0010 route with its unchanged archived incumbent gives 3,532/4,821 lumbar and 13,163/14,727 full bins across all eight assigned direct-pose held anatomies. The four executed scans overlap the direct cohort and are reported separately. Across all scored maps, zero claims meet the measured instance-link requirement, zero vertices change, no additional catastrophic outcome occurs, and every incumbent anchor is retained. The 44-case V34 incumbent remains 23,272/28,138 (82.71%). The independent V30 research comparator remains 23,220/28,138 (82.52%). The pilot contributes zero new bins to those fixed-domain results.

### 5.3 Advancement

The experimental dataset and both learning objectives are feasible. V35 does not pass the Model C counting or downstream advancement gates. Sparse complete observed coverage, low GAP precision, fragmented and merged tracks, and unreliable learned adjacency prevent the actual actor from supplying sufficient absolute instance evidence. On physically qualified events the geometry-only controls are stronger on several held measures. The positive O4 surface result identifies usable 3D repair evidence when event identity is reliable. V35 does not establish how often that evidence can be supplied automatically.

Promotion is **NO GO**. The Model A V3 A2, archived E0, V30 E0 + S1, V34 anchored research incumbent and official R2/G0 roles remain in place. The official route was not rerun because the V35 measured actor changes no comparator map. No Model B checkpoint was trained, and the work ends with this campaign.

### 5.4 Files

[Actual measured maps by anatomy](PHASE1_MODEL_C_V35_MAP_ACCURACY_PER_ANATOMY.csv) · [Joint accuracy and preservation](PHASE1_MODEL_C_V35_MAP_ACCURACY_SUMMARY.csv) · Offline `results/actor/` and `results/actor_seal.json`

## 6. Reproduce and review

**Criterion.** Preserve the sources, method lock, archive receipts, job timings, regression results and a usable offline review.

### 6.1 Job and verification results

| HiPerGator job | Stage | Allocation | Elapsed |
|---|---|---|---:|
| 55787860 | Fitting render preflight | 4 CPU, 1 L4 | 00:01:06 |
| 55788184 | Preflight qualification | 4 CPU, 1 L4 | 00:00:19 |
| 55788185 | V34 reproduction and initial oracle ladder | 4 CPU | 00:00:16 |
| 55788704 | Direct-pose and executed acquisition | 4 CPU, 1 L4 | 00:11:03 |
| 55788705 | Full observation qualification | 4 CPU, 1 L4 | 00:00:59 |
| 55788706 | Seven trained arms and sealed predictions | 4 CPU, 1 L4 | 00:01:04 |
| 55789869 | Locked measured-surface oracle | 4 CPU | 00:00:16 |
| 55789870 | Locked predictions, counts and reference scoring | 4 CPU | 00:00:40 |
| 55789871 | Regression, Pipeline Replay export and Chromium | 4 CPU | 00:01:50 |

All listed stages exit 0. Queued IDs 55788707, 55789061, 55789062 and 55789484 were canceled before allocation when the scoring plan was finalized. The replacement preprocessing and scoring jobs unpacked the pinned source archive in their own compute-node temporary directory. The initial Slurm warning about the login-node working directory did not affect execution.

Regression passes 497 tests, including the independent symmetric-link, directional equivariance, count abstention and atomic chain-repair tests. Fusion verification checks all 44 exact measured final clouds, reverse scrubbing and 37,405 historical Replay frame slots. Headless Chromium verifies the V35 calibration-aligned frame scrub, both acquisition types, measured 3D map loading, separate on-demand evaluator files and the 390 px mobile layout with zero script errors. The offline browser receipts and screenshots are in `verification/`. [Job accounting CSV](PHASE1_MODEL_C_V35_JOBS.csv)

### 6.2 Offline artifact

`/orange/lampotan/shared/vinhnguyen1/sonogym-v35/MODEL_C_V35_LEARNED_ANATOMICAL_EVENT_COUNTING_REVIEW.zip`

Extract and open `viewer/index.html`. Select **V35 event tracks** to inspect registered ultrasound, relative pose, predicted events, link evidence and absolute hypotheses. **Open measured anatomical map** opens the sealed repair route. The evaluator toggles load separately. The offline archive contains receipts, checkpoint files and SHA-256 manifest. The archive digest is published in a sibling `.zip.sha256` file.

The approved job paths use `hpg/jobs/stage1_model_c_v35.sbatch` for the `data`, `train`, `evaluate` and `score` modules and `hpg/jobs/stage1_model_c_v35_review.sbatch` for the verification and package. The capture uses the guarded V34 job with the V35 capture manifest. Source tarball SHA-256, configuration, role and artifact hashes are recorded in the execution logs and manifests. Four cores and one L4 were requested for each scheduled GPU stage, with one active V35 allocation at a time.
