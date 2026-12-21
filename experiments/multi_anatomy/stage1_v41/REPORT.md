# CSSALT SonoGym V41 scientific report

The strongest V41 real detector was the historical-width categorical network trained from scratch under the role-specific schedule. It achieved 70.25% perpendicular robot and 66.22% handheld F1 at 1 mm. Compared with the complete V40 scratch model, the paired robot gain was +3.14 percentage points [0.75, 5.60]. The handheld change was −0.07 pp [−1.29, 0.95]. Both V41 stretch and primary targets remain unmet. Under matched categorical optimization, SonoGym initialization did not establish a cross-modality annotation saving. The matched dense FPN comparison found isolated low-dose gains over random initialization and larger gains from UltraBones. Simulation replay preserved simulated surface performance much better than real-only fine-tuning.

The highest-scoring V41 structural result on the full historical 44-anatomy domain was 23,287/28,138 (82.76%), a one-case gain of 15 bins over V34 with zero new damage. Its paired interval touches zero, its legacy actor ancestry precludes independent confirmation, and it remains below the V39 result of 23,320. The primary simulated anatomy milestone is unmet. Replacing vertebral grouping with learned 3D or multi-view partitions caused substantial loss. None of the learned systems qualifies for promotion.

## Table 1. Dataset and evaluation splits

| Track | Fitting | Calibration and evaluation | Qualification |
|---|---|---|---|
| Cavalcanti adaptation | 1, 2, 4 or 7 participants per fit; all scans of each participant stay together | 1 distinct calibration and 1 test participant per fold; 9 outer LOSO folds | 17 checked bundles, 5,874 annotated frames and 5,707 qualified positive-reference frames |
| Primary real protocol groups | Identical fitting subsets by initialization and replay arm | 7 robot perpendicular participants and 6 handheld participants, reported separately | Known research cohort, internal generalization |
| Temporally qualified real frames | Native same-sweep context only, with explicit missing inputs | 5,229 exact native centers; complete 3/5/9-frame context for 5,221/5,214/5,202; 3,518 pose/time-qualified centers | 15 raw streams for 17 labeled bundles |
| Full simulated anatomy | 26–27 fitting anatomies per legacy-matched outer fold | 44 distinct held anatomy results across 5 splits, 28,138 lumbar and 82,788 full bins | Development-exposed fixed domain; 2 mm correspondence |
| Matched detector transfer | Identical full-seven real fold roles for each adapted detector; V4 frozen control | 12 retrospective simulator anatomies across nine real models for surface retention; 3 prespecified real folds for P2 | Separate conditional fixed/native anatomy evaluation |
| Independent candidates | None | 12 metadata-reserved simulated studies remain unopened | Exact ID exclusions verified in audited manifests; patient aliases and acquisition eligibility unresolved |

Training consumes one extra annotated individual for calibration. A one-subject fit therefore uses two annotated people. The 18th catalogued label package remains outside the verified population. [Protocol](coordinator/PROTOCOL.md), [confirmation and missing-source audit](coordinator/confirmation.md).

## Table 2. Published baseline fidelity

| Source | V41 comparison | Qualification |
|---|---|---|
| UltraBones100k | Official published FPN checkpoint with verified state extraction; common physical readout and matched architecture initialization arms | Official architecture and weights. Adapted preprocessing, population and metric. |
| Gafencu et al. | PointNet direct and anonymous tasks, plus hierarchical PointNet alternatives | Adapted architecture and measured CSSALT observations. Original point classifier weights unavailable. |
| Gao et al. | Coronal and transverse two-stack SHN with aligned supervised consistency | Literature-inspired. Posterior TP/SAP/SP targets in place of unavailable lamina landmarks. |
| Cavalcanti et al. | Same closed subject population and calibrated record-based fold joins for all real arms | Dataset adaptation. Bone traces only, without real anatomical part, side or level scoring. |
| Van Assche et al. | Matched compact BCDU-Net. Audited 17 official reconstruction packages with 54,776 archived 800×800 masks | Adapted. All 5,874 annotated frame keys match. The mask-to-native physical mapping and original training memberships are unverified, so supplied masks remain an unscored historical reference. |

No external percentage is used as a measured V41 result. [Citations, precise source revisions and implementation differences](literature/README.md).

## Table 3. Categorical surface detector architecture, common schedule

| Architecture | Parameters | Robot F1 | Handheld F1 | Decision |
|---|---:|---:|---:|---|
| Wide categorical scratch | 46,382 | 67.33% | 67.22% | Retain matched comparison baseline |
| Residual U-Net | 128,514 | 67.70% | 64.38% | Selected independently by all 9 inner validators; worse handheld than matched Wide |
| Two-stack hourglass | 881,796 | 66.66% | 61.26% | No advancement |
| ResNet18-FPN categorical | 11,264,986 | 61.26% | 61.39% | No advancement |

Each architecture received the same 6,144 real exposures in nine outer folds. Separate three-fit architecture selection receipts use inner data only. [Architecture evidence and training complexity](model_a_architectures/README.md).

## Table 4. Source initialization of matched dense FPN and lumbar control

| Source | Robot F1 | Handheld F1 | Training |
|---|---:|---:|---|
| Released UltraBones FPN, frozen | 44.69% | 32.72% | None in V41 |
| Random FPN | 42.68% | 33.17% | 9 real fits |
| ImageNet FPN | 46.04% | 37.96% | 9 real fits |
| UltraBones FPN | 44.35% | 36.94% | 9 real fits |
| SonoGym FPN | 41.19% | 35.23% | 1 simulation pretrain and 9 real fits |
| Compact lumbar BCDU-Net | 60.50% | 52.65% | 9 real fits |

The matched FPN arms receive 1,536 real exposures per fit. At one fitting participant, including a separate calibration participant, UltraBones leads the matched FPN family at 49.63/44.33% robot/handheld. SonoGym reaches 41.78/34.58%, below UltraBones by −7.85 pp [−14.00, −1.60] and −9.75 pp [−11.46, −8.20]. SonoGym exceeds random FPN for one-person handheld and four-person robot, with paired gains +5.29 pp [1.60, 10.27] and +4.23 pp [0.64, 7.90]. These low-dose FPN results use a single prespecified subset per fold. This source benchmark is shorter than the categorical architecture trials. ImageNet and UltraBones improve handheld FPN versus its random initialization by +4.79 pp [1.59, 7.96] and +3.77 pp [1.81, 6.00]. SonoGym does not lead the source comparison; it is below random initialization in robot point estimates and above it on handheld. The BCDU-Net leads this segmentation family but is below the V40 categorical fine-tune on both protocols. [External segmentation fit receipts and statistical tables](external_segmentation/README.md).

## Table 5. Real annotation efficiency, common 6,144-exposure schedule

| Fitting people | Labeled including calibration | Scratch robot / handheld | Simulation-init robot / handheld | Replay robot / handheld |
|---:|---:|---:|---:|---:|
| 1 | 2 | 64.24 / 62.17% | 61.09 / 59.38% | 59.17 / 56.64% |
| 2 | 3 | 66.62 / 63.88% | 64.61 / 61.40% | 62.95 / 59.78% |
| 4 | 5 | 67.76 / 63.83% | 67.05 / 63.61% | 65.71 / 61.92% |
| 7 | 8 | 67.33 / 67.22% | 68.38 / 66.16% | 68.40 / 64.96% |

Four-person scratch clears the exploratory −2 pp margin against full-dose scratch on robot scans, +0.43 pp [−1.18, 2.26]. It declines −3.40 pp [−6.40, −0.46] handheld. The role-specific full-dose schedule produces 70.25/66.22% scratch, 68.10/64.91% pretrained, and 67.93/64.13% replay. Different schedules change the conclusion drawn from nominally similar models. No pretraining arm demonstrates a practical cross-modality annotation saving. Without validation annotations, fixed epoch 8 and .45 admission yielded scratch 56.62/51.39% and pretrained 50.55/47.55%. This sensitivity changes the checkpoint selection and the score cutoff together. [Nested-subset design, curves, role-specific comparisons and fit ledgers](data_efficiency/README.md).

## Table 6. Temporal detector and adapted verification

| Comparison | Robot F1 | Handheld F1 | Valid comparison |
|---|---:|---:|---|
| Center-only | 68.06% | 65.62% | Same architecture and optimization as temporal arms |
| Native 3 frames | 67.96% | 65.54% | Symmetric |
| Native 5 frames | 67.78% | 65.64% | Symmetric |
| Native 9 frames | 67.89% | 65.55% | Symmetric |
| Causal five | 67.88% | 65.67% | Past frames only |
| Pose-aware five | 67.76% | 65.56% | Explicit missing motion fields |
| Repeated center / shuffled | 67.73% / 67.78% | 65.55% / 65.56% | Negative controls |
| Same detector for verifier | 67.67% | 64.36% | Independent nested fitting and calibration |
| Multi-scale adapted verifier | 64.76% | 64.64% | −2.91 pp [−4.54, −1.41] robot, +0.28 [−3.75, 3.85] handheld |
| 10 mm adapted verifier | 50.74% | 50.67% | Below detector |
| Listwise plus NONE | 60.22% | 61.95% | Below detector |

Native timing, causal ordering and pose input did not improve the real endpoint credibly. Verification was trained with strictly separated frozen candidate predictions and did not outperform the matched detector across modalities. No unmarked real ray was recoded as a confirmed negative. [Temporal evidence and controls](temporal_detector/README.md), [verifier evidence and paired precision/recall](adapted_verifier/README.md).

## Table 7. Volumetric anatomical grouping on fixed measured geometry

| Architecture / numbering policy | Lumbar joint | IoU ≥.50 / .75 matched instances | Decision |
|---|---:|---:|---|
| V34 | 23,272/28,138 | 201 / 183 | Historical |
| Compact 3D U-Net | 9,250/28,138 | 169 / 95 | Fragmentation and unresolved numbering |
| Residual 3D U-Net heads | 9,774/28,138 | 165 / 96 | Fragmentation and unresolved numbering |
| Compact 3D U-Net with incumbent fallback | 21,497/28,138 | 169 / 95 anonymous | Below V34 and matched V40 geometric fallback |
| Residual 3D U-Net with incumbent fallback | 21,362/28,138 | 165 / 96 anonymous | Below V34 |
| Residual with validation-calibrated fragment merge | 10,065/28,138 | — / 108 anonymous | Direct result gains 291, but fallback declines to 21,251 |

Positive edges constitute 98.69% of the held qualified graph. Affinity AP above .999 consequently coexists with ~71–73% negative specificity and 120–121 split groups versus 6 for V34. This is a representation/decoding mismatch, not an improvement in global ownership. [3D inputs, heads, fixed/native scores, and fit provenance](volumetric_instances/REPORT.md).

## Table 8. Direct versus measured-Sacrum numbering

| Method | Fixed lumbar joint | Absolute decision |
|---|---:|---|
| V34 | 23,272 | Official research reference |
| Direct PointNet on world XYZ | 19,631 | Drops to 7,832 when translated |
| Direct PointNet on centered XYZ | 20,113 | Translation-stable, below V34 |
| Best nonhierarchical anonymous PointNet | 14,970 | Measured-Sacrum numbering; abstains without anchor |
| PointNet hierarchical XYZ / + confidence / + ultrasound | 13,264 / 13,186 / 13,410 | No gain from additional modalities within this representation |
| Learn direct Sacrum association on V34 groups | 23,272 | No change versus V34 |
| Learn joint boundary/association on V34 groups | 23,272 | No change versus V34 |

The centered direct comparator has fewer catastrophic anatomies but substantially reduces total joint correctness. Absolute learning remains outside the primary pipeline. [PointNet and stress comparisons](pointnet_baselines/README.md), [Sacrum association](sacrum_association/README.md).

## Table 9. Coronal, transverse and combined evidence

| Arm | Fixed lumbar joint | Notes |
|---|---:|---|
| Matched V40 coronal C2R centers | 15,393 | Same B5 decode |
| V41 coronal-only | 14,962 | New heatmap detector |
| V41 transverse-only | 8,264 | Posterior landmarks located from compounded sections |
| Joint supervised | 15,353 | Coronal plus transverse |
| Joint with consistency | 15,893 | +540 bins versus matched nonconsistency, paired CI [−0.72, 5.30] pp |

The consistency variant matched 184/214 anonymous centers and did not establish reliable improvement or approach the V34 fixed endpoint. Native scans and derived aligned sections are distinguished. [Multi-view experiment report](transverse_landmarks/REPORT.md).

## Table 10. End-to-end integration and preservation

| Arm | Fixed joint | Gained / damaged relative to V34 | Decision |
|---|---:|---:|---|
| E0 V34 | 23,272 | 0 / 0 | Keep reference |
| E1 V39 measured overlay | 23,320 | 48 / 0 | Best previous development result |
| E2 V40 global and learned anchor fallback | 20,457 | 734 / 3,549 | Historical control |
| E3 Matched candidate detector transfer | 64.05% best adapted replay vs 65.66% frozen V4 | 91.42% shared V4 correctness retained | Separate retrospective P2 cohort; no promotion |
| E4 Learned real verifier | 64.76 / 64.64% F1 | Real 2D measure | Full 3D comparison deferred after matched robot loss |
| E5 Local utility | 23,287 | 15 / 0 | Conditional historical inputs; development only |
| E6 Best unrestricted 3D joint decoder | 9,774 | See per-anatomy evidence | Do not replace grouping |
| E7 Learned Sacrum association | 23,272 | 0 / 0 | No improvement |
| E8 Direct PointNet | 20,113 | 1,299 / 4,458 | External comparison only |
| E9 Anonymous PointNet | 14,970 | 905 / 9,207 | No advancement |
| E10 Coronal/transverse consistency | 15,893 | 746 / 8,125 | No advancement |
| E11 Global grouping with learned anchor and fallback | 20,700 | 746 / 3,318 | Does not recover reliable numbering |
| E12 Geometry/local and B5 agreement | 23,287 | 15 / 0 | Same single-case local utility gain |
| E13 All-components transfer | Unexecuted | — | No qualified candidate combining adapted detector, verifier, observed structural cache and strict ancestry with matching 44-case fixed support |

B1's archived-correction evaluator finds 1,260 unique potential gains across three historical sources. Even a perfect selection of all those gains, without damage, would only reach 24,532/28,138 (87.18%). This conditional evaluator ceiling uses the reference labels. The outer ancestry audit confirmed that historical semantic/E2 fitting intersects outer anatomy roles even in the cleanest detector fold. B1.4 was not trained from an unsafe feature bank. The small fixed-epoch candidate run was an unstacked diagnostic.

Real fine-tune and replay achieve 59.37% and 98.14% simulated surface F1 at fixed .45 against 98.62% frozen V4 A, on the same 12 anatomies and nine real fold definitions. Replay is within the single-point historical allowance in this measured scope, −0.48 pp [−0.98, −0.17]. It restores separation from the simulated NONE target on frames with qualified marked surfaces. The residual model reaches 37.60% and native-five reaches 64.81%. Retrospective P2 separates anatomical transfer from surface retention. Replay reaches 64.05% fixed joint versus 65.66% frozen V4, with a paired anatomy-macro change of −2.14 pp [−9.48, 3.24] and 91.42% retained shared correctness. Fine-tune reaches 44.45%, residual 32.25%, and native-five 49.66%. [Fixed/native and paired evidence](integration/evidence/), [local correction ancestry and oracle overlap](local_correction/README.md).

## Table 11. Computation and inference cost

Actual execution comprised 701 fitted checkpoints or screened fits, including 63 nested source-detector training fits, one source FPN pretrain and one unstacked volumetric diagnostic. Across 29 allocations, 26 completed successfully and three failed before full scoring and were recovered. Total allocation was 2.862 L4 GPU-hours and 6.171 CPU-core-hours, with a measured concurrency peak of two GPUs and four CPU cores. See the [scheduler allocation receipt](coordinator/resources.json) for GPU/CPU totals and all failed or recovered jobs. CUDA runtime, frame latency and parameter counts appear in the component ledgers. Actual trained checkpoints, selected epochs, manifests and real frame/subject outputs remain in authorized ignored storage. Fold identifiers and aggregate counts in published receipts do not include participant archive keys.

## Scientific interpretation

The evidence supports a research report on supervised transfer, sensitivity to adaptation schedule, and simulation replay as a mechanism for preserving simulation-domain surface accuracy. The strong early low-data prior in favor of SonoGym pretraining did not hold under matched exposure. The main remaining anatomical bottleneck is forming complete instances and associating their sequence with measured Sacrum while preserving existing correct labels. Higher local affinity AP, better isolated landmark scores and direct classification did not transfer to the fixed joint endpoint.

The current evidence leaves simulation anatomy advancement unestablished and provides no independent-confirmation result or real part/side/level validation. Case images and participant-level plots remain internal. Public [illustrations](figures/) distinguish simulated measured points from the reference and actual recovered/damaged bins. Proof of clinical readiness and extrapolation to new patients remain outside these data.

## Unexecuted or non-qualified comparisons

| Item | Reason and executed substitute |
|---|---|
| Larger optional categorical A2.4 | The three trained alternatives did not improve cross-modality generalization. The residual, hourglass and ResNet18-FPN arms provide the capacity comparison. |
| Temporal verifier A4.5 | The native temporal experiments showed no credible gain. All three planned non-temporal learned verifiers were fit and scored. |
| Mixed external-real and SonoGym A5.5 pretraining | The four matched source comparisons were completed at three doses. Joint source pretraining was optional and the measured source differences did not justify a broader mixture search. |
| Original Van Assche frame inference or physical scoring of supplied masks | Original checkpoint and precise raster inverse transform unavailable. The 17 original packages and matched adapted BCDU-Net are audited separately. |
| B1.4 strict stacked learned selector | Inherited semantic J-Long and relationship E2 checkpoints include outer-test anatomy. One actual fixed-epoch candidate-bank fit was evaluated unstacked. |
| Sparse-convolution B2.3 | The runtime uses supported dense 3D convolutions. Three trained point-voxel alternatives are reported with PointNet in the corresponding anonymous task. |
| Original Gao architecture with native lamina annotations and exact semi-supervision | Original implementation/checkpoint and matched lamina labels were unavailable. The coronal, transverse and aligned-consistency variants were actually fitted. |
| Optional Gafencu shape completion | Protocol focuses on measured point identification. Completion is outside the fixed measured-support score. |
| Full 3D reconstruction of the adapted real verifier and E13 end-to-end replacement | The adapted verifier lost paired robot precision/F1, and replacement grouping did not preserve the fixed domain. The available registered structural caches are on historical observations, with a verified stacking ancestry conflict. The retrospective detector-to-P2 and same-geometry E11/E12 measurements cover qualified paths. |
| Independent simulation or real confirmation | The 12 unopened candidates still require identity and screening qualification. An independent labeled real cohort was unavailable; one catalogued Cavalcanti bundle still lacked a valid acquisition. |
