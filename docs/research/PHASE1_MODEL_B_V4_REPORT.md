# Model B V4 anatomy-guided localization

V4 uses existing ultrasound points to test a shared orientation, geometric laterality, broad sacral-cortex recognition and consecutive vertebral counting. Clinical validation remains NOT_ESTABLISHED.

## Result

**V4-S did not improve over B1 on strict 5 mm localization (0/12 versus 2/12).** SP-guided laterality did not outperform the frozen side head under the anatomy-macro metric. The broad cortex detector passed the sacral recognition criteria on 0/3 retrospective sessions. The consecutive L5/L4 sequence remained unresolved, so the absolute-level replacement and the complete hybrid arms were held at the frozen evidence gate.

## 1. V4.0 observability and orientation — which evidence was actually acquired?

**Criterion.** Verify all ten archived rasters and their nested Model A lineage. Distinguish an existing CT label, intersection with a recorded image, a qualified echo, and a corresponding measured vertex. The actor uses a common simulator setup orientation without reading patient-specific CT transforms.

### 1.1 Method

- The cohort contains s0010, s0878, s0461, s1361, s0058 and s1391 on the historical fitting side, s1365 for calibration, and the s1336 and both s1082 rasters for retrospective evaluation. Keep nested Model A and all Model B weights frozen.
- The raster uses a fixed conversion to RAS-aligned native scene axes. The scene configuration uses a single y-x-z rotation `[-90, -90, 0]` degrees and a translation-only robot placement. This establishes right as robot-base +Y, cranial as −X, posterior as +Z. Audit all archived registered rotations and RAS voxel axes offline against the same scene convention. No case-specific rotation or translation enters the actor. A probe pose alone cannot establish patient laterality in a different setup.
- Processed-volume label 25 is sacrum and 26 is S1. Keep both labels separate. Intersections come from recorded native plane label counts. R1 and R2 identify geometry and qualified echoes. Count only coincident frame/column and within three depth rows of R2 when matching measured Model A vertices. Report label presence, sampled width and longitudinal extent, frame and lane counts, and mixed S1/L5 views. None of these quantities establishes a reviewed anatomical transition.
- Audit conventional L1–L5 mask coverage. The available label numbering does not independently exclude transitional variants or establish whole-spine numbering. No new S1 cortical landmark is defined.
- Reference v1.0 SHA-256 `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. Apply REF-02/03/06, OBS-01/03/05/06, INFO-01/04/05 and MET-01/04/06.

### 1.2 Setup

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$root-runtime"
v1="$root/artifacts/stage1-3d-landmark-detection-20261204"
v2="$root/artifacts/stage1-model-b-v2-20261204"
prior="$root/artifacts/stage1-scaled-bone-surface-20261204"
out="$root/artifacts/stage1-model-b-v4-20261204"
cd "$out/checkout"
sbatch --cpus-per-task=2 --mem=7G --time=00:09:00 --output="$out/audit-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v4_audit "$v1" "$v2" "$prior" "$out"
```

V2-C SHA-256 is `bef32cf1c3c1bcc8ecfd03f012efaf1a8436b1ed4266caaf2d8a4b43c905b47b`. The main evidence is the nested Model A cloud sealed in the V1 run. R5 cohort metrics are background results and are not used as matched V4 performance.

### 1.3 Results

| Session | Sacrum plane frames | R1 frames | R2 frames / lanes | Fused sacral vertices | R2 S1/L5 co-occurrence frames | Supported SP L4+L5 | Reviewed supported TP/SAP pairs with both sides |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0010 | 525/915 | 452 | 451 / 14 | 2950 | 182 | 2/2 | 4/4 |
| s0058 | 490/889 | 477 | 463 / 15 | 2217 | 68 | 2/2 | 0/4 |
| s0461 | 457/905 | 364 | 363 / 13 | 3242 | 176 | 1/2 | 1/4 |
| s0878 | 477/882 | 448 | 443 / 15 | 4301 | 151 | 2/2 | 3/4 |
| s1082 | 211/338 | 186 | 184 / 7 | 921 | 45 | 0/2 | 0/4 |
| s1082_recovery | 411/685 | 342 | 340 / 14 | 2094 | 223 | 2/2 | 0/4 |
| s1336 | 559/829 | 461 | 457 / 13 | 2943 | 293 | 2/2 | 3/4 |
| s1361 | 581/910 | 530 | 521 / 15 | 3397 | 268 | 2/2 | 0/4 |
| s1365 | 394/648 | 343 | 343 / 11 | 1779 | 208 | 2/2 | 0/4 |
| s1391 | 322/542 | 259 | 258 / 11 | 2032 | 120 | 2/2 | 0/4 |

**Verdict.** The setup orientation was confirmed on all ten recordings. All ten contained qualified sacral echoes and reconstructed sacral vertices. Observed bone and co-occurring echoes establish available information, not automatic recognition of the sacrum-to-L5 boundary.

### 1.4 Reading it

- The matched echo counts establish visible sacral cortex. The label-25 extent may be truncated and does not establish complete sacral reconstruction.
- S1/L5 echoes can occur in the same recorded view. A heading change at a true transition requires recognizable evidence rather than sorted points or a label-derived position.
- Setup orientation is specific to this experimental pose. Removing it makes signed laterality unresolved.

### 1.5 Files

`observability.json`, `observability.csv`, `review/sacral_echo_review.png`.

## 2. V4.1–V4.3 anatomy — laterality, broad sacral recognition and anonymous vertebral proposals

**Criterion.** Compare the learned side head, geometry midpoint, SP-guided midline and reviewed-SP Oracle on matched reviewed points. Require both a recognized caudal cortex and a validated consecutive sequence before discussing replacing the absolute-level head.

### 2.1 Method

- Use V2-C's part posteriors with no learned level or side requirement for generic geometry. Propose observed part regions using threshold 0.65, 8 mm suppression and support from at least three frames. Points outside reviewed caps do not become evaluation negatives.
- For SP peaks combine SP probability with relative posterior prominence. Restrict seeds to the central 32% of measured section width per side and require at least three frames and two lanes within 5 mm. Enforce 14 mm axial separation. This is a proposal suppression radius rather than a vertebral spacing prior.
- Compare against a robust line through the midpoints between measured lateral deciles of 6 mm sections, where width is at least 24 mm and at least three lanes contribute. For both fits choose the most supported pair-defined line using 5 mm lateral residual and at least 15 mm spacing between inliers. Refit the lateral and posterior coordinates on the inliers. Use a minimum uncertainty of 1.5 mm with a two-peak surcharge of 2 mm. Return UNKNOWN outside the observed line's interval expanded by 4 mm. A near-midline prediction denotes a spatial band, not an SP label.
- Project measured vertices onto the line and evaluate signed anatomical-right distance. Soft side weights use the logistic cumulative probability with a band of the calibrated margin plus line uncertainty. Set invalid-frame side weights to uniform while abstaining from sided assignment. Select among 3, 5 and 7 mm margins on s1365. Balanced accuracy counts unknowns as misses and excludes classes absent from the labelled denominator. Report the unknown count separately.
- The sacral geometry test selects contiguous broad sections in the caudal fraction of the observed footprint, each with four or more lanes. Section width must reach 0.75 times a robust broad-width estimate. Retain the largest connected measured component in the first qualifying run of at least three sections. There is no Home-coordinate threshold.
- Calibration requires sacral precision of 0.85, recall 0.25 and at least half the candidate vertices with qualified echo labels. Before enabling count, require observed narrowing at the cranial boundary, no gap in the measured profile between anchor and the second candidate, and three SP hypotheses to check the consistency of the first measured interval against later intervals. Calibration additionally requires strict L5_SP and L4_SP matches for the first two. The actor retains anonymous hypotheses and alternative labels if the absolute sequence cannot be verified.
- Evaluate measured SP hypotheses against reviewed caps and, separately, same-ray level majorities within the neighborhood. A level-majority match alone cannot identify a spinous process. Report the measured S1 cranial envelope as an evaluator-only boundary intervention, with no new S1 point definition. The jointly correct side and level Oracle bound uses the existing strict cortical candidates.

### 2.2 Setup

```bash
sbatch --cpus-per-task=2 --mem=6G --time=00:07:00 --output="$out/calibrate-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v4 calibrate "$v1" "$v2" "$prior" "$out"
sbatch --dependency=afterok:54242108 --output="$out/evaluate-%j.log" \
  hpg/jobs/stage1_landmark_v4.sbatch "$runtime" "$v1" "$v2" "$prior" "$out"
```

The recorded dependency is the s1365 calibration job. For a repeat, substitute the new calibration job ID. All retrospective loop inputs are sealed before loading evaluator annotations.

### 2.3 Results

| Evaluation session | Learned balanced accuracy | Geometry midpoint | SP-guided | Oracle from reviewed SP | SP assigned / labelled |
|---|---:|---:|---:|---:|---:|
| s1082 | 8.4% | 0.0% | 0.0% | 1.2% | 0/83 |
| s1082_recovery | 46.7% | 56.9% | 0.0% | 45.9% | 0/194 |
| s1336 | 71.3% | 95.8% | 49.0% | 67.0% | 135/282 |
| Anatomy macro (s1082 sessions pooled) | 58.6% | 64.0% | 24.5% | 56.6% | — |

The SP fit's pooled confusion rows for left, right and midline, in output order L/R/M/UNKNOWN, were `[[37, 0, 0, 243], [0, 38, 0, 36], [0, 0, 60, 145]]`. Full per-side precision and recall are in the evaluation JSON. Absolute lateral offsets at the two reviewed SP centers are s1336 L4_SP 0.78 mm, L5_SP 1.23 mm. Outside-fit cap locations remain diagnostic only.

| Session | Broad proposal qualified sacral hits / verified | Sacral recall | Anonymous SP proposals | Ordered pairs of distinct echo-majority levels | Reviewed SP matches / strict available | Consecutive L5/L4 under actor / S1-envelope Oracle |
|---|---:|---:|---:|---:|---:|---:|
| s0010 | 938/1470 | 31.8% | 4 | 2/2 | 1/2 | 0 / 0 |
| s0058 | 615/615 | 27.7% | 1 | 0/0 | 0/2 | 0 / 0 |
| s0461 | 787/1522 | 24.3% | 1 | 0/0 | 0/1 | 0 / 0 |
| s0878 | 2333/2413 | 54.2% | 3 | 3/3 | 2/2 | 1 / 1 |
| s1082 | 0/0 | 0.0% | 1 | 0/0 | 0/0 | 0 / 0 |
| s1082_recovery | 686/1099 | 32.8% | 1 | 0/0 | 0/2 | 0 / 0 |
| s1336 | 896/1239 | 30.4% | 2 | 1/1 | 1/2 | 0 / 0 |
| s1361 | 924/1107 | 27.2% | 5 | 5/5 | 1/2 | 0 / 0 |
| s1365 | 600/600 | 33.7% | 4 | 5/5 | 1/2 | 0 / 0 |
| s1391 | 958/958 | 47.1% | 0 | 0/0 | 0/2 | 0 / 0 |

On s1336, the SP line correctly classified all 135 points it assigned and abstained on 147 of 282. Neither s1082 recording had two distinct SP proposals to fit. The simple geometry midpoint reached 95.8% balanced accuracy on s1336 and 32.2% on the two pooled s1082 sessions, whose reviewed sample contained no right-sided points. The midpoint is a diagnostic comparator. It was never used as an operational fallback.

The sacral proposal failed the frozen gate in the original s1082 raster (0 verified vertices), the s1082 recovery (62.4% precision and 43.5% verified fraction), and s1336 (72.3% precision). A caudal-quartile baseline picked a rougher patch that nevertheless passed the same point-based checks on s1336 (87.9% precision, 65.6% recall). That diagnostic comparison neither identifies a transition nor rescues the counting gate. Only s1336 had a scorable pair of distinct ordered lumbar proposals in the retrospective subset. Its L5/L4 order agreed with the same-ray labels. No session had two strict SP matches immediately above the offline S1 envelope.

The s1365 caudal patch had 600/600 sacral correspondences and 33.7% recall. The first two candidates did not verify as L5_SP and L4_SP. The detected run ended without a measured narrowing and with an initial interval compatible with an omitted instance. The SP point-and-instance distinction matters: raw majority order estimates a relative sequence only, and the three held-out sessions had 1/4 supported SP caps containing a strictly matching proposal. The exact echo-backed SP calibration and candidate conditions did not enable absolute counting. Of four retrospective SP proposals, one verified against an observed reviewed cap. Three proposals lacked that strict verification, and three of the four eligible SP caps had no strictly matching proposal. Instance-wide precision is unresolved wherever the reviewed cortical caps are unavailable.

**Verdict.** The broad sacral geometry test passed on 0/3 retrospective sessions. Consecutive absolute counting remains blocked. SP-based lateralization did not outperform the learned side head by the anatomy-macro criterion under the supported-extent rule.

### 2.4 Reading it

- A reliably observed or recognized caudal patch does not certify which SP comes immediately cranial to the sacrum.
- The SP Oracle uses reviewed caps on the same recorded data. It estimates recoverable laterality in the overlap, with no extension beyond verified references.
- The calibration subject has no supported right TP/SAP cap. Right-side evaluation remains descriptive.

### 2.5 Files

`calibration.json`, `actor/*.npz`, `predictions.json`, `evaluation.json` and `observability.csv`.


## 3. V4.4–V4.5 localization — does geometric side improve matched performance?

**Criterion.** Compare strict verified 5 mm performance on the same 12 supported trainable opportunities. Retain the full 18 supported and 30 intended denominators, including failures and abstentions.

### 3.1 Method

- V4-S replaces the frozen learned side contribution with the geometric side distribution. It retains V2-C part, direct landmark and historical L4/L5 terms. Apply the side and historical level gates and a newly calibrated confidence threshold learned on s1365 only.
- Diagnose hierarchical retrieval by retaining up to four measured vertices per center within half its suppression radius. Report both a matched 20-point budget and the expanded measured pool. No clinical cortical extremum is substituted for an independently reviewed cap.
- Block V4-L, V4-SL and V4-Full at the consecutive-sequence gate. Keep anonymous part and instance hypotheses. V4-S performance is a partial intervention with learned absolute level retained.
- Rigidly translate or rotate measured points jointly with setup orientation. Transport each frozen posterior with its vertex. This tests geometry equivariance independently of the frozen network. Remove side, scan lane, SP band and anchor subsets to probe incomplete observation. No perturbation is counted as a new anatomy.

### 3.2 Setup

Use the calibration and evaluation commands in §2.2. The point budgets and margin choices are fixed in `experiments/multi_anatomy/stage1_model_b_v4/protocol.json`. V3's baseline summary uses the V3 frozen evaluation SHA-256 of `cd30236b507fb369c4ee48452039f80db3aa03560d4587de45b325da56cb7f9c`. The per-session support state and all intended identities were matched exactly against that evaluation.

### 3.3 Results

| Arm | Strict matches among 12 | Geometric coverage at 2/5/10 mm (of 30) | Accepted | Precision at 5 mm (reviewed accepts) | Wrong level / side | Unsupported accepts |
|---|---:|---:|---:|---:|---:|---:|
| B1 | 2/12 | 0/2/3 | 5 | 2/5 | 1 / 0 | 0 |
| V2-C | 1/12 | 0/1/1 | 2 | 1/2 | 1 / 0 | 0 |
| V2-C+Home | 3/12 | 0/3/4 | 8 | 3/7 | 0 / 0 | 1 |
| V3-J | 1/12 | 0/1/1 | 2 | 1/2 | 1 / 0 | 0 |
| V4-S | 0/12 | 0/0/0 | 0 | N/A | 0 / 0 | 0 |

V4-S supported recall within 5 mm is 0/18 (0.0%). Precision is conditional on reviewed accepted outputs. The operating point is 0.55, with margin 7 mm and 30/30 abstentions. Median/P90 error among accepted supported outcomes is N/A/N/A mm. The historical V2-C+Home arm includes an unresolved accepted case and one accepted unsupported case.

| Reviewed acceptance budget | B1 strict / unsupported | V2-C strict / unsupported | V3-J strict / unsupported | V4-S strict / unsupported |
|---|---:|---:|---:|---:|
| 1 | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2 | 1 / 0 | 1 / 0 | 1 / 0 | 0 / 0 |

These are retrospective ranking budgets. Maximum shared reviewed budget was 2. A no-accept operating point retains an undefined precision. Geometric inference plus retrieval across the three cached retrospective sessions took 0.41 s on the CPU, excluding loading, frozen inference, perturbations and evaluator work.

| Target | s1082 original / recovery | s1336 strict measured vertices under correct level and side | V4-S exploratory right proposal hits, s1336 | Operational V4 |
|---|---|---:|---:|---|
| L4_TP_R | UNOBSERVED / UNOBSERVED | 28 | 0/0 | Deferred |
| L4_SAP_R | ANNOTATION_UNCERTAIN / ANNOTATION_UNCERTAIN | 0 | 0/0 | Deferred |
| L5_TP_R | UNOBSERVED / UNOBSERVED | 8 | 0/0 | Deferred |
| L5_SAP_R | ANNOTATION_UNCERTAIN / ANNOTATION_UNCERTAIN | 25 | 0/0 | Deferred |

Per-right-target hypotheses remain exploratory. The right Oracle measures available verified vertices, not a deployable right-target output. Ordered SP and grouping diagnostics are in the session evaluation.

Hierarchical retrieval strict ceilings on the five historical identities: 4 mm: 8/12 with 20 representatives, 9/12 with the first 20 hierarchical vertices, and 9/12 with at most 80 hierarchical vertices; 8 mm: 6/12 with 20 representatives, 7/12 with the first 20 hierarchical vertices, and 7/12 with at most 80 hierarchical vertices.

| Session | Rigid translation same signed codes / vertices | Rigid rotation same codes / vertices | Rigid rotation same winners / five | No orientation assigned | Missing SP assigned |
|---|---:|---:|---:|---:|---:|
| s1082 | 5395/5395 | 5395/5395 | 5/5 | 0 | 0 |
| s1082_recovery | 14540/14540 | 14540/14540 | 5/5 | 0 | 0 |
| s1336 | 11001/11001 | 11001/11001 | 5/5 | 0 | 0 |

Removing orientation or all SP evidence suppresses signed side. Removing a lane, one side, a caudal hypothesis or an intermediate SP band changes available hypotheses. All counts remain gated. The tested rigid transformations preserved all geometric side codes and selected indices on the retrospective recordings. This test transports frozen scores and does not measure equivariance of the learned encoder.

**Verdict.** V4-S reached 0/12 on the historical strict benchmark. The unvalidated sacrum-to-lumbar sequence prevents replacing the absolute-level head. The SP-guided side estimate only supported one retrospective session, so retain the learned side head for the historical pipeline.

### 3.4 Reading it

- The retrospective cohort contains two anatomies rather than independent anatomical confirmation.
- Use the existing mixed S1/L5 B-mode frames first for transition review and a paired calibration set backed by measured right and left caps. A new broad raster is unnecessary to obtain sacral echoes because they are already present in every session.
- A focused longitudinal midline sweep from the sacral cortex across the first two lumbar processes is warranted only if review confirms that the transition and consecutive process cues are missing in the archive. In s1082 both right TP records lack observed support. A separate narrow right-sided acquisition could address that missing footprint if right-cap validation is required on that anatomy. An unresolved right SAP annotation needs adjudication before extra coverage can resolve its status.
- Keep Phase 2 on hold. Any supplemental scan requires a separate decision.

### 3.5 Files

`evaluation.json`, `per_landmark.csv`, `predictions.json`, and the per-session actor NPZ files.

## 4. Review — which cues can a reviewer inspect?

**Criterion.** Preserve measured points and public pose provenance. Display offline labels and reviewed SP references only in evaluator mode.

### 4.1 Method

Extend the measured-surface viewer with the estimated frame, uncertainty lines, anonymous SP proposals, measured caudal patch and alternative numbering. Color points by geometric side or tentative anonymous grouping.

### 4.2 Setup

```bash
sbatch --qos=anest-dept-b --cpus-per-task=2 --mem=7G --time=00:10:00 --output="$out/review-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v4_review "$v1" "$v2" "$prior" "$out"
```

### 4.3 Results

The review contains 10 sessions, 86 linked archived B-mode and pose pages, and 10 measured echo inspection panels. Static geometry panels cover the three retrospective cases. Review export job 54243266 produced the viewer. No fresh ultrasound, shape completion, encoder fitting or Phase 2 was performed.

**Verdict.** The review package contains the measured proposals and their visibility limits. JavaScript syntax, actor and evaluator mode switching, and archive integrity were checked. Native browser rendering was unavailable on the cluster.

### 4.4 Reading it

- Actor orientation arrows use the same setup declaration on all ten sessions. They do not consult the CT overlay.
- An anonymous color band indicates nearest proposed SP within observed longitudinal extent. It is not a resolved vertebral identity.

### 4.5 Files

`review/reconstruction.html`, `review/*_midline.png`, `review/sacral_echo_review.png` and the synchronized archived frame pages.
