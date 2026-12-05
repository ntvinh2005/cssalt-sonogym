# Model B V6 on measured posterior ultrasound surfaces

This study tests anonymous lumbar vertebral ownership on frozen measured point clouds. The medical-technical reference v1.0 digest is `fb402b21569c04a0b0ec868a81104d9a87378f9cde9d9b509aebda16a736ea71`. Clinical validation remains NOT_ESTABLISHED.

## Result

**Measured ownership passed the pilot gate. All five learned checkpoints matched 0/15 retrospective instances at IoU 0.50. Geometry matched 3/15, and geometry with frozen semantic foreground matched 8/15.** The instance reference covers 36,801 fused lumbar points. The experiment establishes a bounded retrospective comparison and leaves independent anatomical generalization unconfirmed.

| Step | Observed evidence |
|---|---|
| Supervision | Six fitting anatomies and one calibration anatomy pass the measured ownership gate |
| Single-cloud engineering | s0010 reaches 5/5 instance matches and 99.88% same-instance pair F1 |
| Geometry versus learned | I0 anatomy-macro observed PQ 15.0%, I3-61 0.0% |
| Semantic assist | I0-S reached 8/15 retrospectively but 0/5 on s1365 at IoU 0.50 |
| Readiness | Anonymous instance recovery remains insufficient for anatomical numbering |

## 1. Ownership — which measured vertices belong to an observed vertebra?

`workflows.multi_anatomy.stage1_landmark_v6_data` audits the parent data and labels the original fused vertex indices.

**Criterion.** At least four fitting anatomies and one calibration anatomy need at least two qualifying instances each. A qualifying instance has at least 80 fused vertices, eight original frames and 8 mm measured extent. These pilot checks were fixed before retrospective prediction or scoring. Every supported instance, including one below these extent or count checks, stays in the main scoring denominator.

### 1.1 Method

- Verify native CT and segmentation, processed exterior ownership, Model A dependency receipts, camera/echo provenance and both V5.1 semantic weights. Preserve the original anatomy partition. Model A for each fitting anatomy excludes that anatomy. The Model A weights applied to calibration and retrospective scans used only the six fitting anatomies. The frozen V5.1 encoders were fitted on the same six and selected on s1365.
- Require the same recorded frame and image column as a qualified R2 ray, within three depth rows and 1.51 mm of its return. Require an exterior processed voxel with the same owner as the archived pixel and at most 2.5 mm to a sampled exterior face. Repeat fusion membership against all raw rays. Reject historical conflicts, contradictions among qualified raw owners and vertices within 1.5 mm of a qualified competing owner. Fine semantic boundary uncertainty alone does not invalidate otherwise concordant vertebral ownership.
- Keep within-anatomy anonymous IDs, with archived owner codes for offline reporting. Sacrum (25) is a verified negative for lumbar instance scoring. S1 (26) stays unresolved. Native/processed transforms, CT ownership, anatomy identifiers and region membership are for the evaluator and objectives. The network receives measured XYZ in robot-base millimetres, centred on the measured cloud.
- Use 4 mm connected components to describe observed region gaps. This resource is supervision or evaluation data. It does not impose connectivity on model outputs. Apply REF-02/03/06, OBS-01/03/05/06, INFO-01/04/05 and MET-05/06.

### 1.2 Setup

```bash
root=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$root-runtime"
source="$root/artifacts/stage1-3d-landmark-detection-20261204"
v5="$root/artifacts/stage1-model-b-v5-20261204"
v51="$root/artifacts/stage1-model-b-v5-1-20261204"
prior="$root/artifacts/stage1-scaled-bone-surface-20261204"
out="$root/artifacts/stage1-model-b-v6-20261204"
cd "$out/checkout"
audit=$(sbatch --parsable --job-name=sg-b-v6-audit --qos=anest-dept-b --cpus-per-task=2 --mem=9G --time=00:09:00 --output="$out/audit-%j.log" \
  hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v6_data \
  "$source" "$v5" "$v51" "$prior" "$out")
```

Use a fresh output directory when reproducing. Job 54285914 ran the initial audit. Job 54286122 regenerated the sealed archive with the corrected robot Y lateral extent column.

### 1.3 Results

| Session | Partition | Fused | Reliable lumbar | Verified Sacrum | S1 unresolved | Unknown | Instances qualified / available | Lateral span mm | Outliers >5 mm |
|---|---|---|---|---|---|---|---|---|---|
| s0010 | training | 12141 | 4224 | 2832 | 433 | 4652 | 5/5 | 105.7 | 128/12141 |
| s0058 | training | 7665 | 2395 | 2144 | 24 | 3102 | 5/5 | 95.6 | 472/7665 |
| s0461 | training | 12198 | 4207 | 3047 | 470 | 4474 | 5/5 | 97.6 | 230/12198 |
| s0878 | training | 14002 | 4450 | 4043 | 486 | 5023 | 5/5 | 107.7 | 320/14002 |
| s1082 | evaluation | 5395 | 934 | 875 | 76 | 3510 | 4/5 | 35.2 | 714/5395 |
| s1082_recovery | evaluation | 14540 | 4278 | 1948 | 627 | 7687 | 5/5 | 108.2 | 1121/14540 |
| s1336 | evaluation | 11001 | 4030 | 2763 | 445 | 3763 | 5/5 | 122.0 | 199/11001 |
| s1361 | training | 11420 | 4439 | 3235 | 432 | 3314 | 5/5 | 99.7 | 99/11420 |
| s1365 | calibration | 9710 | 4643 | 1698 | 330 | 3039 | 5/5 | 97.6 | 128/9710 |
| s1391 | training | 9053 | 3201 | 1917 | 208 | 3727 | 5/5 | 65.2 | 481/9053 |

The frozen V5.1 counts reproduce exactly, with 107,125 fused vertices, 36,385 fine semantic labels, 37,459 coarse lumbar labels and 25,075 coarse sacral labels. Under the stricter ownership rule, 36,801 lumbar and 24,502 sacral vertices are retained. 657 fusion voxels had conflicting qualified source owners. 1,270 additional representatives were masked because a different qualified owner was within 1.5 mm. 42,291 vertices remain unknown beyond the separate 3,531 S1 observation codes.

All nine independent anatomies show measured support for five lumbar owners, counting the original and recovery s1082 sessions once. Across scans this yields 50 observed instances and 49 qualifying instances. The sparse 15-vertex instance in the original s1082 scan remains in all main evaluation denominators.

Across scans, 47/50 observed instances contain at least two disconnected components of eight or more vertices at 4 mm connectivity. The closest verified surfaces of adjacent owners are separated by as little as 1.41 mm. The original s1082 raster is especially narrow at 35.2 mm laterally compared with 108.2 mm after recovery, and has 714/5,395 (13.2%) reconstruction outliers. Fitting and calibration include commonly disconnected support and close adjacent owners.

**Verdict.** Pass for a pilot based on fitting and calibration. Instance association can use substantially more reliable lumbar points than part-specific semantics alone.

### 1.4 Reading it

- The numerator describes measured posterior returns. Native CT extent, R1 first intersections and R2 qualified echoes refer to different observation stages.
- Two s1082 sessions show the same underlying anatomy. Pool them for anatomy-macro results and retain separate session records to expose its acquisition limits.

### 1.5 Files

`dataset.json`, `distribution.csv`, `labels/*.npz`, the V5.1 semantic dataset and the frozen Model A ancestry record.

## 2. Calibration and inference — does learned grouping transfer?

**Criterion.** Controlled overfit on s0010 must reach pair F1 ≥0.90 and instance F1 ≥0.80 at IoU 0.50. Compare all trained arms and I0 on identical measured vertices and reliable masks. Lock all checkpoint and decoder choices on s1365. Group quality is a simulator engineering outcome.

### 2.0 Quantities

| Quantity | Notation entry |
|---|---|
| I0, I1, I2 and I3 | [Model B V6 arms](../notation.md#model-b-v6-arms) |
| Anonymous instance matching | [Observed-instance metrics](../notation.md#observed-instance-metrics) |

### 2.1 Method

- I0 smooths a 2 mm-bin measured longitudinal density profile on robot X, the public fixed acquisition axis. The profile finds peaks with a calibration-selected relative prominence and splits at valleys. Low-density and low-support points may remain unassigned. There is no prescribed cluster count or anatomical spacing. I0-S runs the same procedure after rejecting points with low non-sacral probability under frozen E1. Its calibration uses the original profile grid and the two common lumbar cutoffs.
- I1 uses the V5.1 4/8/16 mm radius encoder with random initialization. I2 freezes the E1 encoder and consumes its 56 pre-head features. I3 fine-tunes that encoder and supplies its own five semantic probabilities to the instance head. I3 versus I2 measures the combination of semantic probabilities and joint fine-tuning. Each learned arm uses an auxiliary lumbar-vs-sacral prediction from its own measured features. No true foreground mask filters inference.
- A two-layer head maps the 56 (or 61) features to a 16-dimensional latent vector. Pull margin 0.35 and push centroid target 2.0 are distances in learned embedding units. Take equal instance means and equal means over the measured components of each instance. Sample disconnected or different-part positives and nearby or same-part negatives. Add the hard-pair hinge with weight 0.2, centroid regularizer 0.001, balanced binary loss 0.5 and, for I3, class-balanced semantic loss 0.75. A missing instance or fine target contributes no loss.
- Train AdamW at 0.0015, weight decay 0.0001. Set encoder learning rate to 0.00025 in I3. Randomize one step per fitting anatomy per pass. Cache the original and three augmented clouds per fitting anatomy. The augmentation uses 4% point dropout, a 25% chance to drop a lane, uniform Euler rotations within ±10 degrees and 0.18 mm Gaussian jitter. Single-cloud engineering overfit uses the unaugmented s0010 cloud for 300 steps.
- Use 350 minimum and 750 maximum updates, 250 step patience, evaluate every 50 plus steps 1, 6 and 84. Select checkpoint by s1365 PQ at 0.50, then F1 at 0.25 and fewer merges. During training evaluate the three decoder radii with lumbar cutoff 0.55 and minimum 48. At the chosen checkpoint, sweep radius 0.60/0.90/1.25, lumbar threshold 0.55/0.75 and minimum support 48/80 on s1365. Use the same calibration ranking to select the principal learned checkpoint for robustness comparison. Seed 61 for I1/I2 and 61/113/257 for I3.
- Shift up to 96 deterministic measured seeds for five steps in an embedding radius ball. Retain supported modes. Accept a point within the radius with a runner-up distance margin of at least 0.12 times the radius. No geometric connectivity joins or splits an embedding cluster. The internal assignment score combines predicted lumbar evidence, distance and runner-up margin. It is a score rather than an independently calibrated probability.
- The one-to-one assignment maximizes the number of matches at each IoU threshold and breaks ties by overlap. Predictions with fewer than 12 labelled lumbar or sacral vertices are unresolved. Include verified sacral contamination in the IoU denominator. S1 and unknown vertices remain outside the verified denominator and their cluster assignments are reported separately. ARI and same-instance pair metrics measure the reliable lumbar vertices with each abstention treated as a singleton.

### 2.2 Setup

```bash
overfit=$(sbatch --parsable --dependency="afterok:$audit" --job-name=sg-b-v6-overfit --time=00:15:00 --output="$out/overfit-%j.log" \
  hpg/jobs/stage1_landmark_v6.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v6_train "$source" "$v51" "$out" overfit)
panels=$(sbatch --parsable --dependency="afterok:$overfit" --job-name=sg-b-v6-boundary --qos=anest-dept-b --cpus-per-task=2 --mem=9G --time=00:08:00 \
  --output="$out/boundary-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v6_review "$source" "$v5" "$v51" "$prior" "$out" panels)
train=$(sbatch --parsable --dependency="afterok:$overfit,afterany:$panels" --job-name=sg-b-v6-train --time=00:38:00 --output="$out/train-%j.log" \
  hpg/jobs/stage1_landmark_v6.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v6_train "$source" "$v51" "$out" train --predict)
sbatch --dependency="afterok:$train" --output="$out/evaluate-%j.log" \
  hpg/jobs/stage1_landmark_v6_review.sbatch "$runtime" "$source" "$v5" "$v51" "$prior" "$out"
```

Overfit and I0 calibration job 54286123 used one L4 and four CPU cores. Boundary review export was 54286384, principal fitting and inference were 54286390, and matched scoring and viewer export were 54286517. Job 54287208 re-exported the static comparisons with I0-S included. The scripts use the pinned SonoGym runtime. See the Slurm receipt for status and wall time.

### 2.3 Results

The controlled fit matched 5/5 at IoU 0.50, with pair F1 99.9% and matched-instance IoU 99.9%. At the recorded checkpoints, minimum centroid distance increased from 0.014 to 1.905 embedding units. Within-instance RMS reached 0.308. The 300-step test had finite gradients and parameter updates.

| Arm | Updates chosen / total | Calibration matches at 0.50 | Retrospective matches at 0.25 | At 0.50 | Macro precision 0.50 | Macro recall 0.50 | Macro F1 0.50 | Macro PQ 0.50 | Merges | Splits | Unresolved clusters |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I0 | — | 1/5 | 6/15 | 3/15 | 25.0% | 15.0% | 18.8% | 15.0% | 5 | 2 | 0 |
| I0-S | — | 0/5 | 11/15 | 8/15 | 51.7% | 45.0% | 47.5% | 32.2% | 6 | 4 | 0 |
| I1-61 | 150/400 | 0/5 | 1/15 | 0/15 | 0.0% | 0.0% | 0.0% | 0.0% | 3 | 0 | 0 |
| I2-61 | 1/350 | 0/5 | 0/15 | 0/15 | 0.0% | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 |
| I3-113 | 350/600 | 0/5 | 5/15 | 0/15 | 0.0% | 0.0% | 0.0% | 0.0% | 5 | 2 | 0 |
| I3-257 | 50/350 | 0/5 | 4/15 | 0/15 | 0.0% | 0.0% | 0.0% | 0.0% | 4 | 1 | 0 |
| I3-61 | 250/500 | 0/5 | 5/15 | 0/15 | 0.0% | 0.0% | 0.0% | 0.0% | 6 | 4 | 0 |

| Session | Arm | Matched at 0.50 | Predictions scored / total | mIoU matched | ARI | Same-instance P / R | Lumbar assigned | Sacrum contamination |
|---|---|---|---|---|---|---|---|---|
| s1082 | I0 | 2/5 | 3/3 | 91.4% | 0.53 | 56.9% / 81.5% | 846/934 | 875 |
| s1082 | I0-S | 4/5 | 5/5 | 82.2% | 0.78 | 85.4% / 81.3% | 893/934 | 107 |
| s1082 | I1-61 | 0/5 | 1/1 | — | -0.03 | 24.4% / 39.5% | 605/934 | 122 |
| s1082 | I2-61 | 0/5 | 0/0 | — | 0.00 | 0.0% / 0.0% | 0/934 | 0 |
| s1082 | I3-61 | 0/5 | 1/1 | — | 0.10 | 34.1% / 28.3% | 433/934 | 157 |
| s1082_recovery | I0 | 1/5 | 3/3 | 56.6% | 0.34 | 41.6% / 77.6% | 4252/4278 | 1948 |
| s1082_recovery | I0-S | 3/5 | 5/5 | 58.8% | 0.46 | 60.8% / 55.8% | 3823/4278 | 84 |
| s1082_recovery | I1-61 | 0/5 | 1/1 | — | 0.02 | 24.6% / 29.5% | 2260/4278 | 187 |
| s1082_recovery | I2-61 | 0/5 | 1/1 | — | 0.00 | 37.7% / 0.2% | 147/4278 | 4 |
| s1082_recovery | I3-61 | 0/5 | 2/2 | — | 0.05 | 26.6% / 38.9% | 3227/4278 | 95 |
| s1336 | I0 | 0/5 | 2/2 | — | 0.19 | 36.7% / 82.1% | 3396/4030 | 2637 |
| s1336 | I0-S | 1/5 | 3/3 | 55.1% | 0.34 | 54.3% / 49.4% | 3416/4030 | 34 |
| s1336 | I1-61 | 0/5 | 1/1 | — | 0.01 | 29.0% / 18.7% | 1719/4030 | 525 |
| s1336 | I2-61 | 0/5 | 1/1 | — | 0.00 | 52.4% / 0.3% | 156/4030 | 0 |
| s1336 | I3-61 | 0/5 | 3/3 | — | 0.22 | 45.9% / 38.4% | 3028/4030 | 224 |

| Arm | Decoder | Parameters | Training s | Peak allocated GiB |
|---|---|---|---|---|
| I1-61 | [1.25, 0.55, 48] | 70731 | 26.7 | 1.25 |
| I2-61 | [0.6, 0.75, 48] | 70731 | 9.8 | 0.39 |
| I3-113 | [1.25, 0.55, 48] | 71051 | 38.6 | 1.25 |
| I3-257 | [1.25, 0.55, 48] | 71051 | 22.7 | 1.25 |
| I3-61 | [0.9, 0.55, 48] | 71051 | 33.1 | 1.25 |

I0-S improves retrospective PQ to 32.2%. Its five clusters on s1365 reach 5/5 at IoU 0.25 and 0/5 at 0.50. The gain on the retrospective sessions therefore does not establish a reliable operating point. I2 selected update 1 after all evaluated checkpoints failed the strict calibration criterion. Its calibrated foreground rejects 4,478/4,643 lumbar vertices on s1365. The tight-mask failure is compounded by a poorly separated embedding space.

For calibration-selected I3-61, the evaluator-only nearest-reference-centroid diagnostic matched 0/5 on s1365 and 1/15 retrospectively with verified lumbar membership. With the same oracle centroids and the actor's actual foreground cutoff it matched 0/15. The poor strict result persists when the reference supplies this simple decoder and foreground. This diagnoses limited embedding separability under nearest-centroid decoding. Keep this diagnostic separate from actor performance.

**Verdict.** Calibration-selected I3-61 did not exceed I0 on anatomy-macro PQ. Frozen semantic transfer (I2) reached 0.0% versus 0.0% from random initialization. Joint I3 seed 61 reached 0.0%. Semantic guidance and encoder fine-tuning vary together in this comparison. The I3 seed spread is part of the result.

### 2.4 Reading it

- Anonymous IDs are scored after permutation-invariant assignment on observed surfaces.
- Baseline and learned models may have different unassigned and unresolved counts. Inspect these alongside overlap metrics.
- Single-anatomy fitting checks the implementation. The retrospective anatomy partition supplies the comparative evidence. Independent anatomical generalization remains unconfirmed.

### 2.5 Files

`I0.json`, `overfit/*/{history.json,frozen.json,checkpoint.pt}`, `models/*/{history.json,frozen.json,checkpoint.pt}`, `prediction_seal.json`, `predictions/*.npz` and `evaluation.json`.

## 3. Partial surfaces — which anatomical failures remain?

**Criterion.** Compare disconnected parts, adjacent owners, perturbation outputs, the four right-side review subgroups and semantic retention. A high overlap score on measured points alone provides insufficient evidence for downstream anatomical counting.

### 3.1 Method

- Audit all pairs across observed same-owner 4 mm components with eight or more points, left/right parts, and TP/SP. For adjacent owners inspect the closest 80 directed point pairs per boundary and, separately, across matching semantic groups.
- Rerun the encoder and decoder after translation, rotation, thinning, point/lane dropout and missing longitudinal bands. Add unilateral and half-length views using public robot coordinates. Remove points with frozen actor SP probability ≥0.75 as a diagnostic for missing structure. Compare each rerun against baseline outputs and offline references on its retained indices.
- Compare I3 semantics against frozen E1 using the same 0.55 cutoff and V5.1 reference. Keep the four-class historical mask separately. Offline level and side index the right-side subgroups.
- Select boundary review points using qualified records and native subregions before opening actor outputs. Preserve the previous Other labels and all fitting, calibration and retrospective masks. Review these samples against native CT, B-mode and their measured neighborhood. The reviewer is the project agent. The findings are provisional annotation-quality evidence.
- Extend the measured-cloud viewer with independently selectable class and instance models, isolated anonymous instances, annotation visibility, separate confidence and evaluator errors. The offline reference and error colors are hidden in actor and blinded views. File contents include evaluator assets. Add three-view static comparisons and per-cloud embedding PCA.

### 3.2 Setup

Use the job sequence in §2.2. Score the frozen boundary reference decisions after the prediction-blinded review.

```bash
sbatch --job-name=sg-b-v6-boundary-score --qos=anest-dept-b --cpus-per-task=2 --mem=6G --time=00:04:00 \
  --output="$out/boundary-score-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v6_review "$source" "$v5" "$v51" "$prior" "$out" score \
  --decisions experiments/multi_anatomy/stage1_model_b_v6/boundary_review.json
```

### 3.3 Results

| Session | Arm | Disconnected same-owner pairs kept | Bilateral kept | TP/SP kept | Unknown assigned / unknown | Assignment score ≥0.75 on unknown |
|---|---|---|---|---|---|---|
| s1082 | I0 | 10,240/15,757 (65.0%) | — | — | 3,398/3,586 | 1453 |
| s1082 | I0-S | 2,530/15,757 (16.1%) | — | — | 1,402/3,586 | 735 |
| s1082 | I3-61 | 3,566/15,757 (22.6%) | — | — | 1,159/3,586 | 60 |
| s1082_recovery | I0 | 938,464/1,249,480 (75.1%) | 625,475/806,998 (77.5%) | 23,127/43,999 (52.6%) | 8,104/8,314 | 3312 |
| s1082_recovery | I0-S | 691,740/1,249,480 (55.4%) | 452,703/806,998 (56.1%) | 20,529/43,999 (46.7%) | 4,036/8,314 | 1748 |
| s1082_recovery | I3-61 | 479,092/1,249,480 (38.3%) | 302,394/806,998 (37.5%) | 17,992/43,999 (40.9%) | 3,279/8,314 | 213 |
| s1336 | I0 | 486,794/732,377 (66.5%) | 669,618/823,330 (81.3%) | 65,752/75,478 (87.1%) | 3,890/4,208 | 1567 |
| s1336 | I0-S | 418,517/732,377 (57.1%) | 403,730/823,330 (49.0%) | 35,661/75,478 (47.2%) | 1,350/4,208 | 620 |
| s1336 | I3-61 | 256,467/732,377 (35.0%) | 304,250/823,330 (37.0%) | 21,075/75,478 (27.9%) | 1,481/4,208 | 81 |

| Right-side review identity | Arm | s1336 matched / labelled | s1082 original matched / labelled | s1082 recovery matched / labelled |
|---|---|---|---|---|
| L4_TP_R | I0-S | 0/100 | 0/0 | 15/15 |
| L4_TP_R | I3-61 | 0/100 | 0/0 | 0/15 |
| L4_SAP_R | I0-S | 0/26 | 0/0 | 38/38 |
| L4_SAP_R | I3-61 | 0/26 | 0/0 | 0/38 |
| L5_TP_R | I0-S | 58/58 | 0/0 | 0/0 |
| L5_TP_R | I3-61 | 0/58 | 0/0 | 0/0 |
| L5_SAP_R | I0-S | 45/47 | 0/0 | 0/1 |
| L5_SAP_R | I3-61 | 0/47 | 0/0 | 0/1 |

A matched target point must fall in the anonymous cluster matched to its verified owner at IoU 0.50. A row with 0/0 contains no eligible verified points.

| Actual perturbation | s1082 | s1082_recovery | s1336 |
|---|---|---|---|
| SP_evidence_removed | 79.9% | 76.7% | 68.7% |
| lane_dropout | 33.7% | 69.1% | 74.4% |
| missing_band | 52.8% | 74.5% | 58.1% |
| random_dropout | 36.5% | 30.2% | 18.7% |
| reduced_density | 38.3% | 27.8% | 16.9% |
| reduced_longitudinal | 38.3% | 45.7% | 0.0% |
| rotation | 37.5% | 27.9% | 17.7% |
| translation | 100.0% | 100.0% | 100.0% |
| unilateral | 33.9% | 37.9% | 64.2% |

Each cell gives the agreement PQ between actual I3-61 reruns and its unchanged assignments restricted to the retained vertices. Base and rerun strict reference PQ remain zero in all these perturbations. Exact stability after translation therefore preserves grouping errors. Rotation and density changes further destabilize grouping.

| Semantic arm | Reference | TP F1 | SAP F1 | SP F1 | Sacrum F1 | Other F1 | Regions matched |
|---|---|---|---|---|---|---|---|
| R2-61 | four | 92.5% | 87.9% | 95.0% | 97.4% | — | 44/63 |
| E1-61 | five | 92.5% | 83.4% | 93.5% | 95.9% | 61.2% | 47/67 |
| I2-61 | five | 92.5% | 83.4% | 93.5% | 95.9% | 61.2% | 47/67 |
| I3-61 | five | 91.4% | 78.6% | 87.8% | 92.9% | 43.9% | 45/67 |
| I3-113 | five | 90.9% | 80.0% | 88.1% | 93.6% | 48.6% | 46/67 |
| I3-257 | five | 91.9% | 77.4% | 88.5% | 95.1% | 55.9% | 44/67 |

R2 uses the historical four-class mask. The E1 and I3 five-class values use the same revised mask and E1 operating threshold. Other is evaluated only on the previously reviewed lamina subset.

I3-61 merged 373/438 adjacent-owner pairs that were both assigned among 960 closest-pair comparisons. It assigned 476 verified sacral vertices to lumbar clusters. All five fitting configurations missed the 15-vertex sparse instance at IoU 0.50. The s1082 original cloud has clear coverage constraints. On s1082 recovery and s1336 there are many more supported vertices and the learned model still merges adjacent vertebrae. The incomplete-surface limitation and the embedding failure are both present.

Prediction-blinded reference review sampled 30 candidate vertices across fitting, calibration and retrospective partitions. Decision counts were UNRESOLVED 20, PROVISIONAL_LAMINA 3, REJECTED 2, PROVISIONAL_IAP 3, S1_UNRESOLVED 2. Frozen E1 confidence was at least 0.90 at 17/30 sampled vertices. All three provisional IAP examples were called SAP by frozen E1 and two exceeded 0.99 confidence. Keep these decisions in the complementary audit without changing the training or test masks.

**Verdict.** I3-61 did not strictly recover any tested retrospective vertebra. Some same-owner disconnected patches were joined, with substantial adjacent-owner contamination. The improvement of I0-S supports using frozen semantics to separate foreground from sacral surfaces as an experimental comparator.

### 3.4 Reading it

- Midline and laterality remain gated on coherent observed SP regions, especially in the narrow original s1082 scan. Vertebral association alone does not determine a side or anatomical midline.
- Sacral semantics establish evidence of sampled cortex. Transition evidence and consecutive ordering remain unverified by this task.
- The anonymous clusters do not establish the vertebral identity or position of specific TP/SAP cortical landmarks. The right-side counts concern measured point ownership.
- Compare geometry with frozen semantic foreground against one region-level affinity model that can explicitly relate distant TP and SP patches and penalize near cross-owner merges. Do so with calibration-side instance separation checks and an independent reference if a compatible archive exists. The V6 failure is visible even where large observed samples exist, so new acquisition is not a prerequisite for that experiment. Sacral-transition feasibility remains a separate question.
- No new acquisition, absolute numbering, laterality model, landmark stage or Phase 2 ran in V6.

### 3.5 Files

Boundary scoring job 54286670 used the frozen reference decisions. All 13 regression tests passed. A simulated DOM/WebGL check of the actual HTML for all five sessions verified layer visibility, instance selection and blinded export with measured indices and cloud hashes. Static comparison images were inspected. Native browser/WebGL rendering was not tested.

`boundary_panels.json`, `boundary_findings.json`, `*_boundary_review.png`, `instance_segmentation.html`, `*_instance_comparison.png`, `*_embedding_PCA.png` and `regression.txt`.
