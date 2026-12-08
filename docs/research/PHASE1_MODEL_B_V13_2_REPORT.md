# Model B V13.2 — Multi-Track Consensus Vertebral Labeling

V13.2 tests local-gap association, evidence from five measured tracks, and propagation onto frozen anatomical clusters. It uses D16 fitting, four calibration anatomies, and twelve development-exposed retrospective anatomies.

## Result

**Multi-track consensus and propagation increase correct labels and coverage on the twelve development-exposed anatomies. The locked R2/B4 pipeline misses three of the four engineering targets.**

| Metric | R2 anchor correction B0 | Locked R2/B4 | Criterion |
| --- | ---: | ---: | --- |
| Correct over all qualified target points | 7,650/14,083 (54.3%) | 9,830/14,083 (69.8%) | At least 80% |
| Correct among assigned target points | 7,650/8,534 (89.6%) | 9,830/12,294 (80.0%) | At least 90% |
| Correct L5 starts | 7/12 (58.3%) | 8/12 (66.7%) | At least 80% |
| Systematic target shifts among informative anatomies | 0/8 | 1/12 (8.3%) | At most 10% |
| Numbered strict / 75% structures | 132/239 and 120/239 | 166/239 and 152/239 | Preserve or improve |
| All qualified lumbar-owner points, historical domain | 18,084/48,624 (37.2%) | 21,328/48,624 (43.9%) | Descriptive |

The archived JH/B0 comparator reached 9,656/14,083 target points (68.6%) and 155/239 strict structures at 90.6% assigned-only accuracy. The retrospective differences are development-exposed comparisons. The calibration-selected B4 conserves measured geometry and original cluster membership.

## 1. Source and observability — how often is missing evidence a minority?

`stage1_landmark_v132_data` verifies the source releases. `stage1_landmark_v132_audit` accounts for five potential anatomical tracks at every expected lumbar identity.

**Criterion.** Reproduce the frozen V8 cluster counts and report known evidence, known zero counts and unavailable evidence separately. Read retrospective audit records after sealing new actor predictions.

### 1.1 Method

- Verify the V10.1, V11.1 and targeted V12 dependencies, the V13 fitting and actor receipts, and the V13.1 source, prediction and selection receipts. Use the frozen A0, J0, JH and R2 clouds and memberships. Fitting has A0, J0 and regenerated archived JH. The fitting R2 membership was unavailable in V13.1 and stays unavailable here.
- For each reference identity, account for distinct subregion voxels, planned admissible footprint, intersection with a valid recorded ultrasound beam, first-visible rays, qualified rays, selected same-ray Model A vertices, transferred qualification, V8 matching, and a correct final level if evaluable.
- The planned raster footprint estimates acquisition opportunity. Recorded beam-plane intersection and visible ray counts distinguish successive evidence stages. A source segmentation without a distinct part and a measured observation without label qualification have separate reasons. Unavailable matching below the V8 support threshold remains unknown.
- The audit uses privileged geometry offline. Actor inference receives only measured descriptors and the corrected Sacrum.

### 1.2 Setup

| Item | Value |
| --- | --- |
| Base | `60a0666ed2deb6712513ca8d9773c81593bf0e9e` |
| Protocol | `experiments/multi_anatomy/stage1_model_b_v13_2/protocol.json` |
| Frozen inputs | `artifacts/stage1-model-b-v12-20261207/with-target`, `artifacts/stage1-model-b-v13-20261207`, `artifacts/stage1-model-b-v13-1-20261207` |
| Acquisition and reference releases | `artifacts/stage1-model-b-v10-1-20261207`, `artifacts/stage1-model-b-v11-1-20261207`, historical V8.1/V8.2 |
| Fitting | 16 full D16 original scans |
| Calibration | s0885, s0915, s0928, s1206 |
| Retrospective | 12 previously exposed V11.1 anatomies |
| Job and output IDs | Source `54575051`, fitting audit `54575340` |

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="$project-runtime"
root="$project/artifacts"
out="$root/stage1-model-b-v13-2-20261207"
cpu=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
opts=(--account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=12G --time=00:20:00)
sbatch "${opts[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v132_data "$root" "$out"
sbatch "${opts[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v132_audit "$root" "$out" fitting
```

### 1.3 Results

**Qualified evidence is usually available on a majority of tracks.** In retrospective data, 59/60 expected identities have at least three qualified tracks, and all 60 have same-ray Model A support on at least three tracks. This differs from fitting, where all tracks lack qualified or reconstructed support on 5/80 identities.

| Cohort, qualified reference stage | 5/5 | 4/5 | 3/5 | 2/5 | 1/5 | 0/5 | Unknown track values |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fitting | 41 | 9 | 15 | 6 | 4 | 5 | 0 |
| calibration | 17 | 1 | 2 | 0 | 0 | 0 | 0 |
| retrospective | 39 | 15 | 5 | 1 | 0 | 0 | 0 |

| Retrospective evidence stage | 5/5 | 4/5 | 3/5 | 2/5 | 1/5 | 0/5 verified | Unknown track values |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Distinct native source | 60 | 0 | 0 | 0 | 0 | 0 | 0 |
| Planned admissible footprint | 54 | 5 | 1 | 0 | 0 | 0 | 0 |
| Valid beam intersection | 54 | 4 | 2 | 0 | 0 | 0 | 0 |
| First-visible rays | 49 | 7 | 4 | 0 | 0 | 0 | 0 |
| Qualified echo rays | 49 | 7 | 4 | 0 | 0 | 0 | 0 |
| Model A measured evidence | 45 | 10 | 5 | 0 | 0 | 0 | 0 |
| Qualified reference | 39 | 15 | 5 | 1 | 0 | 0 | 0 |
| Strict R2 clusters | 18 | 17 | 15 | 6 | 2 | 2 | 61 |
| Correctly numbered by R2/B4 | 11 | 15 | 12 | 6 | 3 | 13 | 83 |

The original V8 counts reproduced exactly at strict and 75% coverage. Calibration counts were A0 78/69, J0 83/77, JH 79/74 and R2 83/79 out of 84 structures. Retrospective counts were A0 196/179, J0 213/197, JH 211/198 and R2 217/200 out of 239.

Zero verified matches include unavailable evidence in the last two rows. Two expected retro identities have no strict R2 match. At least one track on each remains unscorable for strict matching. Among 13 identities with zero correctly numbered strict tracks, four have all five track outcomes scorable.

### 1.4 Reading it

- On fitting, 67/80 expected identities have at least three tracks with same-ray Model A evidence and 65/80 have at least three with qualified reference support. Five identities have zero verified tracks at both stages.
- At the fitting L1 boundary, 37/80 track opportunities had same-ray Model A measured evidence. At L5 it was 68/80. Counting and reconstruction limits depend on the part of the scan.
- On retrospective data, 15/60 identities are missing qualified evidence on exactly one track and 6/60 on multiple tracks. TP has qualified evidence on at least one side at all 60 identities. SAP and SP each lack qualified evidence at four identities, with one identity missing both families.
- At retrospective L1 and L5, respectively, 50/60 and 57/60 track opportunities have Model A evidence. R2 records fragmentation at one identity and duplicate pure clusters at ten.
- Source-mask incidence, acoustic observability, reference qualification and recoverable measured membership answer distinct questions.

### 1.5 Files

| File | Contents |
| --- | --- |
| `source_manifest.json` | Paths, SHA-256 and approved anatomy roles |
| `observability_fitting.json`, `observability_calibration.json`, `observability_retrospective.json` | Per-level and per-track evidence, failure attribution, unknown counts, pairwise missing-family counts and numbered records |

## 2. Local association and calibration — can five tracks stabilize numbering?

`stage1_landmark_v132_rules.py` constructs independent longitudinal tracks, joins nearby representatives and searches ordered measured positions with variable local gaps.

**Criterion.** Target at least 80% correct over all qualified target points, 90% correct among assigned qualified target points, 80% correct L5 starts and at most 10% systematic shifts on informative anatomies. Preserve the historical broad-owner metric and the unchanged V8 definitions.

### 2.1 Method

- Orient the measured cloud with cranial `−X`, lateral `Y` and posterior `Z`. Subtract the archived family offsets from longitudinal coordinates. Use a bounded local midline fit supported by measured SP or the archived actor-derived lateral center when support is sparse. A cluster with ambiguous lateral extent has no forced geometric side. Global translation leaves inference invariant.
- Build TP-A, TP-B, SAP-A, SAP-B and SP independently. A track representative has at least 12 measured points. Within 0.30 times the fitting spacing, comparable observations can be represented by one position with both original IDs retained. Use measured reliability, width, lanes and track identity in association. A position may accept one strong track. Each track and family contributes a capped vote.
- Build candidate positions from observed track representatives. The local alignment evaluates one-, two- and three-step transitions and scores each edge by its own calibrated spacing deviation. Shared tracks and measured endpoint lane support inform gap costs. A beam keeps four paths per ending position and consumed span. The solver considers multiple starts and can leave positions latent. No equal-spacing global lattice is fitted.
- Run the reverse association over the same measured candidates without an absolute cranial identity. Forward hypotheses receive a penalty for unsupported transitions among the retained reverse paths. The S1 corrected edge uses the same fitting median correction as V13.1 and an interval from the 90th percentile of fitting leave-one-out absolute residuals. Absolute hypotheses use compatible starts and at most five lumbar identities in B2–B4. They can end before L1 or start above L5.
- B4 proposes levels for remaining original clusters near observed numbered positions. Reject an ambiguous boundary, mixed measured extent, insufficient evidence or an out-of-scope location. Conservative labels must agree across plausible hypotheses. The separate best-estimate layer can use the top hypothesis with uncertainty explicitly marked.

### 2.2 Setup

| Arm | Method |
| --- | --- |
| B0 | Verified V13.1 B1 anchor correction only |
| V13.1 | Archived S1 and SAP joint research comparator. Its original selection was J0 |
| B1 | Gap-aware association of the dominant independent track |
| B2 | Weighted consensus with the five-identity constraint |
| B3 | B2 plus reverse association verification |
| B4 | B3 plus level propagation onto original clusters |
| B4/best | B4 top meaningful hypothesis with uncertainty flags |
| B4 ablations | Unbounded observed span, ordinary voting, TP, SAP, TP/SAP, individual tracks |

Two conservative margins, 0.25 and 0.65, are compared during calibration. The ordering prioritizes the engineering gates and gain over the same input's B0 with strict and 75% counts preserved, then correct target points minus wrong points and 250 per systematic shift. It records leave-one-calibration-anatomy-out choices. The fitting diagnostic recomputes spacing, offsets and anchor bias without the evaluated fitting anatomy.

```bash
sbatch --job-name=sg-v132-benchmark hpg/jobs/stage1_landmark_v132_benchmark.sbatch "$project" "$out"
sbatch "${opts[@]}" "$cpu" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v132_diagnose "$root" "$out"
```

### 2.3 Results

**Calibration gates passed for R2/B4 at margin 0.25.** The benchmark selected and sealed this setting before reading the retrospective references.

| R2 calibration method | Correct / assigned / qualified target points | Numbered strict | Correct L5 |
| --- | ---: | ---: | ---: |
| B0 | 3,844 / 4,407 / 6,268 | 55/84 | 3/4 |
| B1 · 0.25 | 1,581 / 1,589 / 6,268 | 14/84 | 3/4 |
| B2 · 0.25 | 4,929 / 4,949 / 6,268 | 65/84 | 4/4 |
| B3 · 0.25 | 5,157 / 5,177 / 6,268 | 71/84 | 4/4 |
| B4 · 0.25 | 5,997 / 6,046 / 6,268 | 82/84 | 4/4 |
| B4 · 0.65 | 5,966 / 6,015 / 6,268 | 80/84 | 4/4 |

The selected setting reached 95.7% correct overall and 99.2% correct among assigned target points with no systematic shift. All four leave-one-calibration-anatomy-out selections chose R2/B4. Removing s0885 selected margin 0.65. The others retained 0.25.

Fitting-side leave-one-out transferred the R2 policy to J0 because fitting R2 memberships were unavailable. With the evaluated anatomy removed from spacing, family offsets and anchor statistics, B4 scored 15,396/18,328 target points (84.0%) versus 12,495/18,328 (68.2%) for B0. B4 was correct on 15,396/15,961 assigned target points (96.5%), reached 244/285 numbered strict structures versus 191/285, and identified 13/16 L5 starts. These cases contributed archived fitting data to earlier upstream models.

### 2.4 Reading it

- An agreement of track positions is relative evidence. The sacral hypothesis supplies the absolute identity.
- A latent missing position receives zero measured vertices. Several original clusters may be assigned the same level without modifying their memberships.

### 2.5 Files

| File | Contents |
| --- | --- |
| `calibration.json` and `selection.json` | Per-anatomy calibration metrics, sensitivity and configuration hashes |
| `fitting_leave_one_out.json` | Fitting-side held-anatomy diagnostic |
| `actor_freeze.json`, `actor/s*.json` | Sealed labels, independent tracks, evidence, gaps, duplicates and forward/reverse hypotheses |

## 3. Retrospective comparison — does consensus improve final labels?

`stage1_landmark_v132_evaluate.py` scores levels, joint classes, V8 structures and mutually exclusive unassigned-point reasons on the original measurement arrays.

**Criterion.** Meet all four preregistered targets and improve meaningfully over anchor correction only. Record the comparison on the development-exposed cohort and retain the calibration choice.

### 3.1 Method

- Use all 14,083 qualified retrospective target points including abstentions. Keep 48,624 qualified owner points as the historical comparator. A correct level alone may hold when predicted part or instance is incorrect.
- Use one-to-one V8 matches at 85% qualified purity and 50% and 75% coverage. Count correct part and level, correct part/instance/level, per-part recovery and conditional numbering on frozen matches.
- A V13.2 systematic shift is a nonzero signed error affecting at least 65% of assigned target vertices and at least two qualifying levels on an informative anatomy. Retain the historical owner-domain shift definition separately.
- Evaluate induced label transitions, slot correspondence, latent gaps and duplicate suppression against qualified support. A latent gap requires consistent evidence on both sides. Unscorable hypotheses stay outside the verified success count.
- Bootstrap matched anatomy IDs 10,000 times with seed 6132. Compare aggregate and anatomy-macro measurements separately.

### 3.2 Setup

Benchmark job `54576257` completed selection and actor sealing. Job `54576773` completed scoring and both final audits. The evaluator-only Perfect intervention needed an unassigned-reason correction, recorded in `evaluator_repair.json`. The original selection receipt and actor seal were retained. No retrospective rankings enter configuration. Actor points and memberships are the same through all numbering arms.

### 3.3 Results

**Greater coverage and strict recovery. The advancement gate failed.** The table uses the common retrospective mask for each frozen input. V13.1 is the archived SAP joint procedure with the original J0 selection retained.

| Input | Method | Target correct / assigned | Numbered strict | Numbered at 75% | Correct L5 |
| --- | --- | ---: | ---: | ---: | ---: |
| A0 | V13.1 | 7,194/9,082 | 119/239 | 109/239 | 10/12 |
| A0 | B0 | 7,804/9,677 | 128/239 | 120/239 | 9/12 |
| A0 | B1 | 1,213/2,122 | 14/239 | 11/239 | 3/12 |
| A0 | B2 | 6,994/7,267 | 118/239 | 107/239 | 8/12 |
| A0 | B3 | 6,682/8,149 | 109/239 | 96/239 | 8/12 |
| A0 | B4 | 7,867/9,555 | 128/239 | 114/239 | 9/12 |
| A0 | B4/best | 10,274/12,080 | 169/239 | 153/239 | 11/12 |
| J0 | V13.1 | 6,276/9,446 | 105/239 | 100/239 | 6/12 |
| J0 | B0 | 8,904/9,899 | 139/239 | 129/239 | 8/12 |
| J0 | B1 | 2,374/3,107 | 29/239 | 25/239 | 3/12 |
| J0 | B2 | 8,296/10,707 | 139/239 | 130/239 | 8/12 |
| J0 | B3 | 8,569/10,995 | 144/239 | 135/239 | 8/12 |
| J0 | B4 | 9,727/12,260 | 162/239 | 150/239 | 8/12 |
| J0 | B4/best | 9,727/12,260 | 162/239 | 150/239 | 8/12 |
| JH | V13.1 | 5,849/9,814 | 93/239 | 89/239 | 8/12 |
| JH | B0 | 9,656/10,659 | 155/239 | 150/239 | 9/12 |
| JH | B1 | 2,654/3,431 | 29/239 | 27/239 | 6/12 |
| JH | B2 | 8,337/9,676 | 140/239 | 133/239 | 9/12 |
| JH | B3 | 8,500/9,864 | 143/239 | 136/239 | 9/12 |
| JH | B4 | 9,498/11,423 | 159/239 | 150/239 | 9/12 |
| JH | B4/best | 10,388/12,586 | 172/239 | 162/239 | 10/12 |
| R2 | V13.1 | 6,208/8,650 | 103/239 | 99/239 | 6/12 |
| R2 | B0 | 7,650/8,534 | 132/239 | 120/239 | 7/12 |
| R2 | B1 | 2,901/3,272 | 33/239 | 28/239 | 6/12 |
| R2 | B2 | 8,293/10,136 | 141/239 | 131/239 | 8/12 |
| R2 | B3 | 8,614/10,457 | 144/239 | 134/239 | 8/12 |
| R2 | B4 | 9,830/12,294 | 166/239 | 152/239 | 8/12 |
| R2 | B4/best | 9,940/12,500 | 167/239 | 153/239 | 8/12 |

| Locked R2 ablation | Target correct / assigned | Strict / at 75% | Exact observed chain |
| --- | ---: | ---: | ---: |
| B4 | 9,830/12,294 | 166/239 and 152/239 | 7/12 |
| B4/unbounded | 7,426/10,965 | 115/239 and 107/239 | 4/12 |
| B4/ordinary | 9,628/12,059 | 163/239 and 151/239 | 7/12 |
| B4/TP | 7,342/9,106 | 133/239 and 124/239 | 6/12 |
| B4/SAP | 5,574/8,148 | 97/239 and 92/239 | 1/12 |
| B4/TP-SAP | 9,575/11,350 | 162/239 and 148/239 | 7/12 |

| Predicted part, locked R2/B4 | Strict numbered | Numbered at 75% |
| --- | ---: | ---: |
| TP | 84/112 | 77/112 |
| SAP | 46/72 | 43/72 |
| SP | 36/55 | 32/55 |

| Reference level, locked R2/B4 | Correct | Assigned | Qualified |
| --- | ---: | ---: | ---: |
| L1 | 851 | 1,489 | 1,622 |
| L2 | 1,831 | 2,562 | 2,960 |
| L3 | 2,548 | 3,183 | 3,611 |
| L4 | 2,257 | 2,690 | 2,838 |
| L5 | 2,343 | 2,370 | 3,052 |

| Anatomy, locked R2/B4 | Correct / assigned / qualified target points | Numbered strict | Incorrect level |
| --- | ---: | ---: | ---: |
| s0344 | 4/1,211/1,462 | 0/23 | 1,207 |
| s0727 | 443/488/765 | 11/17 | 45 |
| s0912 | 1,246/1,247/1,310 | 20/21 | 1 |
| s0963 | 919/924/1,056 | 19/20 | 5 |
| s0965 | 905/906/942 | 22/22 | 1 |
| s1233 | 775/1,144/1,443 | 11/23 | 369 |
| s1287 | 870/890/904 | 15/17 | 20 |
| s1372 | 84/812/1,168 | 1/19 | 728 |
| s1383 | 1,635/1,647/1,715 | 20/21 | 12 |
| s1387 | 1,335/1,340/1,412 | 18/20 | 5 |
| s1395 | 634/704/916 | 11/17 | 70 |
| s1404 | 980/981/990 | 18/19 | 1 |

### 3.4 Reading it

- Locked R2/B4 assigned 12,294/14,083 qualified target points (87.3%), with 2,464 incorrect and 1,789 unassigned. Among the incorrect assignments, 2,142 were one level away and 322 were farther. Correct part and level held on 9,704/14,083 points. Correct part, strict-matched instance and level held on 9,239/14,083. Numbering conditional on frozen recovery was 166/217 strict and 152/200 at 75% coverage.
- Relative ordering was 1,352/1,616 (83.7%), compared with 1,347/1,616 (83.4%) for R2/B0. Same-vertebra association was 292/333 (87.7%) versus 296/333 (88.9%). The exact observed chain held on 7/12 anatomies. Relative association improved over the single-track B1 baseline, whose pair metric includes recovered structures outside its one supporting track. The relative gain over anchor correction alone is small and same-level association is slightly lower.
- On R2, consensus and propagation recovered 19 correctly numbered anatomy-level positions over B1 and lost five, with eight correct positions beyond the union of the five individual-track predictions. The relative position audit found 12 new supported positions. Among suppressed duplicate hypotheses, six matched the same qualified owner, one joined different qualified owners and 109 lacked enough qualified evidence. No latent gap was emitted by the locked R2/B4 on the retrospective scans. Partial support within an observed consensus position and an entirely latent gap are different outcomes.
- The five-level constraint increased R2 correct target labels from 7,426 to 9,830 and reduced systematic shifts from 3/10 to 1/12. The paired transition gained 1,692 formerly unnumbered correct points and corrected 2,910 incorrect points. It also damaged 2,198 previously correct assignments compared with the unbounded ablation.
- Reverse verification on R2 increased correct target labels by 321 and strict recovery by three versus B2. No previously correct R2 B2 point was damaged. The effect varied by frozen input. Ordinary voting on R2 yielded 9,628 correct target points versus 9,830 with weighting, while ordinary voting on A0 performed better than the weighted A0 procedure.
- Propagation assigned 1,837 additional target points on R2, with 1,216 correct and 621 wrong, while preserving all 8,614 B3 correct assignments. It reduced unassigned points from 3,626/14,083 (25.7%) to 1,789/14,083 (12.7%). One rescued point belonged to an eligible fragmented reference. The best-estimate layer assigned another 206 points, of which 110 were correct and 96 wrong.
- Relative to R2/B0, B4 preserved 5,823 previously correct target points, damaged 1,827, recovered 4,000 previously unnumbered correct points and corrected seven wrong levels. The paired anatomy-macro improvement in overall target accuracy was +20.3 percentage points, with a 95% interval of −12.1 to +52.7. The strict anatomy-macro gain was +17.6 points, with a 95% interval of −14.3 to +48.9. Coverage increased by +30.2 anatomy-macro percentage points with a 95% interval of +6.3 to +56.5.
- R2/B4 had the highest correct target-point count of the principal conservative B4 inputs. The strongest B0 still had higher assigned-only accuracy. The retrospectively strongest best-estimate total was JH with 10,388/14,083 correct, at 10,388/12,586 assigned-only. The calibration choice remains R2/B4.

### 3.5 Files

| File | Contents |
| --- | --- |
| `retrospective.json` | Scores, per-level and per-class counts, assignment transitions, consensus audit and paired intervals |
| `levels_per_anatomy.csv` | Case-level denominators and counts |

## 4. Oracles, remaining evidence and perturbations

**Criterion.** Separate recoverable numbering errors from evidence unavailable in frozen clusters. Check the stability of surviving measured assignments under development-side removal and perturbation.

### 4.1 Method

Oracle A supplies the qualified Sacrum edge. Start supplies the first supported measured identity on the actor membership. C supplies anonymous qualified memberships, and AC combines C and A. Relative supplies qualified measured same-owner associations under anonymous observed groups. Perfect assigns the majority supported target level to each original cluster. All interventions are evaluator-only. Oracle C and AC have reduced measured membership support.

Perturbations use the selected input and B4 on fitting/calibration. Remove an isolated TP, SAP or SP, a family or side, one or several tracks at an internal level, or observations at either boundary. Compare with a duplicate hypothesis or restored existing caudal/cranial outlier. Test ±4 mm, ±8 mm, and a one-spacing caudal anchor displacement with the underlying tracks unchanged. A local descriptor-only displacement tests unequal spacing without adding measured vertices.

### 4.2 Setup

Job `54576724` runs the independent diagnose command in §2.2 and saves the per-case changes on the same frozen fitting/calibration anatomy roles. Oracles are scored after the actor seal.

### 4.3 Results

**Both anchoring and relative association leave recoverable errors.** All quantities in the table use the same 14,083 qualified target denominator. C and AC can label only qualified reference memberships.

| Offline intervention, R2 | Correct / assigned target points | Strict numbered | Numbered at 75% |
| --- | ---: | ---: | ---: |
| A | 11,256/12,532 | 189/239 | 175/239 |
| Start | 11,508/12,460 | 195/239 | 181/239 |
| C | 11,319/11,319 | 193/239 | 193/239 |
| AC | 11,796/13,027 | 203/239 | 203/239 |
| Relative | 12,393/13,182 | 209/239 | 194/239 |
| Perfect | 13,241/13,468 | 217/239 | 200/239 |

| Primary reason for unassigned qualified target point, R2/B4 | Count |
| --- | ---: |
| ambiguous boundary | 381 |
| competing shift | 0 |
| insufficient evidence | 0 |
| mixed level | 0 |
| no absolute start | 0 |
| no frozen cluster membership | 615 |
| outside scope | 250 |
| rejected propagation | 543 |
| rejected sequence | 0 |

### 4.4 Reading it

- Perfect cluster-level R2 assignment would recover 13,241/14,083 target points (94.0%) and all 217 previously recovered strict structures. Relative association raised strict numbering to 209/239. Supplying the first level raised it to 195/239. Freezing or retraining clustering alone would leave substantial labeling error.
- Of B4's 4,253 points without a correct level, 615 lack frozen membership and 227 more remain incorrect at the perfect single-level ceiling. Up to 3,411 level errors or abstentions are recoverable within the existing membership scope under the offline majority intervention.
- Across 19 informative fitting/calibration cases, individually removing TP, SAP or SP changed zero surviving numbered cluster labels and caused zero global shifts. Respectively 18, 2 and 11 surviving observations lost a label. Removing all tracks at an internal position changed 16 surviving labels, lost 52 and triggered zero complete shifts. Removing all observations near the first position shifted the retained sequence in 3/19 cases and collapsed 1/19.
- A complete one-spacing caudal anchor displacement changed 326 surviving labels and lost 72 across 19 cases. The complete-shift test requires every compared label to remain assigned, and partial shifts plus abstentions can still be substantial. ±4 mm changes produced zero wrong retained label changes and up to two collapses depending on direction. Duplicate and restored existing-outlier perturbations changed zero numbered labels in their scorable cases.
- The fitting-residual interval contains 10/12 retrospective R2 reference edges. Median absolute edge error is 4.98 mm. The procedure identified the first represented identity on 8/12. A wrong absolute start can survive local and cross-track agreement. Redundancy limits some missing-observation errors without making the majority an absolute anchor.

### 4.5 Files

| File | Contents |
| --- | --- |
| `evaluator_oracles.json` | Separate offline interventions with per-anatomy numbering |
| `robustness.json` | Removed, reassigned, unchanged and shifted labels on development evidence |

## 5. Exact measured review and decision

**Criterion.** Preserve every original XYZ, index and membership. Check physically separated actor and evaluator products in native Chromium WebGL.

### 5.1 Method

The indexed viewer displays each calibration and retrospective anatomy from its measured cloud. It overlays the original clusters, five independent tracks, consensus position support and missing tracks, both directions, corrected Sacrum and the conservative, best-estimate and propagated labels. The evaluator includes qualified levels, observability and Oracle comparisons.

Map flags use bit 1 for a duplicate, bit 2 for an outlier, bit 4 for propagation, bit 8 for outside scope, bit 16 for best-estimate map provenance and bit 32 for an uncertain level emitted in the best-estimate map. Numerical files preserve the original predicted semantic part and cluster ID.

### 5.2 Setup

```bash
sbatch --job-name=sg-v132-review hpg/jobs/stage1_landmark_v132_review.sbatch "$project" "$out"
sbatch "${opts[@]}" "$cpu" "$runtime" -m experiments.multi_anatomy.stage1_model_b_v13_2.package_review "$out"
```

### 5.3 Results

**All export and native-browser checks passed.** Job `54576775` verified 210,962 vertices over 16 anatomies and 1,344 round-trip NPZ, CSV and PLY files. Both indexed pages expose 68 views per anatomy. Native Chromium WebGL with SwiftShader verified both actor and evaluator roles on s0885 and s0344, including indexed loading, exact coordinates and indices, point and position inspection, method and layer switching, rotation, pan and zoom. The full landmark suite passed 260 tests. The actor contains no reference arrays.

The s0344 replay shows the observed systematic one-level error, with 4/1,462 correct qualified target labels despite 1,211 assignments. The calibration replay s0885 and the full s0963 retrospective page provide contrasting measured review cases.

### 5.4 Reading it

- Keep the anatomical cluster memberships frozen as research inputs. Withhold an end-to-end numbering freeze. The experiment did not establish a need for generic clustering retraining.
- The largest recoverable error is level association, with a measurable contribution from absolute anchoring. The limited measured evidence cases in §1 remain unresolved under the authorized no-acquisition scope.
- Before Phase 1 acceptance, lock a candidate and obtain independent confirmation with sufficient target coverage, correct starting levels and controlled shifts. Research-owner approval remains necessary. The twelve retrospective cases have previous development exposure.
- Phase 1 remains open. Phase 2 is outside scope. Clinical validation is `NOT_ESTABLISHED`.

### 5.5 Files

| File | Contents |
| --- | --- |
| `review/actor/index_actor.html`, `review/evaluator/index.html` | Separate indexed WebGL review of measured points |
| `review/maps/` | Exact-index numerical maps in NPZ, CSV and PLY |
| `review/review_manifest.json`, `review/browser_*.json` | Geometry, role isolation and native Chromium receipts |
| `MODEL_B_V13_2_REVIEW.zip`, `.zip.sha256` | Verified archive and outer SHA-256 |

```powershell
scp "vinhnguyen1@hpg.rc.ufl.edu:/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v13-2-20261207/MODEL_B_V13_2_REVIEW.zip" "$env:USERPROFILE\Downloads\MODEL_B_V13_2_REVIEW.zip"
```
