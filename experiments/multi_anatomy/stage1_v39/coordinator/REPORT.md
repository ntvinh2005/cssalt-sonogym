# Geometric laterality and confirmation inventory

V39 tests geometric side repair on frozen V34 observations and inventories external confirmation options. Actor-only laterality uses two complete-lane partitions of the original measured echoes.

## Result

**Laterality yields a small development-set improvement. The official-history preservation gate remains unmet.**

| Step | Criterion | Measured | Verdict |
|---|---|---|---|
| Geometric side | Joint gain and historical safeguards | 23,316 / 28,138, +44 and 0 incumbent bins lost | Positive development evidence, no promotion |
| Confirmation | Verified unexposed patient identity and coverage | 12 simulator metadata candidates, no independent annotated real cohort | Provisional reserve |

## 1. Geometric laterality — do whole-lane witnesses support safe side changes?

Run `laterality.py` using `laterality.sbatch`.

**Criterion.** A positive paired joint difference, preserved support and anchor, and the original correctness safeguards, including 99% per reference cohort and domain.

### 1.0 Quantities

| Quantity | Definition | Source |
|---|---|---|
| Joint | Matched fixed bin with correct part, side and owner when lumbar, part when outside lumbar | V29 `compare_fixed` |
| Counts gained/damaged | Fixed-domain joint-label changes from V34 incumbent | V39 scorer |
| Side ceiling | Evaluator corrects side on measured support with incumbent part and level | V39 scorer |

### 1.1 Method

- Keep all original geometry, membership, part, level and Sacrum records. Use the sealed E0 raw echo, frame, lane and fused correspondence.
- Split even and odd whole raster lanes. Require 12 echoes, three frames, and 90% part consensus to form a component center. Interpolate between measured spinous-process (SP) centers spaced 8–55 mm apart.
- Require both groups to agree on side with a 4 mm signed margin and their transverse midlines to agree within 4 mm. The fill arm changes only unresolved side.
- Bilateral replacement requires the same mutually compatible opposing component in both lane sets, with up to 12 mm longitudinal difference, 12 mm depth difference, 12–90 mm transverse separation and midpoint within 6 mm of the SP midline.
- Report pooled, macro and 10,000 paired anatomy bootstraps, seed 3904. Lane partitions share the same underlying acquisition and detector.

### 1.2 Setup

| Input | Path or identifier |
|---|---|
| Slurm | 56183356, `COMPLETED 0:0`, 68 s, 1 CPU, 8 GB, no GPU |
| V34 | `/orange/lampotan/shared/vinhnguyen1/sonogym-v34/repair/actors` |
| Preservation controls | `/orange/lampotan/shared/vinhnguyen1/sonogym-v32/inventory` |
| Evaluation | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/stage1-model-b-v17-20261211/evaluation` |
| Source SHA-256 | `fb6a7e623c52278a5ab2dd2bf252e0211aa269d0f654f03f118d6480e8be471f` |
| Output | `artifacts/stage1-v39/coordinator/laterality` |

```bash
sbatch --partition=hpg-dev,hpg-default experiments/multi_anatomy/stage1_v39/coordinator/laterality.sbatch
```

All 44 anatomies, 28,138 lumbar bins and 82,788 full bins were retained at 2 mm. Three synthetic regression fixtures passed.

### 1.3 Results

| Arm | Correct / 28,138 | Pooled change in pp [paired 95% CI] | Anatomy macro | Weakest quartile | Improved / deteriorated | Gains / damage |
|---|---:|---:|---:|---:|---:|---:|
| V34 incumbent | 23,272 | Reference | 81.44% | 47.47% | 0 / 0 | 0 / 0 |
| Lane-supported unresolved fill | 23,307 | +0.124 [+0.011, +0.295] | 81.63% | 48.00% | 4 / 0 | 35 / 0 |
| Bilateral replacement | 23,316 | +0.156 [+0.011, +0.340] | 81.60% | 47.78% | 4 / 0 | 44 / 0 |
| Perfect-side oracle | 23,919 | +2.299 [+1.035, +3.967] | 84.55% | 54.59% | 18 / 0 | 647 / 0 |

**Verdict.** Bilateral replacement yields a small paired development gain. Official-history lumbar correctness preservation is 96.94%, 98.12% and 96.39% in D28, calibration and retrospective cohorts. The simultaneous preservation and 85% milestone both fail.

### 1.4 Reading it

- Bilateral replacement gains 17 of 99 side-only errors at s0461. Fill gains 18 of 149 at s1029, where the bilateral rule makes no edits.
- Two anatomies remain below 20% joint correctness and the worst remains zero. Measured support, part labels, levels and Sacrum remain unchanged across side arms.
- Historical comparisons from archived CSVs are V29 Selected A1 22,375 / 28,138, V30 E0 S1 23,220 / 28,138 and V31 B0-12 consensus 21,729 / 28,138. Their other anatomical assignments differ. In the separate eight-case V34 pilot, archived robot-transverse evidence gained eight bins, raising 4,576 / 5,020 to 4,584 / 5,020.
- Even perfect side has insufficient capacity for 90% with the current level and part assignments.

### 1.5 Files

| File | Contents |
|---|---|
| [laterality.py](laterality.py) | Actor and evaluator |
| [test_laterality.py](test_laterality.py) | Bracketing, lane agreement and disagreement tests |
| [evidence/laterality_per_anatomy.csv](evidence/laterality_per_anatomy.csv) | Fixed-domain outcomes |
| [evidence/laterality_summary.json](evidence/laterality_summary.json) | Paired intervals and preservation |
| [s0461 measured vs fixed bins](evidence/s0461_laterality.png) | Frozen and corrected side on measured geometry, with a separate evaluator panel |

## 2. Confirmation inventory — which studies can be kept sealed?

Run `inventory.py` using `inventory.sbatch`.

**Criterion.** Confirmation requires verified patient separation from earlier fitting, visualization, evaluation and selection, plus qualified acquisition and reference coverage.

### 2.1 Method

Combine canonical anatomy mentions from tracked history with archive filenames and the known V4 cohort and screening manifests. Conservatively exclude exposed or named IDs. Rank metadata reservations by SHA-256 of a fixed seed and study ID after requiring adult age and one of abdomen, pelvis or polytrauma in the study description.

### 2.2 Setup

| Input | Path or identifier |
|---|---|
| TotalSegmentator v2.0.1 | V4 sibling `artifacts/model-a-v4/provenance/full_v201_index.json` |
| V4 cohorts and screening | Same sibling `cohort.json` and `provenance/anatomy_inventory.json` |
| Other exposures | Blue project `artifacts` and Orange archive directories matching `sonogym-v[0-9]*` |
| Real V10 | Canonical Cavalcanti `cohort_manifest.csv`, `annotation_inventory.csv`, `metrics_per_scan.csv` |
| Slurm | 56183549 failed through an incompatible hash API, corrected retry 56183929 completed in 3 s on 1 CPU |
| Seed | `sonogym-v39-confirmation-metadata-v1` |

```bash
sbatch --partition=hpg-dev,hpg-default experiments/multi_anatomy/stage1_v39/coordinator/inventory.sbatch
```

### 2.3 Results

The audit scanned 3,237 tracked text blobs and visited 5,292 archive directories. It excludes 237 / 1,228 TotalSegmentator study IDs conservatively. Of 991 remaining IDs, 472 pass the high-level metadata filter. Twelve are reserved unopened. The shortlist digest is `7960d7c5b7bea13926b3879200ea8778cfbbe98b3860b8ee6e12110ce3357acc`.

Cavalcanti V10 cohort records cover nine annotated subjects and 18 candidate scans. The scoring inventory contains 17 bundles with 5,874 frames, from 11 robot and six handheld scans, including a robot engineering pilot. One handheld record is excluded with the same pilot subject. Ten scans reached the original 3D evaluation, five have unresolved image/pose correspondence and two other scored scans were outside its tracking scope.

**Verdict.** The simulation shortlist remains provisional. A disjoint annotated real confirmation cohort was unavailable within the audited set.

### 2.4 Reading it

- A historical mention is conservative exclusion evidence. Missing mentions leave unresolved patient aliases, external pretraining and untracked prior decisions.
- The new simulation shortlist remains metadata only. Exact CT asset, identity and blinded coverage checks must precede its use.
- The V10 cortical bands support surface localization. They do not establish qualified part, side or absolute level accuracy.

### 2.5 Files

| File | Contents |
|---|---|
| [inventory.py](inventory.py) | Metadata exposure scan |
| [evidence/confirmation_summary.json](evidence/confirmation_summary.json) | Counts, source refs and digests |
| `artifacts/stage1-v39/coordinator/inventory/confirmation_shortlist.json` | Local reserve IDs |
