# Phase 3.1. Multi-anatomy dataset infrastructure

This experiment prepares adult lumbar CT subjects for SonoGym's existing ultrasound guidance task. The simulator acquisition is an infrastructure check using source geometry and patient-specific placement.

## Result

**The verified 102-case subset yielded 62 eligible adult lumbar cases and a sealed 8/2/2 patient split.** Conversion and simulator completion are recorded by subject in the campaign's `FINAL_STATUS.txt`.

## 1. Source and patient identity — which cases can enter the cohort?

`workflows.multi_anatomy` verifies the download, inventories the archive, checks lumbar geometry and seals the split.

**Criterion.** Source size and MD5 match the official archive. The cohort consists of verified adult cases with compatible lower lumbar and posterior anatomy. Documented exposure and detected duplicate cases are excluded from all new partitions.

### 1.1 Method

- Use the official TotalSegmentator v2.0.1 102-case subset. The preferred v3.0.0 archive would take about 2.8 hours even at the fastest measured sample rate, before screening and simulation.
- Record CT and mask paths and SHA-256, native shape and affine, available vertebral levels, age when published, posterior geometry and eligibility reasons.
- Compare with the historical SonoGym package identities, CT hashes, cropped canonical L5 fingerprints and historical shape-access manifests. Retain documented exposure when an oblique historical asset lacks a comparable fingerprint.
- Screen L3 through S1 coverage, connected L4/L5, posterior element dimensions and skin coverage. The detailed checks and thresholds are implemented in `catalog.inspect_case`. Flag possible lateral or anterior field-of-view truncation separately.
- Deterministically split up to 12 eligible subjects, with eight development, two validation and two reserved test cases when supported. The three pilot subjects come from development and span the within-development posterior depth proxy.
- Identity checks cover known identifiers and exact usable fingerprints. No cross-release patient identifier is available to rule out all aliases.

### 1.2 Setup

| Item | Value |
|---|---|
| Verified release target | TotalSegmentator 2.0.1 subset, Zenodo record `10047263` |
| Archive | `Totalsegmentator_dataset_small_v201.zip`, 3,244,617,817 bytes |
| Published MD5 | `6b5524af4b15e6ba06ef2d700c0c73e0` |
| Source license | CC BY 4.0 |
| Full release reviewed | TotalSegmentator 3.0.0, Zenodo `22688904`, expected MD5 `0728beea76475e92cdb3160e228265d1` |
| Source cache | `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-data/TotalSegmentator/v2.0.1-subset-10047263` |
| Main and A4 ancestry | `bcfc05e7dae01a6fd03f3c2b8c4507bdbbdcc042`, fast-forwarded through A4 `1e2886235e46a68137b6a716c52d0460d6580307` |

```bash
bash workflows/multi_anatomy/fetch_source.sh 10047263 /approved/versioned/cache 4800
bash REPRODUCE_PHASE31.sh pilot
```

The acquisition scripts and actual job submissions are in the review package.

### 1.3 Results

| Source measure | Count |
|---|---:|
| Source cases inspected | 102 |
| Eligible under the frozen screening rules | 62 |
| Excluded | 40 |
| Documented historical exposure IDs | 106 |
| Comparable legacy CT hashes and L5 fingerprints | 12 and 61 |
| Selected development / validation / reserved test | 8 / 2 / 2 |

**Verdict: pass for the subset inventory and split.** Six source cases matched documented exposure and corresponding L5 fingerprints. Lower-lumbar coverage accounted for 31 exclusion flags. A subject may have several recorded flags.

The frozen pilot development subjects are `s1082`, `s1365`, and `s0058`. The sealed manifest with source fingerprints is `experiments/multi_anatomy/phase31_v201_split.json`.

### 1.4 Reading it

- TotalSegmentator anatomical masks and the derived generic acoustic fallback have different provenance. The source masks are not target annotations.
- Cases with unusual or unresolved geometry stay in the catalog with their exclusion reason.

### 1.5 Files

| File | Contents |
|---|---|
| `workflows/multi_anatomy/source.py` | Official archive checks, catalog indexing and selective extraction |
| `workflows/multi_anatomy/catalog.py` | CT screening, exposure audit and sealed split |

[TotalSegmentator subset, v2.0.1](https://zenodo.org/records/10047263) · [TotalSegmentator full v3.0.0](https://zenodo.org/records/22688904) · [Wasserthal et al., Radiology: Artificial Intelligence](https://pubs.rsna.org/doi/10.1148/ryai.230024)

## 2. Geometry and simulator — can SonoGym load and scan the converted packages?

`hpg/jobs/multi_anatomy_cpu.sbatch` stages and converts the selected cases. `hpg/jobs/multi_anatomy_smoke.sbatch` runs the unchanged ultrasound capture backend through its existing controller.

**Criterion.** The phase passes after all three pilot packages pass static alignment, load in the simulator and record at least 12 valid ultrasound views each across longitudinal, transverse and oblique views. The legacy patient path must remain functional.

### 2.1 Method

- Retain native CT and masks. Reorient to RAS and resample as needed to a shared 1.5 mm lattice with first-order CT interpolation and nearest-neighbor mask interpolation. Explicitly reject unresolved oblique native grids from this converter.
- Preserve the TotalSegmentator v2 anatomical IDs and the existing SonoGym acoustic remap. Use an inferred body boundary and the existing generic tissue class for unlabeled internal voxels. Record missing masks and overlapping labels.
- Derive posterior height and inward surface normals from the patient-specific CT occupancy. Generate body and collision surfaces in processed voxel units using the same occupancy. Verify mesh edge closure and the 0.5 occupancy isosurface. Body cuts at scan margins describe available CT coverage.
- Load converted patients through `patient.asset_packages`. Guidance still uses the historical filenames for the original patient. New guidance-only packages omit trajectory geometry and use a per-patient workspace. Rigid placement does not model physiological deformation.
- Acquire a deterministic geometry-guided scan without Stage 1 localization. Check actual achieved motion, recorded producer progression and contact as defined by the existing slicer. Audit CT-space and robot-base image-plane projections and summarize B-mode echoes near the offline projected first bone. Console and camera records remain separate from offline geometry.
- Only the development pilot receives smoke acquisitions. The expansion job checks the three pilot receipts before preparing the remaining sealed cohort.

### 2.2 Setup

| Item | Value |
|---|---|
| Probe image | 200 × 150 B-mode pixels, 0.5 mm sampling |
| Patient grid | 1.5 mm, RAS physical affine recorded in each package |
| Capture limits | 12 planned poses per new subject, 160 steps per bounded movement, 3,600 total steps per subject |
| Achieved motion tolerance | 2 mm position and 6° angle |
| Projection audit tolerance | 0.0015 mm |
| Cluster allocation | `anest-dept`, up to four cores concurrently |
| Baseline | s0010 runtime patient package, frozen M1 and A4 not invoked |

```bash
bash REPRODUCE_PHASE31.sh smoke
bash REPRODUCE_PHASE31.sh expand
```

### 2.3 Results

The CPU job sealed one new package, `s1082`, before the Slurm time limit. The package includes its native annotation workspace.

| Static conversion measure | s1082 |
|---|---:|
| Conversion runtime | 97.87 s |
| Peak process resident memory | 1,821,736 KiB |
| L4, L5 and body mesh occupancy error | 0.0 |
| Open mesh edges in L4, L5 and body | 0 |

**Verdict: partial.** The completed package passes static geometry checks. The campaign did not complete the three-subject simulator gate. Actual loading and acquisition receipts are reported separately in `FINAL_STATUS.txt`.

### 2.4 Reading it

- Target labels are blank by design. Converted packages provide native RAS L4/L5 meshes and an unannotated manifest.
- The capture and pose helpers are reused from the established simulator workflow. This experiment does not measure localization or cross-patient generalization.

### 2.5 Files

| File | Contents |
|---|---|
| `workflows/multi_anatomy/convert.py` | Resampling, acoustic conversion, meshes, contact arrays and geometry validation |
| `workflows/multi_anatomy/smoke.py` | Patient-specific capture schedule and independent projection audit |
| `workflows/multi_anatomy/review.py` | CT views, mesh overlays, acquired B-mode and optional decoded MP4 verification |
| `source/spinal_surgery/spinal_surgery/assets/guidance_patient.py` | Legacy and converted asset path resolution |

[SonoGym upstream](https://github.com/SonoGym/SonoGym) · [SonoGym asset archive](https://huggingface.co/datasets/yunkao/SonoGym_assets_models) · [TotalSegmentator v2.0.1 class map](https://github.com/wasserth/TotalSegmentator/blob/v2.0.1/totalsegmentator/map_to_binary.py)
