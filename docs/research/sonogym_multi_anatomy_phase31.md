# Phase 3.1. Multi-anatomy dataset infrastructure

This experiment prepares adult lumbar CT subjects for SonoGym's existing ultrasound guidance task. The simulator acquisition is an infrastructure check using source geometry and patient-specific placement.

## Result

**The verified 102-case subset yielded 62 eligible adult lumbar cases and a sealed 8/2/2 patient split. All 12 split members passed static checks. All three development pilots recorded valid live simulator captures, and s0010 passed its live regression.**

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

The acquisition scripts and actual job submissions are in the campaign artifact directories.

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
- Only the development pilot receives new-subject smoke acquisitions. The expansion job checks the three pilot receipts before preparing the remaining sealed cohort.

### 2.2 Setup

| Item | Value |
|---|---|
| Probe image | 200 × 150 B-mode pixels, 0.5 mm sampling |
| Patient grid | 1.5 mm, RAS physical affine recorded in each package |
| Capture limits | 12 planned poses per new subject and 15 in the s1365 coverage repeat. Each movement allows 160 steps, with up to 3,600 steps per subject. |
| Achieved motion tolerance | 2 mm position and 6° angle |
| Projection audit tolerance | 0.0015 mm |
| Cluster allocation | `anest-dept`, up to four cores concurrently |
| Baseline | s0010 runtime patient package, frozen M1 and A4 not invoked |

```bash
bash REPRODUCE_PHASE31.sh smoke
bash REPRODUCE_PHASE31.sh expand
python -m workflows.multi_anatomy.cohort_audit \
    --study "$phase31_run/expansion" --packages "$dataset_cache/sonogym-phase31" \
    --humans "$sim_runtime/assets/data/HumanModels" --output "$phase31_run/COHORT_VALIDATION.json"
python -m workflows.multi_anatomy.review cohort \
    "$phase31_run/expansion/smoke" "$phase31_run/figures/pilot-bmode-comparison.png"
```

### 2.3 Results

The initial campaign reached one statically validated package before the time limit. The continuation reused that package and the sealed split. CPU conversion had a 20-minute allocation. Each simulator case had a separate 15-minute allocation and a 12-minute capture budget, with one job active at a time.

| Case | Conversion time | Valid frames | Maximum robot-base plane residual | Passing simulator job |
|---|---:|---:|---:|---:|
| s1082 | 97.87 s | 12 / 12 | 0.00008495 mm | 53763232 |
| s1365 | 63.82 s | 14 / 15 | 0.00006901 mm | 53764791 |
| s0058 | 44.39 s | 12 / 12 | 0.00007319 mm | 53763599 |
| s0010 legacy regression | Existing asset | 3 / 3 | 0.00005906 mm | 53760543 |

**Verdict: passed for the three development pilots and legacy regression.** All captured views met the existing projection audit. Each patient has longitudinal, transverse and oblique valid B-mode images. The 41 accepted image hashes were unique and had no exact matches in the 408 distinct audited earlier images. Offline projection placed both L4 and L5 within the imaging plane in 29 of the 38 valid new-anatomy frames. This supports use of the views for geometry review.

The original twelve-view s1365 schedule yielded 11 frames. One transverse waypoint stopped at 8.81° residual against the 6° tolerance. The repeat preserved the original waypoint sequence and added one central waypoint per view. The 12-frame minimum and motion tolerances stayed unchanged. It yielded 14 usable frames.

The passing simulator jobs used one L4 and four CPUs each. Their Slurm wall times were 1:55 for s1082, 2:00 for s1365, 2:11 for s0058 and 1:34 for s0010. The full logs also preserve the earlier setup failures and the coverage attempt. The shared initialization error was a reference to an old patient-list variable. The corrected loader counts the resolved USD paths.

After the pilot passed, CPU job 53765749 converted the remaining nine split members and rechecked every package checksum. It finished in 10:14 of its 35-minute allocation. The package paths resolve through the guidance loader for all 12 cases. All 12 passed the static CT and mesh checks and provide a blank annotation workspace. Three development cases have live loading and acquisition evidence. The other nine have static evidence. The validation and reserved test groups were used only for source integrity and asset compatibility checks.

The converted cache uses approximately 1.4 GiB on disk, including an interrupted output retained for provenance. Staged native inputs use 594 MiB. Successful simulator jobs peaked at 6.59 GiB of host RSS. The expansion batch reported 1.41 GiB peak RSS. Per-conversion process peaks reached 1.79 GiB. No campaign jobs remained queued or active after verification.

Continuation outputs are under `/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts/multi-anatomy-010738/resume-030921`. See `jobs.txt`, `submit.sh`, `finish_phase31.sh`, `PILOT_VALIDATION.json`, `COHORT_VALIDATION.json`, `SLURM_ACCOUNTING.psv` and `figures/`. The s1365 repeat schedule adds `--seed 2026124001 --supplement-center` to `python -m workflows.multi_anatomy.smoke schedule` and uses a separate output directory. All four MP4s decoded to the expected valid frame counts.

### 2.4 Reading it

- Target labels are blank by design. Converted packages provide native RAS L4/L5 meshes and an unannotated manifest.
- The capture and pose helpers are reused from the established simulator workflow. This experiment does not measure localization or cross-patient generalization.

### 2.5 Files

| File | Contents |
|---|---|
| `workflows/multi_anatomy/convert.py` | Resampling, acoustic conversion, meshes, contact arrays and geometry validation |
| `workflows/multi_anatomy/smoke.py` | Patient-specific capture schedule and independent projection audit |
| `workflows/multi_anatomy/cohort_audit.py` | Frozen split, package identities, loader paths, static receipts and live capture ledger |
| `workflows/multi_anatomy/review.py` | CT views, mesh overlays, acquired B-mode and optional decoded MP4 verification |
| `source/spinal_surgery/spinal_surgery/assets/guidance_patient.py` | Legacy and converted asset path resolution |

[SonoGym upstream](https://github.com/SonoGym/SonoGym) · [SonoGym asset archive](https://huggingface.co/datasets/yunkao/SonoGym_assets_models) · [TotalSegmentator v2.0.1 class map](https://github.com/wasserth/TotalSegmentator/blob/v2.0.1/totalsegmentator/map_to_binary.py)
