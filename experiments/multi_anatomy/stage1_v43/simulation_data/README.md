# Simulator observations and fitting supervision

The study uses the 44 tracked simulation anatomies from the sealed Model A V3
dataset and the five V40 anatomy folds. The starting Wide U-Net is the V42
scratch checkpoint. Its 28 source CT hashes and canonical L5 fingerprints are
disjoint from those of the 44 tracked anatomies. Patient alias linkage is
unavailable. The twelve reserve records are matched by metadata identity only.

## Inputs and coordinate convention

- Observation raster: normalized simulator B-mode, 200 axial samples by 150
  lateral samples, at 0.5 mm pitch. Every raster cell is observed in this dataset.
- Calibration: pixel centers `(column - 75) × 0.5` mm lateral and
  `row × 0.5` mm axial. The archived `origin` and columns 0 and 2 of
  `basis` project these displacements into scan coordinates in millimeters.
- Frame indices join images and calibrated poses in their original acquisition
  order. Lane IDs group observations from the same pass.
- The `Bank.actor` loader returns only B-mode, frame IDs, lane IDs and poses.
  `Bank.window` checks fitting or explicitly authorized validation role
  before loading supervision. The fitter should use the default `fit` role.
- A fixed first fitting-case archive check verifies that 64,510 projected
  points match the archived V42 raw coordinates exactly.

## Targets

The original depth target uses rows 0–199 for qualified cortical returns, 200
for NONE and -100 for unknown rays. Projected qualified cortical points are
fused at 1.5 mm using the archived representative selection. The Model A V2
evaluator transfers registered R2 semantics and owner evidence and excludes
conflicting or unqualified voxels. Each accepted semantic target is mapped
back through the original ray identity. Semantic codes 0–3 correspond to TP,
SAP, SP and Sacrum. Unqualified semantic labels map to -1. Anonymous relation
indices 1–5 provide same-instance supervision. Zero masks out unresolved
ownership, Sacrum and other structures. CT-derived references and labels stay
in the supervision and scoring paths.

## Reproduction

Run from the isolated V43 checkout using the campaign scheduler ledger.

```bash
source experiments/multi_anatomy/stage1_v43/simulation_data/environment.sh
"$python" -m "$sim_package.test_data"
sbatch experiments/multi_anatomy/stage1_v43/simulation_data/prepare.sbatch
```

After successful preparation, submit `reach.sbatch` with the lane dependency.
Preparation emits checked private per-case receipts and an aggregate
`prepare_summary.json`. The information diagnostic measures the first
predeclared fitting fold only, using up to 32 uniformly distributed frames
per anatomy and the exact hybrid peak selector. The 1 mm measured reference
support is reported both on the original supervised ray and with 2D physical
nearest-neighbor matching. The 2 mm fixed-bin support uses the same subsampled
frames and fused 2 mm voxels; it is distinct from the full-sweep joint metric.
Candidate admission is unthresholded for the reach diagnostics, while the
legacy control uses the archived 0.45 gate. Dense valid-grid reach indicates
geometric capacity. Candidate burden and probability mass at the reference
characterize how much evidence a decoder must filter.

Private data and run receipts belong under
`artifacts/stage1-v43/simulation_data`. Aggregate reports may be released
after coordinator review.
