# Model B V17 execution

Run from the pinned SonoGym checkout. `ROOT` is the project artifact directory,
`OUT` is a fresh V17 result directory, and `RUNTIME` is the existing HiPerGator
CPU/CUDA runner environment. The four folds, all 44 development-exposed cases,
and frozen upstream checkpoints are selected from the sealed V3 archive.

Initialize the manifest before requesting GPU work.

```bash
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$RUNTIME" \
  -m workflows.multi_anatomy.stage1_landmark_v17 plan "$ROOT" "$OUT"
```

Submit the two one-GPU sets of outer folds. Submit the full-D28 fit with
`afterok` dependencies on both. Keep the combined allocation below the
project cap, including active Open OnDemand jobs.

```bash
sbatch --output="$OUT/train-%j.log" hpg/jobs/stage1_model_b_v17.sbatch \
  "$RUNTIME" "$ROOT" "$OUT" fold-0 fold-1
sbatch --output="$OUT/train-%j.log" hpg/jobs/stage1_model_b_v17.sbatch \
  "$RUNTIME" "$ROOT" "$OUT" fold-2 fold-3
sbatch --dependency=afterok:<outer-job-1>:<outer-job-2> \
  --output="$OUT/train-%j.log" hpg/jobs/stage1_model_b_v17.sbatch \
  "$RUNTIME" "$ROOT" "$OUT" final
```

The main training and geometry selection are sealed before held scoring. Each
fold fits 17 cases and validates on four other fitting-side cases. Model B
weight selection uses the equal average of macro F1 and strict recovery on A2.
The final recipe uses only the four inner results and trains all 28 fitting
anatomies. No full-D28 checkpoint scores D28 held cases. The appropriate
sealed Model A A2 upstream weights stay fixed. The E4 D0 branch preserves
archived geometry provenance and has the D0 lineage caveat.

Run the frozen and adapted actors once their checkpoints exist. Use the
corresponding `afterok` dependencies when submitting in advance.

```bash
sbatch --output="$OUT/cpu-%j.log" hpg/jobs/stage1_model_b_v17_cpu.sbatch \
  "$RUNTIME" "$ROOT" "$OUT" frozen fold-0 fold-1
sbatch --output="$OUT/cpu-%j.log" hpg/jobs/stage1_model_b_v17_cpu.sbatch \
  "$RUNTIME" "$ROOT" "$OUT" frozen fold-2 fold-3 final
```

E5 applies the existing family priors where the fitter has at least five
independent fitting anatomy observations. The Sacrum estimator uses the
existing robust correction with at least three eligible anatomy residuals.
The signed model reuses the archived regularization, temperature, extra-pair
mass, and confidence threshold. The existing S2 objective uses the original
penalty or its fixed 0.05 fallback and measures score scale on fitting cases.
Each S2 fitting candidate pool uses new geometric and signed parameters
calibrated with the candidate anatomy omitted.
Fewer than three independent fitting anatomy sources with usable pairs or
preferences retains the corresponding frozen model. All clustering settings,
H3 availability, measured admissibility and P2 policy stay fixed. D28
adaptation uses four omitted Model B predictions. Historical adaptation uses
28 Model B out-of-fold predictions. The archived B downstream-only control
uses its D28 upstream-omitted cases and is evaluated on the historical cohorts.

Submit two evaluation partitions after both actor jobs have exited successfully.
The evaluation process checks sealed actor hashes and matching ordered XYZ and
vertex indices. It uses the same fixed reference bins as Model A V3.

```bash
sbatch --output="$OUT/eval-%j.log" hpg/jobs/stage1_model_b_v17_cpu.sbatch \
  "$RUNTIME" "$ROOT" "$OUT" evaluation 0 2
sbatch --output="$OUT/eval-%j.log" hpg/jobs/stage1_model_b_v17_cpu.sbatch \
  "$RUNTIME" "$ROOT" "$OUT" evaluation 1 2
sbatch --output="$OUT/review-%j.log" hpg/jobs/stage1_model_b_v17_cpu.sbatch \
  "$RUNTIME" "$ROOT" "$OUT" review
```

The review dispatch runs the regression suite, the archived s0058 observation
update, the report, the existing calibrated Pipeline Replay export, Chromium
verification, and manifest-verified packaging. Open `viewer/index.html` after
extracting the ZIP. The E0/E1 actors and original B-mode atlas are reused
without resampling.

Promote only if E5 improves D28 full and lumbar fixed identity, the two historical
cohorts lose no correct bins on either fixed domain, shared physical correctness
preservation is at least 99% in each cohort, and no fixed lumbar case crosses
from at least 20% correct to below 20%. Report paired anatomy bootstrap
intervals regardless of the gate. The official R2/G0 method remains governed
by its own promotion requirements.
