# Reproduce V13.4-B on the archived HiPerGator data

Use the experimental branch checkout and the pinned SonoGym runtime. The required preceding V10.1, V11.1, V12, V13 and V13.4-A artifacts must already exist in the root shown here. The case preparation reads frozen predictions, and it replays the targeted V12 graph and JH decoder on existing measured data. The numbered actor outputs and reference metrics are stored in separate directories.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
original="$root/stage1-model-b-v13-4a-20261207"
out="$root/stage1-model-b-v13-4b-20261208"
runtime="$project-runtime"
cd "$out/checkout"
runner=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
common=(--parsable --account=anest-dept --qos=anest-dept-b --cpus-per-task=1 --mem=6G)
first=$(sbatch "${common[@]}" --time=00:12:00 --output="$out/prep0-%j.log" "$runner" "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v134b_data prepare "$root" "$out" --shard 0)
second=$(sbatch "${common[@]}" --time=00:12:00 --output="$out/prep1-%j.log" "$runner" "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v134b_data prepare "$root" "$out" --shard 1)
replay=$(sbatch "${common[@]}" --time=00:12:00 --output="$out/replay-%j.log" "$runner" "$runtime" \
  experiments/multi_anatomy/stage1_model_b_v13_4b/replay_54593288.py "$root" "$original" "$out/replay")
inventory=$(sbatch --parsable --dependency="afterok:$first:$second" --output="$out/inventory-%j.log" \
  hpg/jobs/stage1_landmark_v134b_inventory.sbatch "$runtime" "$root" "$out")
reconciliation=$(sbatch "${common[@]}" --dependency="afterok:$inventory:$replay" --time=00:08:00 \
  --output="$out/reconcile-%j.log" "$runner" "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v134b_run reconcile "$root" "$out")
folds=$(sbatch --parsable --dependency="afterok:$reconciliation" --output="$out/fold-%A-%a.log" \
  hpg/jobs/stage1_landmark_v134b_fold.sbatch "$runtime" "$root" "$out")
locked=$(sbatch --parsable --dependency="afterok:$folds" --output="$out/locked-%j.log" \
  hpg/jobs/stage1_landmark_v134b_finalize.sbatch "$runtime" "$root" "$out")
sbatch --dependency="afterok:$locked" --output="$out/review-%j.log" \
  hpg/jobs/stage1_landmark_v134b_review.sbatch "$runtime" "$root" "$out"
```

The acquisition receipt audit is independent after the inventory job. Run it with the same runtime wrapper and `experiments/multi_anatomy/stage1_model_b_v13_4b/acquisition_audit.py "$root" "$out"`. The fold array uses four CPU cores in aggregate. Completed inner receipts are reusable with the same fold assignments. To retry only one fold, set `--array=N` on its Slurm submission. The finalization job accepts `select` and `evaluate_locked` as explicit stages. Run the package step after review, report and regression receipts exist.

```bash
sbatch "${common[@]}" --time=00:20:00 --output="$out/package-%j.log" "$runner" "$runtime" \
  -m experiments.multi_anatomy.stage1_model_b_v13_4b.package_review "$out"
```

Open `review/actor/index_actor.html` for the measured numbering views. The separate `review/evaluator/index.html` includes the Perfect and candidate-pool Oracles and qualified-reference overlays. Verify the archive with `sha256sum -c MODEL_B_V13_4B_REVIEW.zip.sha256` and its extracted payload with `sha256sum -c SHA256SUMS`.
