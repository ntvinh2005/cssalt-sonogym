# Reproduce V13.5-A on HiPerGator

Use the V13.5-A branch and the sealed V13.4-B artifact root. The fold array uses at most four CPU cores. Original measured arrays stay in the upstream artifact trees.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
source="$root/stage1-model-b-v13-4b-20261208"
out="$root/stage1-model-b-v13-5a-20261208"
runtime="$project-runtime"
cd "$out/checkout"
runner=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
common=(--parsable --account=anest-dept --qos=anest-dept-b --cpus-per-task=1)
bash "$runner" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v135a_run audit "$root" "$source" "$out"
folds=$(sbatch --parsable --output="$out/fold-%A-%a.log" hpg/jobs/stage1_landmark_v135a_fold.sbatch \
  "$runtime" "$root" "$source" "$out")
historical=$(sbatch "${common[@]}" --dependency="afterok:$folds" --mem=8G --time=00:35:00 \
  --output="$out/locked-%j.log" "$runner" "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v135a_run historical "$root" "$source" "$out")
baseline=$(sbatch "${common[@]}" --dependency="afterany:$folds" --mem=4G --time=00:12:00 \
  --output="$out/baseline-%j.log" "$runner" "$runtime" \
  -m experiments.multi_anatomy.stage1_model_b_v13_5a.verify_baseline "$root" "$source" "$out")
sbatch "${common[@]}" --dependency="afterok:$historical:$baseline" --mem=6G --time=00:20:00 \
  --output="$out/review-%j.log" "$runner" "$runtime" \
  -m experiments.multi_anatomy.stage1_model_b_v13_5a.review "$root" "$source" "$out"
sbatch --dependency="afterok:$historical:$baseline" --output="$out/tables-%j.log"   hpg/jobs/stage1_landmark_v135a_report.sbatch "$runtime" "$out"
sbatch "${common[@]}" --dependency="afterok:$folds" --mem=5G --time=00:15:00   --output="$out/extreme-%j.log" "$runner" "$runtime"   -m experiments.multi_anatomy.stage1_model_b_v13_5a.extreme_anchor "$source" "$out"
```

Run the following after the historical and baseline jobs succeed. Append the generated result tables to the scientific report, then package after the viewer job and regression tests finish.

```bash
bash "$runner" "$runtime" -m experiments.multi_anatomy.stage1_model_b_v13_5a.summarize "$out" \
  "$out/result_tables.md" docs/research/PHASE1_MODEL_B_V13_5A_PER_ANATOMY.md
bash "$runner" "$runtime" -m experiments.multi_anatomy.stage1_model_b_v13_5a.diagnostics "$out"
bash "$runner" "$runtime" -m experiments.multi_anatomy.stage1_model_b_v13_5a.scaling_plot "$out"
bash "$runner" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$out/regression.txt" 2>&1
sbatch "${common[@]}" --mem=6G --time=00:20:00 --output="$out/package-%j.log" "$runner" "$runtime" \
  -m experiments.multi_anatomy.stage1_model_b_v13_5a.package_review "$out"
```

The configuration is `protocol.json`. A completed inner prediction receipt is reusable within the same parent split. To retry a failed outer fold, pass `--array=N` to its job. The report states the jobs and code revision actually used. The actor and evaluator viewer entry points are `review/actor/index_actor.html` and `review/evaluator/index.html`. Verify the archive with its SHA-256 sidecar. The ZIP has a separate checksum inventory for extracted members.
