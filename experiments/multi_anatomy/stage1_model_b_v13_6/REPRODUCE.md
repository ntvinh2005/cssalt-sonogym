# Reproduce V13.6 on HiPerGator

The V13.4-B and V13.5-A releases carry the frozen input descriptors, memberships, masks, and rankers.
Use the V13.6 checkout and launch no more than four simultaneous CPU workers.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
previous="$root/stage1-model-b-v13-5a-20261208"
data="$root/stage1-model-b-v13-4b-20261208"
out="$root/stage1-model-b-v13-6-20261208"
runtime="$project-runtime"
cd "$out/checkout"
entry=workflows.multi_anatomy.stage1_landmark_v136_run
runner=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
job=hpg/jobs/stage1_landmark_v136_fold.sbatch
common=(--parsable --account=anest-dept --qos=anest-dept-b --cpus-per-task=1 --mem=6G)
bash "$runner" "$runtime" -m "$entry" pilot "$data" "$previous" "$out"
folds=$(sbatch --parsable --output="$out/frozen-%A-%a.log" "$job" "$runtime" frozen "$data" "$previous" "$out")
sbatch "${common[@]}" --dependency="afterok:$folds" --time=00:05:00 --output="$out/gate-%j.log" \
  "$runner" "$runtime" -m "$entry" gate "$data" "$previous" "$out"
```

After the gate receipt appears, submit conditional G4 only if its authorization is true.

```bash
python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["authorized"])' "$out/retrain_gate.json" &&
sbatch --parsable --output="$out/ranked-%A-%a.log" "$job" "$runtime" retrain "$data" "$previous" "$out"
```

After the gate and any authorized refit finish, lock the development selection before opening the historical roles.

```bash
sbatch "${common[@]}" --time=00:12:00 --output="$out/historical-%j.log" "$runner" "$runtime" \
  -m "$entry" historical "$data" "$previous" "$out"
```

After historical evaluation, run evaluator-only legacy-option diagnostics, export measured maps and score regression tests. Reproduce the human-readable tables from the sealed receipts using the summary script. Package after reports and review are present.

```bash
module=experiments.multi_anatomy.stage1_model_b_v13_6
bash "$runner" "$runtime" -m "$module.trace" "$data" "$previous" "$out"
bash "$runner" "$runtime" -m "$module.summarize" "$out" "$out/tables.md" \
  docs/research/PHASE1_MODEL_B_V13_6_PER_ANATOMY.md
bash "$runner" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$out/regression.txt" 2>&1
sbatch "${common[@]}" --time=00:20:00 --output="$out/review-%j.log" "$runner" "$runtime" \
  -m "$module.review" "$data" "$out"
# Submit after the review job and both reports finish.
sbatch "${common[@]}" --time=00:20:00 --output="$out/package-%j.log" "$runner" "$runtime" \
  -m "$module.package" "$out"
```

Open `review/actor/index_actor.html` or `review/evaluator/index.html` after extraction. Verify the ZIP with its SHA-256 sidecar. The member hashes are inside `SHA256SUMS`.
