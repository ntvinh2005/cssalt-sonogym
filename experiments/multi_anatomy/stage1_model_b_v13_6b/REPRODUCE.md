# Reproduce V13.6-B on HiPerGator

Use the archived V13.4-B measured descriptors, V13.5-A ranker and K50 manifests, and V13.6 source candidate pools. The new authorization is sealed separately from the unchanged V13.6 gate. The fold array uses four CPU cores in total.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
v134="$root/stage1-model-b-v13-4b-20261208"
v135="$root/stage1-model-b-v13-5a-20261208"
v136="$root/stage1-model-b-v13-6-20261208"
out="$root/stage1-model-b-v13-6b-20261208"
runtime="$project-runtime"
cd "$out/checkout"
run=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
entry=workflows.multi_anatomy.stage1_landmark_v136b_run
module=experiments.multi_anatomy.stage1_model_b_v13_6b
common=(--parsable --account=anest-dept --qos=anest-dept-b --cpus-per-task=1 --mem=6G)
bash "$run" "$runtime" -m "$entry" audit "$v134" "$v135" "$v136" "$out"
folds=$(sbatch --parsable --output="$out/fold-%A-%a.log" hpg/jobs/stage1_landmark_v136b_fold.sbatch \
  "$runtime" "$v134" "$v135" "$v136" "$out")
historical=$(sbatch "${common[@]}" --dependency="afterok:$folds" --time=00:15:00 \
  --output="$out/locked-%j.log" "$run" "$runtime" -m "$entry" historical "$v134" "$v135" "$v136" "$out")
sbatch "${common[@]}" --dependency="afterok:$historical" --time=00:15:00 \
  --output="$out/review-%j.log" "$run" "$runtime" -m "$module.review" "$v134" "$out"
```

After the historical job, reproduce both the data tables and the compact companion. Append the measured tables to the report. Package after the review and both Markdown reports are available.

```bash
bash "$run" "$runtime" -m "$module.summarize" "$out" "$out/tables.md" \
  docs/research/PHASE1_MODEL_B_V13_6B_PER_ANATOMY.md
bash "$run" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$out/regression.txt" 2>&1
sbatch "${common[@]}" --time=00:20:00 --output="$out/package-%j.log" "$run" "$runtime" -m "$module.package" "$out"
```

For a failed fold, rerun only its array index with the same configuration. Completed inner splits, measured candidate hypotheses and cross-fitted records have separate SHA-256 receipts. Measured validation actor maps are sealed before evaluator-only qualification. Synthetic variants are reconstructed from V13.5-A manifests and remain within their authorized parent folds. Open the actor and evaluator review indexes separately. Verify checksums using the archive sidecar and the extracted `SHA256SUMS` index.
