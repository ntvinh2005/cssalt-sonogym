# Reproduce V13.7 on HiPerGator

Use the frozen V13.4-B measured clouds and prior-fitting splits and the V13.5-A, V13.6 and V13.6-B numbered maps. The base commit is `997b352a78b8179913d573e9d52bb23e9f64d253`. Run at most four CPU tasks in aggregate under `anest-dept`.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
root="$project/artifacts"
out="$root/stage1-model-b-v13-7-20261208"
runtime="$project-runtime"
cd "$out/checkout"
run=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
mod=workflows.multi_anatomy.stage1_landmark_v137_run
review=experiments.multi_anatomy.stage1_model_b_v13_7
common=(--parsable --account=anest-dept --qos=anest-dept-b --cpus-per-task=1 --mem=6G)
single=$(sbatch --parsable --array=0-3%4 --job-name=sg-v137-single --output="$out/single-%A-%a.log" \
  hpg/jobs/stage1_landmark_v137.sbatch "$runtime" single "$root" "$out")
gate=$(sbatch "${common[@]}" --time=00:08:00 --dependency="afterok:$single" --output="$out/single-gate-%j.log" \
  "$run" "$runtime" -m "$mod" single-gate "$root" "$out")
paired=$(sbatch --parsable --time=00:10:00 --dependency="afterok:$gate" --array=0-3%4 --output="$out/double-%A-%a.log" \
  hpg/jobs/stage1_landmark_v137.sbatch "$runtime" double "$root" "$out")
sbatch --parsable --dependency="afterok:$paired" --output="$out/finish-%j.log" \
  hpg/jobs/stage1_landmark_v137_finish.sbatch "$runtime" "$root" "$out"
```

The paired jobs run only when at least two measured D28 anatomies benefit from a single repair. The finish job writes `gate.json`. It trains a local statistical head only for representations that pass the gate. It writes `selection.json` before the historical actor and evaluator stages. The actual command for each job is recorded by Slurm and in the report.

After the finish job, regenerate the compact per-anatomy report and the appendix, run the regression suite, and package both reports and the verified numerical payloads.

```bash
bash "$run" "$runtime" -m "$review.summarize" "$out" "$out/tables.md" docs/research/PHASE1_MODEL_B_V13_7_PER_ANATOMY.md
bash "$run" "$runtime" -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$out/regression.txt" 2>&1
sbatch "${common[@]}" --time=00:15:00 --output="$out/package-%j.log" "$run" "$runtime" -m "$review.package" "$out"
```

Open `review/actor/index_actor.html` and `review/evaluator/index.html` separately. Switch between L0 and an edited map. The **Local repair** color option shows changed clusters in orange and preserved baseline assignments in green. The evaluator can display the single-repair and Perfect Oracle maps. Verify the ZIP against its SHA-256 sidecar and extracted files against `SHA256SUMS`.
