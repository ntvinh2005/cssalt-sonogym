# Reproduce Model B V11.1

Run from the V11.1 checkout with a new output directory and the
existing HiPerGator runtime. The sequence uses at most four active
CPU cores and two L4 GPUs in the project allocation.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
data="$project/artifacts/stage1-model-b-v10-1-20261207"
previous="$project/artifacts/stage1-model-b-v11-20261207"
browser="$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
out="$project/artifacts/stage1-model-b-v11-1-reproduction"
mkdir -p "$out"
cpu=(sbatch --parsable --account=anest-dept --qos=anest-dept-b --partition=hpg-default --cpus-per-task=2)
wrapper=hpg/jobs/multi_anatomy_stage1_cpu.sbatch

source_job=$("${cpu[@]}" --mem=8G --time=00:12:00 --output="$out/source-%j.log" \
  "$wrapper" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v111_source "$data" "$out")
prepare_job=$("${cpu[@]}" --mem=8G --time=00:10:00 --output="$out/prepare-%j.log" \
  "$wrapper" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v111_train prepare "$data" "$previous" "$out")
pre="afterok:${source_job%%;*}:${prepare_job%%;*}"
b2=$(sbatch --parsable --dependency="$pre" --kill-on-invalid-dep=yes --output="$out/b2-%j.log" \
  hpg/jobs/stage1_landmark_v111_train.sbatch "$runtime" "$out" B2)
j1=$(sbatch --parsable --dependency="$pre" --kill-on-invalid-dep=yes --output="$out/j1-%j.log" \
  hpg/jobs/stage1_landmark_v111_train.sbatch "$runtime" "$out" J1)

trained="afterok:${b2%%;*}:${j1%%;*}"
cal=$("${cpu[@]}" --mem=10G --time=00:15:00 --dependency="$trained" \
  --kill-on-invalid-dep=yes --output="$out/calibration-%j.log" "$wrapper" "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v111_run calibrate "$data" "$previous" "$out")
worker=hpg/jobs/stage1_landmark_v101_batch.sbatch
fresh0=$(sbatch --parsable --dependency="$trained" --kill-on-invalid-dep=yes --time=01:30:00 \
  --output="$out/fresh0-%j.log" "$worker" "$project" "$out" "$out/production_0.txt" acquisition)
fresh1=$(sbatch --parsable --dependency=afterany:"${cal%%;*}" --time=01:30:00 \
  --output="$out/fresh1-%j.log" "$worker" "$project" "$out" "$out/production_1.txt" acquisition)
sbatch --dependency=afterok:"${cal%%;*}":"${fresh0%%;*}":"${fresh1%%;*}" \
  --kill-on-invalid-dep=yes --output="$out/finish-%j.log" \
  hpg/jobs/stage1_landmark_v111_finish.sbatch "$runtime" "$data" "$previous" "$out" "$browser"
```

Use the recorded raw preparation and reference receipts to diagnose a
failed acquisition. Retry the same case for a recoverable infrastructure
fault. Any replacement must come from its original sealed stratum
and have a documented source, simulator or reference incompatibility.
For the repeated no-frame home-return failure in this campaign, run
`hpg/jobs/stage1_landmark_v111_retry.sbatch "$project" "$data" "$out" s1388`
after the original batch releases its slot. Exclude the original node.
The retry checks both preflight receipts before activating the first
available replacement in the same frozen stratum. A second worker
can pass a separate fifth argument for its replacement ledger.
After both slots finish, run the checked-in merge tool from the
repository root to verify twelve completed actor and reference
receipts and consolidate the ledgers before finish.

```bash
python3 experiments/multi_anatomy/stage1_model_b_v11_1/merge_replacements.py "$out"
```

The finish job freezes and scores fresh predictions only according to
the sealed calibration decision, then runs WebGL verification.

Open `review/index_actor.html` or `review/index.html`. Each case
has a separate measured dataset payload. The ZIP includes exact-index
maps for each principal arm and the sealed actor prediction arrays.

```bash
python3 experiments/multi_anatomy/stage1_model_b_v11_1/package_v111.py "$out" --checkout "$PWD"
(cd "$out" && sha256sum -c MODEL_B_V11_1_REVIEW.zip.sha256)
# After extracting the review ZIP, check each member.
sha256sum -c SHA256SUMS
```
