# Reproduce Model B V10.1

Run from the V10.1 checkout, using a new output directory and the
existing raw source cache and historical measurements.

```bash
set -euo pipefail
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
artifacts="$project/artifacts"
runtime="${project}-runtime"
cache="${project}-data/TotalSegmentator/v2.0.1-subset-10047263"
output="$artifacts/stage1-model-b-v10-1-reproduction"
mkdir -p "$output"
cpu=(sbatch --parsable --qos=anest-dept-b --cpus-per-task=2)
gpu=(sbatch --parsable --account=anest-dept --qos=anest-dept --partition=hpg-turin \
    --gres=gpu:l4:1 --cpus-per-task=2 --mem=14G)
wrapper=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
ref=(-m workflows.multi_anatomy.stage1_landmark_v101_reference)
bench=(-m workflows.multi_anatomy.stage1_landmark_v101_benchmark)
"${cpu[@]}" --mem=12G --time=00:25:00 --output="$output/source-%j.log" \
   "$wrapper" "$runtime" -m workflows.multi_anatomy.stage1_landmark_v101_source \
   "$cache/Totalsegmentator_dataset_small_v201.zip" "$cache/zenodo.json" \
   "$artifacts/multi-anatomy-010738/catalog" "$artifacts" "$output"
```

After source verification, launch two fitting pilot cases. Ordinary pilot
conversion can run inside the same scheduled jobs. Previously verified
conversion receipts are reusable for infrastructure retries.

```bash
for case in s1374 s0703; do
  "${gpu[@]}" --time=00:24:00 --output="$output/pilot-$case-%j.log" \
    hpg/jobs/stage1_landmark_v101_case.sbatch "$project" "$output" "$case" reference
done
```

Review the new prediction-blinded panel hashes and record an attributed
per-patch JSON decision for the two fitting pilots. Archived decisions
apply only to the exact archived panels.

```bash
bash "$wrapper" "$runtime" "${ref[@]}" freeze "$output" "$output/pilot_reference_decisions.json"
"${cpu[@]}" --output="$output/pilot-graph-%j.log" "$wrapper" "$runtime" \
  "${bench[@]}" pilot "$artifacts" "$output"
```

After pilot graph and reference validation, derive four non-overlapping
batch lists from the frozen partition. Keep at most two batch jobs active
under the four-CPU, two-GPU limit.

```bash
/usr/bin/python3 - "$output" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
values = json.loads((root / "partitions.json").read_text())
for role, ids in (("development", values["fitting"][2:] + values["calibration"]),
                  ("held", values["held"])):
    for slot in (0, 1):
        (root/f"{role}_{slot}.txt").write_text("".join(case+"\n" for case in ids[slot::2]))
PY
for slot in 0 1; do
  "${gpu[@]}" --time=01:45:00 --output="$output/dev$slot-%j.log" \
    hpg/jobs/stage1_landmark_v101_batch.sbatch \
    "$project" "$output" "$output/development_$slot.txt" development
done
# Wait for these two development production jobs before starting two held jobs.
for slot in 0 1; do
  "${gpu[@]}" --time=01:45:00 --output="$output/produce-held$slot-%j.log" \
    hpg/jobs/stage1_landmark_v101_batch.sbatch \
    "$project" "$output" "$output/held_$slot.txt" acquisition
done
```

The batch runner records independent stage results. For recoverable
infrastructure or validation failures, retry the same anatomy with the
same physical settings and preserve its interrupted logs. A failed model
prediction is never an eligibility criterion.

```bash
"${cpu[@]}" "$wrapper" "$runtime" "${bench[@]}" baseline "$artifacts" "$output"
# Run after the historical replay and all new measured/reference batches.
sbatch --output="$output/benchmark-%j.log" hpg/jobs/stage1_landmark_v101_finish.sbatch \
  "$project" "$output"
# Run after the held actor freeze and final qualified evaluation.
sbatch --output="$output/review-%j.log" hpg/jobs/stage1_landmark_v101_review.sbatch \
  "$runtime" "$output" "$artifacts/stage1-model-b-v7-20261205/browser_runtime"
# Schedule the regression job when two CPU cores are free.
"${cpu[@]}" --output="$output/regression.txt" "$wrapper" "$runtime" \
  -m unittest discover -s tests -p 'test_stage1_landmark_v*.py'
```

Open `review/index_actor.html` or `review/index.html` for the respective
new-anatomy review. The archived dataset lives at `release/actor_manifest.json`
with separate qualified manifests under `privileged/`. The V8.2 source
release and all older reference files remain at their original paths.

Verify the intact review ZIP with its external SHA-256 file and its
members using `sha256sum -c SHA256SUMS` inside the extracted directory.

```bash
# Use a two-CPU scheduled job and the unpacked review packaging script.
python3 package_review.py "$output" --checkout "$PWD" --complete
(cd "$output" && sha256sum -c MODEL_B_V10_1_REVIEW.zip.sha256)
```
