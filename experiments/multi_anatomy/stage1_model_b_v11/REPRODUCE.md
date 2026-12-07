# Reproduce Model B V11

Use the V11 checkout, the archived SonoGym environment and a new output
directory. Run with at most four CPU cores and two GPUs in the project
allocation.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
runtime="${project}-runtime"
data="$project/artifacts/stage1-model-b-v10-1-20261207"
out="$project/artifacts/stage1-model-b-v11-reproduction"
browser="$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
mkdir -p "$out"
prepare=$(sbatch --parsable --cpus-per-task=2 --mem=8G --time=00:15:00 \
    --output="$out/prepare-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
    -m workflows.multi_anatomy.stage1_landmark_v11_run prepare "$data" "$out")
separate=$(sbatch --parsable --dependency=afterok:"${prepare%%;*}" --kill-on-invalid-dep=yes \
    --output="$out/separate-%j.log" hpg/jobs/stage1_landmark_v11_train.sbatch \
    "$runtime" "$data" "$out" B1 B2)
joint=$(sbatch --parsable --dependency=afterok:"${prepare%%;*}" --kill-on-invalid-dep=yes \
    --output="$out/joint-%j.log" hpg/jobs/stage1_landmark_v11_train.sbatch \
    "$runtime" "$data" "$out" J1)
sbatch --dependency=afterok:"${separate%%;*}":"${joint%%;*}" --kill-on-invalid-dep=yes \
    --output="$out/finish-%j.log" hpg/jobs/stage1_landmark_v11_finish.sbatch "$runtime" "$data" "$out" "$browser"
```

The finish job runs regression checks, seals all three fitted
checkpoints, performs inference and G0 partitioning, seals the four
arms and scores both cohorts. It then writes the exact-index measured
exports. The native Chromium test runs only when the predeclared gate
requires interactive viewers.

Package after adding the final report and replay receipts. The packaging
script is included in the delivered ZIP.

```bash
python3 package_v11.py "$out" --checkout "$PWD"
(cd "$out" && sha256sum -c MODEL_B_V11_REVIEW.zip.sha256)
# After extraction, verify individual ZIP members inside the extracted directory.
sha256sum -c SHA256SUMS
```
