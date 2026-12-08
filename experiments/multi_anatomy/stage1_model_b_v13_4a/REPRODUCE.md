# Model B V13.4-A reproduction

Run from the V13.4-A experimental branch on HiPerGator. Keep the artifact root separate from the checkout. The V12 through V13.3 artifacts and SonoGym runtime must already exist. Set `out` to a separate directory for a new reproduction. No new numbering data, ultrasound, or network training is required.

```bash
project=/blue/lampotan/share/vinhnguyen1/cssalt-sonogym
out="$project/artifacts/stage1-model-b-v13-4a-20261207"
mkdir -p "$out"
sbatch --wait --account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=6G \
  --time=00:10:00 --output="$out/fit-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$project-runtime" -m workflows.multi_anatomy.stage1_landmark_v134a_data "$project/artifacts" "$out"
sbatch --wait --output="$out/benchmark-%j.log" \
  hpg/jobs/stage1_landmark_v134a_benchmark.sbatch "$project" "$out"
sbatch --wait --account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=6G \
  --time=00:12:00 --output="$out/robustness-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$project-runtime" -m workflows.multi_anatomy.stage1_landmark_v134a_diagnose robust "$project/artifacts" "$out"
sbatch --wait --account=anest-dept --qos=anest-dept-b --cpus-per-task=2 --mem=10G \
  --time=00:10:00 --output="$out/diagnose-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$project-runtime" -m workflows.multi_anatomy.stage1_landmark_v134a_diagnose failure_cases "$project/artifacts" "$out"
sbatch --wait --account=anest-dept --qos=anest-dept-b --cpus-per-task=1 --mem=6G \
  --time=00:10:00 --output="$out/all-candidates-%j.log" hpg/jobs/multi_anatomy_stage1_cpu.sbatch \
  "$project-runtime" -m workflows.multi_anatomy.stage1_landmark_v134a_diagnose all_candidates "$project/artifacts" "$out"
sbatch --wait --output="$out/review-%j.log" \
  hpg/jobs/stage1_landmark_v134a_review.sbatch "$project" "$out"
sbatch --wait --output="$out/package-%j.log" \
  hpg/jobs/stage1_landmark_v134a_review.sbatch "$project" "$out" package-only
```

The benchmark supports explicit stages `select seal_actors oracle_mask_stage evaluate` after its two positional paths. The actor stage can reuse completed per-anatomy seals for the same frozen configuration. Use `browser-only <anatomy>` for an isolated Chromium retry on rendered pages. The D16 robustness job can run alongside the benchmark within the four-core project limit. Evaluation reference masks and case diagnoses are evaluator-only.

Open `review/actor/index_actor.html` for actor-only views and `review/evaluator/index.html` for reference comparisons. Index links open one anatomy at a time. Verify the review archive with `sha256sum -c MODEL_B_V13_4A_REVIEW.zip.sha256` and its extracted contents with `sha256sum -c SHA256SUMS`.
