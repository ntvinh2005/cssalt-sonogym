#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:25:00
set -euo pipefail
project="${1:?}"
out="${2:?}"
cpu=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$project-runtime")
runner=workflows.multi_anatomy.stage1_landmark_v132_run
audit=workflows.multi_anatomy.stage1_landmark_v132_audit
steps=(select seal_actors evaluate)
if [[ "${3:-}" == scoring-only ]]; then
  steps=(evaluate)
fi
for step in "${steps[@]}"; do
  "${cpu[@]}" -m "$runner" "$step" "$project/artifacts" "$out"
done
for cohort in calibration retrospective; do
  "${cpu[@]}" -m "$audit" "$project/artifacts" "$out" "$cohort"
done
