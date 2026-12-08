#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
set -euo pipefail
project="${1:?}"
out="${2:?}"
cpu=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$project-runtime")
if [[ "${3:-}" != "" ]]; then
  steps=("$3")
else
  steps=(select seal_actors evaluate)
fi
for step in "${steps[@]}"; do
  "${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v133_run "$step" "$project/artifacts" "$out"
done
