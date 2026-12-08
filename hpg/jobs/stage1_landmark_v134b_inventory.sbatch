#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:10:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
for stage in inventory priors; do
  if [[ "$stage" == inventory ]]; then
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v134b_data inventory "$root" "$out"
  else
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v134b_priors "$root" "$out"
  fi
done
