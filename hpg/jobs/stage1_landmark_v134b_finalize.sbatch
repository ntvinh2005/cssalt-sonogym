#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:18:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
shift 3
if [[ $# -eq 0 ]]; then set -- select evaluate_locked; fi
for phase in "$@"; do
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v134b_run "$phase" "$root" "$out"
done
