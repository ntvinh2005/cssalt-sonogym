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
shift 2
if [[ $# -eq 0 ]]; then
  set -- select seal_actors oracle_mask_stage evaluate
fi
for phase in "$@"; do
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$project-runtime" \
    -m workflows.multi_anatomy.stage1_landmark_v134a_run "$phase" "$project/artifacts" "$out"
done
