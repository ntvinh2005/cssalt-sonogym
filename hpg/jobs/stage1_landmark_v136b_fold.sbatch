#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --array=0-3%4
set -euo pipefail
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "${1:?}" \
    -m workflows.multi_anatomy.stage1_landmark_v136b_run fold "${2:?}" "${3:?}" "${4:?}" "${5:?}" \
    --index "${SLURM_ARRAY_TASK_ID:?}"
