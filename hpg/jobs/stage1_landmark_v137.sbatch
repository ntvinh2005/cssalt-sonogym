#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:25:00
set -euo pipefail
exec bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$1" -m workflows.multi_anatomy.stage1_landmark_v137_run "$2" "$3" "$4" --fold "${SLURM_ARRAY_TASK_ID:?}"
