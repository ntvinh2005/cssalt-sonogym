#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=4G
#SBATCH --time=00:12:00
set -euo pipefail
[[ "${SLURM_JOB_ACCOUNT:-}" == anest-dept && "${SLURM_CPUS_PER_TASK:-0}" -eq 2 ]] || exit 2
arms=(J-Long J-Mixed)
exec bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$1" -m workflows.multi_anatomy.stage1_landmark_v139_train "${arms[${SLURM_ARRAY_TASK_ID:?}]}" "$2" "$3"
