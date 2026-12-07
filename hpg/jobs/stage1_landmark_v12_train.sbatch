#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=9G
#SBATCH --time=00:12:00
set -euo pipefail
runtime="${1:?}"; shift
phase="${1:?}"; shift
[[ "${SLURM_JOB_ACCOUNT:-}" == anest-dept && "${SLURM_CPUS_PER_TASK:-0}" -eq 2 ]] || exit 2
command=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v12_train)
if [[ "$phase" == "fold-loop" ]]; then
    for fold in 0 1 2 3; do
        "${command[@]}" fold "$@" --index "$fold"
    done
    exit
fi
command+=("$phase" "$@")
if [[ "$phase" == "fold" ]]; then
    command+=(--index "${SLURM_ARRAY_TASK_ID:?}")
fi
exec "${command[@]}"
