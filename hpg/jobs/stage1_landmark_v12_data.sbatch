#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
set -euo pipefail
runtime="${1:?}"; shift
mode="${1:?}"; shift
wrapper=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v12_data)
if [[ "$mode" == natural ]]; then
    "${wrapper[@]}" fold "$@"
else
    "${wrapper[@]}" "$mode" "$@"
fi
