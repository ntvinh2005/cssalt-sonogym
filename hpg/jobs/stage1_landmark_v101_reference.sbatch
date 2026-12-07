#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:20:00
set -euo pipefail
runtime="${1:?SonoGym runtime path}"
output="${2:?V10.1 output path}"
case_id="${3:?authorized anatomy ID}"
shift 3
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v101_reference build "$output" "$case_id" "$@"
