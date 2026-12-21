#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-a-size
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --gres=gpu:l4:1
#SBATCH --time=04:00:00
#SBATCH --output=artifacts/stage1-v41/data_efficiency/fit-%x-%j.log
set -euo pipefail
base=experiments/multi_anatomy/stage1_v41/data_efficiency
sha256sum "$base"/{runtime.sh,engine.py,fit.sbatch}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
bash "$base/runtime.sh" engine --job "$SLURM_JOB_ID" "$@"
