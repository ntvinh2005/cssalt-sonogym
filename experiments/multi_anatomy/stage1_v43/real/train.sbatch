#!/usr/bin/env bash
#SBATCH --job-name=v43-real
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec bash experiments/multi_anatomy/stage1_v43/real/runtime.sh fit "$@"
