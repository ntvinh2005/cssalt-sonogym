#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-a1-no-val
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=artifacts/stage1-v41/data_efficiency_no_validation/job-%j.log
set -euo pipefail
base=experiments/multi_anatomy/stage1_v41/data_efficiency
sha256sum "$base"/{runtime.sh,engine.py,no_validation.py,no_validation.sbatch}
bash "$base/runtime.sh" no_validation --job "$SLURM_JOB_ID"
