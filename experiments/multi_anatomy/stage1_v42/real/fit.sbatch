#!/usr/bin/env bash
#SBATCH --job-name=sg-v42-real
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gpus=l4:1
#SBATCH --mem=20G
#SBATCH --time=01:20:00
#SBATCH --output=artifacts/stage1-v42/real/job-%j.log
set -euo pipefail
base=experiments/multi_anatomy/stage1_v42/real
out=artifacts/stage1-v42/real
sha256sum "$base"/{lane.py,runtime.sh,fit.sbatch} > "$out/executed-$SLURM_JOB_ID.sha256"
bash "$base/runtime.sh" lane "$@"
