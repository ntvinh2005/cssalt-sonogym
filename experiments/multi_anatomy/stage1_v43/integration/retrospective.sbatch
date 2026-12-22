#!/usr/bin/env bash
#SBATCH --job-name=sg-v43-retrospective-p2
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:30:00
#SBATCH --output=artifacts/stage1-v43/integration/job-%j.log

exec bash experiments/multi_anatomy/stage1_v43/integration/runtime.sh evaluate
