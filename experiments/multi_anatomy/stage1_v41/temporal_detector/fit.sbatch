#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-a3-fit
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=14G
#SBATCH --time=01:40:00
#SBATCH --output=artifacts/stage1-v41/temporal_detector/fit-%j.log
set -euo pipefail
work=experiments/multi_anatomy/stage1_v41/temporal_detector
sha256sum "$work"/{fit_temporal.py,prepare_context.py,runtime.sh}
bash "$work/runtime.sh" fit "$@"
