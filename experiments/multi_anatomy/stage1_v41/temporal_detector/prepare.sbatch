#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-a3-context
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:28:00
#SBATCH --output=artifacts/stage1-v41/temporal_detector/prep-%j.log
set -euo pipefail
work=experiments/multi_anatomy/stage1_v41/temporal_detector
sha256sum "$work"/{prepare_context.py,runtime.sh}
bash "$work/runtime.sh" prepare
