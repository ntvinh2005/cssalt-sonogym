#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-b-train
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --output=artifacts/stage1-v40/surface_verifier/train-%j.log
set -euo pipefail
dir=experiments/multi_anatomy/stage1_v40/surface_verifier
sha256sum "$dir"/{prepare.py,fit_verifier.py,run.sh}
bash "$dir/run.sh" train "$@"
