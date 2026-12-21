#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-b-context
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --output=artifacts/stage1-v40/surface_verifier/context-%j.log
set -euo pipefail
dir=experiments/multi_anatomy/stage1_v40/surface_verifier
sha256sum "$dir"/{context_ablation.py,fit_verifier.py,run.sh}
bash "$dir/run.sh" context_ablation "$@"
