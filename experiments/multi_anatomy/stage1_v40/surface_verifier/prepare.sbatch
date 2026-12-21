#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-b-cache
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --output=artifacts/stage1-v40/surface_verifier/cache-%j.log
set -euo pipefail
dir=experiments/multi_anatomy/stage1_v40/surface_verifier
sha256sum "$dir"/{prepare.py,run.sh}
bash "$dir/run.sh" prepare --device cpu
