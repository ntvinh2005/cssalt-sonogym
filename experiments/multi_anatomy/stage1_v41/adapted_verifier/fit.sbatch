#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-a4-oof
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=16G
#SBATCH --time=01:20:00
#SBATCH --output=artifacts/stage1-v41/adapted_verifier/fit-%j.log
set -euo pipefail
work=experiments/multi_anatomy/stage1_v41/adapted_verifier
sha256sum "$work"/{fit_oof.py,runtime.sh}
bash "$work/runtime.sh" "$@"
