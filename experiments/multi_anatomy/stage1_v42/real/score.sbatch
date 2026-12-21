#!/usr/bin/env bash
#SBATCH --job-name=sg-v42-score-real
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gpus=l4:1
#SBATCH --mem=20G
#SBATCH --time=00:20:00
#SBATCH --output=artifacts/stage1-v42/real/job-%j.log
set -euo pipefail
bash experiments/multi_anatomy/stage1_v42/real/runtime.sh recompute --v41 "${SONOGYM_V41:-$(dirname "$PWD")/cssalt-sonogym-v41}"
