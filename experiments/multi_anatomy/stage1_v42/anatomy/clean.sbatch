#!/usr/bin/env bash
#SBATCH --job-name=sg-v42-clean-fragments
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=18G
#SBATCH --time=01:15:00
#SBATCH --output=artifacts/stage1-v42/anatomy/job-%j.log
set -euo pipefail
base=experiments/multi_anatomy/stage1_v42/anatomy
if ! bash "$base/run.sbatch" historical audit; then
  echo "Historical selector diagnostic failed; continuing unaffected clean model fit" >&2
fi
V42_ANATOMY_CACHE="$PWD/artifacts/stage1-v42/lineage/scratch" bash "$base/run.sbatch" clean fit score
