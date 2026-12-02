#!/usr/bin/env bash
#SBATCH --job-name=sg_zero_shot_prepare
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
study="${1:?study directory}"
runtime="${2:?runtime directory}"
packages="${3:?verified packages}"
review="${4:?reviewed reference directory}"
exposure="${5:?phase 3.1 exposure ledger}"
cutoff="${6:?absolute epoch cutoff}"
(( $(date +%s) + 60 < cutoff ))
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export MPLBACKEND=Agg MPLCONFIGDIR="$study/.matplotlib"
git rev-parse HEAD
git status --short
"$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.zero_shot_prepare \
    --review "$review" --packages "$packages" --exposure "$exposure" --output "$study"
