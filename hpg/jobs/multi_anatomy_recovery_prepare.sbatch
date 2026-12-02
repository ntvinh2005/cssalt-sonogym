#!/usr/bin/env bash
#SBATCH --job-name=sg_recovery_prepare
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:12:00
set -euo pipefail
previous="${1:?previous zero-shot study}"
study="${2:?output directory}"
runtime="${3:?SonoGym runtime}"
packages="${4:?patient packages}"
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$study/.matplotlib"
git rev-parse HEAD
for case in s1365 s1082; do
    "$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.acquisition_recovery \
        --previous "$previous" --study "$study" --packages "$packages" --case "$case"
done
