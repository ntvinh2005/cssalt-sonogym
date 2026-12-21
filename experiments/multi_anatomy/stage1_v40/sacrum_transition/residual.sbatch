#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-sacrum-refine
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:12:00
#SBATCH --output=artifacts/stage1-v40/sacrum_transition/residual-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime=${SONOGYM_RUNTIME:-"${blue}-runtime"}
root="$repo/artifacts/stage1-v40"
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum experiments/multi_anatomy/stage1_v40/sacrum_transition/residual.{py,sbatch} > "$root/sacrum_transition/residual-source-$SLURM_JOB_ID.sha256"
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v40.sacrum_transition.residual \
    --cache "$root/global_vertebra/cache" --anchor-run "$root/sacrum_transition" --shared "$shared" \
    --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" --output "$root/sacrum_transition/residual"
