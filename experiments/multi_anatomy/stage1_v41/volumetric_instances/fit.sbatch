#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-b2-fit
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:35:00
#SBATCH --output=artifacts/stage1-v41/volumetric_instances/%x-%j.log
set -euo pipefail
architecture=${1:?choose unet3d or residual3d}
runtime=${V41_RUNTIME:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
base=artifacts/stage1-v41/volumetric_instances
sha256sum experiments/multi_anatomy/stage1_v41/volumetric_instances/{train,model,cache}.py
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v41.volumetric_instances.train \
    --architecture "$architecture" --cache "$base/cache" --out "$base/$architecture"
