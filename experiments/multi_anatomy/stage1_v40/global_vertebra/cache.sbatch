#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-c-cache
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:18:00
#SBATCH --output=artifacts/stage1-v40/global_vertebra/%x-%j.log
set -euo pipefail
runtime=${V40_RUNTIME:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime}
historical=${V40_HISTORICAL:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts}
shared=${V40_SHARED:-/orange/lampotan/shared/vinhnguyen1}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
work=experiments/multi_anatomy/stage1_v40/global_vertebra
sha256sum "$work/cache.py"
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v40.global_vertebra.cache \
    --shared "$shared" --historical "$historical" --cache artifacts/stage1-v40/global_vertebra/cache
