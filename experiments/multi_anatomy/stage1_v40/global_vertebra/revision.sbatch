#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-c2r
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=18G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/stage1-v40/global_vertebra/%x-%j.log
set -euo pipefail
runtime=${V40_RUNTIME:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime}
historical=${V40_HISTORICAL:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
work=experiments/multi_anatomy/stage1_v40/global_vertebra
sha256sum "$work/"{model,train,evaluate,revision}.py
out=artifacts/stage1-v40/global_vertebra
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v40.global_vertebra.revision \
    --cache "$out/cache" --baseline "$out/c2" --output "$out/c2r" --epochs 100 --batch 6
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v40.global_vertebra.evaluate \
    --cache "$out/cache" --predictions "$out/c2r" --output "$out/c2r/evaluation" --historical "$historical"
