#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-b5-score
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/stage1-v41/transverse_landmarks/%x-%j.log
set -euo pipefail
runtime=${V41_RUNTIME:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime}
historical=${V41_HISTORICAL:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts}
shared=${V41_SHARED:-/orange/lampotan/shared/vinhnguyen1}
legacy=${V41_LEGACY_CORONAL:-"$shared/cssalt-sonogym-v40/artifacts/stage1-v40/global_vertebra/c2r"}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
base=artifacts/stage1-v41
sha256sum experiments/multi_anatomy/stage1_v41/transverse_landmarks/evaluate.py
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v41.transverse_landmarks.evaluate \
  --cache "$base/volumetric_instances/cache" --fit "$base/transverse_landmarks/fit" \
  --legacy "$legacy" --historical "$historical" --out "$base/transverse_landmarks/scored"
