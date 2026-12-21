#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-b2-score
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/stage1-v41/volumetric_instances/%x-%j.log
set -euo pipefail
runtime=${V41_RUNTIME:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime}
historical=${V41_HISTORICAL:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
base=artifacts/stage1-v41/volumetric_instances
sha256sum experiments/multi_anatomy/stage1_v41/volumetric_instances/evaluate.py
for net in "$@"; do
    "$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v41.volumetric_instances.evaluate \
      --cache "$base/cache" --fits "$base/$net" --historical "$historical" --out "$base/$net/scored"
done
