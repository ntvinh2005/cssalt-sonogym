#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-b2-merge
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:12:00
#SBATCH --output=artifacts/stage1-v41/volumetric_instances/%x-%j.log
set -euo pipefail
runtime=${V41_RUNTIME:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym-runtime}
historical=${V41_HISTORICAL:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym/artifacts}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
p=artifacts/stage1-v41/volumetric_instances
sha256sum experiments/multi_anatomy/stage1_v41/volumetric_instances/merge_revision.py
for net in unet3d residual3d; do
    "$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v41.volumetric_instances.merge_revision \
      --cache "$p/cache" --fits "$p/$net" --historical "$historical" --out "$p/$net/merge_revision" --architecture "$net"
done
