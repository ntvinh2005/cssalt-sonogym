#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-point-hierarchy
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=artifacts/stage1-v41/pointnet/job-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime="${blue}-runtime"
v40="$shared/cssalt-sonogym-v40/artifacts/stage1-v40"
out="$repo/artifacts/stage1-v41/pointnet"
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum experiments/multi_anatomy/stage1_v41/pointnet_baselines/{model,train}.py > "$out/source-$SLURM_JOB_ID.sha256"
python="$runtime/envs/sonogym/bin/python"
args=(--v40 "$v40" --output "$out/hierarchical" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" --shared "$shared" --volume "$repo/artifacts/stage1-v41/volumetric_instances/cache" --modes hier_xyz hier_confidence hier_ultrasound)
for phase in train infer score; do
  "$python" -m experiments.multi_anatomy.stage1_v41.pointnet_baselines.train "$phase" "${args[@]}"
done
