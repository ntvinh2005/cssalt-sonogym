#!/usr/bin/env bash
#SBATCH --job-name=sg-v42-retain-v34
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:15:00
#SBATCH --output=artifacts/stage1-v42/anatomy/job-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime="${blue}-runtime"
base=experiments/multi_anatomy/stage1_v42
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="$repo/artifacts/stage1-v42/anatomy"
sha256sum "$base/anatomy/preserve_frozen.py" > "$out/clean/preservation-source-$SLURM_JOB_ID.sha256"
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v42.anatomy.preserve_frozen \
  --protocol "$base/coordinator/protocol.json" --folds "$shared/cssalt-sonogym-v41/artifacts/stage1-v41/volumetric_instances/cache/folds.json" \
  --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" --baselines "$shared/sonogym-v34/repair/actor_seal.json" \
  --lineage "$repo/artifacts/stage1-v42/lineage/scratch" --maps "$out/clean" --output "$out/clean"
