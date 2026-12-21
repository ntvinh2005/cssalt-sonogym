#!/usr/bin/env bash
#SBATCH --job-name=sg-v39-side
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --output=artifacts/stage1-v39/coordinator/side-%j.log
set -euo pipefail
repo=$PWD
orange=${SONOGYM_ORANGE:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime=${SONOGYM_RUNTIME:-${blue}-runtime}
out="$repo/artifacts/stage1-v39/coordinator/laterality"
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "git_head=$(git rev-parse HEAD)"
sha256sum experiments/multi_anatomy/stage1_v39/coordinator/laterality.{py,sbatch}
arguments=(--v34 "$orange/sonogym-v34/repair" --v32 "$orange/sonogym-v32"
  --v17 "$blue/artifacts/stage1-model-b-v17-20261211" --out "$out")
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v39.coordinator.laterality actor "${arguments[@]}"
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v39.coordinator.laterality score "${arguments[@]}"
