#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-struct-comparison
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:10:00
#SBATCH --output=artifacts/stage1-v41/integration/job-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime="${blue}-runtime"
artifacts="$repo/artifacts/stage1-v41"
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
args=(--artifacts "$artifacts" --v40 "$shared/cssalt-sonogym-v40/artifacts/stage1-v40" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation")
for phase in compose score; do
  "$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v41.integration.structure "$phase" "${args[@]}"
done
export MPLCONFIGDIR="$artifacts/integration/mpl"
"$runtime/envs/sonogym/bin/python" -m experiments.multi_anatomy.stage1_v41.figures.anatomy --v40 "$shared/cssalt-sonogym-v40/artifacts/stage1-v40" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" --pointnet "$artifacts/pointnet/anchor_coordinate_revision" --output "$artifacts/figures"
