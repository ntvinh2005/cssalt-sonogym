#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-local-anchor
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:25:00
#SBATCH --output=artifacts/stage1-v41/local_correction/job-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime="${blue}-runtime"
out=${V41_LOCAL_OUTPUT:-"$repo/artifacts/stage1-v41/local_correction"}
mkdir -p "$out"
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum experiments/multi_anatomy/stage1_v41/local_correction/fitting.py > "$out/source-$SLURM_JOB_ID.sha256"
python="$runtime/envs/sonogym/bin/python"
args=(--shared "$shared" --v40 "$shared/cssalt-sonogym-v40/artifacts/stage1-v40" --v39 "$shared/cssalt-sonogym-v39/artifacts/stage1-v39" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" --archive "$blue/artifacts/stage1-model-a-v3-20261211" --output "$out")
for phase in "${@:-fit score}"; do
  for step in $phase; do
    "$python" -m experiments.multi_anatomy.stage1_v41.local_correction.fitting "$step" "${args[@]}"
  done
done
