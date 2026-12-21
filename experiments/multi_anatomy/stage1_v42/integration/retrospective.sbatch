#!/usr/bin/env bash
#SBATCH --job-name=sg-v42-retrospective
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --gpus=l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=03:30:00
#SBATCH --output=artifacts/stage1-v42/integration/job-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime="${blue}-runtime"
v4="$shared/cssalt-sonogym-model-a-v4"
v39="$shared/cssalt-sonogym-v39"
v40="$shared/cssalt-sonogym-v40"
v41="$shared/cssalt-sonogym-v41"
runs="$repo/artifacts/stage1-v42"
base="$repo/experiments/multi_anatomy"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$v40/experiments/multi_anatomy/stage1_v40/model_a_adaptation:$base/stage1_v41/model_a_architectures:$base/stage1_v41/temporal_detector:$base/stage1_v41/data_efficiency:$base/stage1_v41/external_segmentation:$base/stage1_v42/real"
args=(--root "$blue/artifacts" --v4 "$v4/artifacts/model-a-v4" --adapt-fit "$v40/artifacts/stage1-v40/model_a_adaptation/fits/finetune/fold_00" --v41 "$v41/artifacts/stage1-v41" --real "$runs/real" --roster "$v40/artifacts/stage1-v40/model_a_adaptation/cache/manifest.json" --output "$runs/integration")
mkdir -p "$runs/integration"
sha256sum "$base/stage1_v42/integration/retrospective.py" > "$runs/integration/source-$SLURM_JOB_ID.sha256"
python="$runtime/envs/sonogym/bin/python"
if [[ "$1" == grade ]]; then
  "$python" -m experiments.multi_anatomy.stage1_v42.integration.retrospective grade "${args[@]}"
else
  for step in surface p2; do
    "$python" -m experiments.multi_anatomy.stage1_v42.integration.retrospective "$step" "${args[@]}" --methods "$@"
  done
fi
