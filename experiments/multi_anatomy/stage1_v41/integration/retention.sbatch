#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-retention
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gpus=l4:1
#SBATCH --mem=20G
#SBATCH --time=01:25:00
#SBATCH --output=artifacts/stage1-v41/integration/job-%j.log
set -euo pipefail
repo=$PWD
shared=${SONOGYM_SHARED:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime="${blue}-runtime"
v4="$shared/cssalt-sonogym-model-a-v4"
v39="$shared/cssalt-sonogym-v39"
v40="$shared/cssalt-sonogym-v40"
runs="$repo/artifacts/stage1-v41"
v41="$repo/experiments/multi_anatomy/stage1_v41"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$repo:$repo/workflows/two_stage_navigation:$repo/source/spinal_surgery/spinal_surgery/evaluation:$v4/experiments/multi_anatomy/stage1_model_a_v4:$v4/experiments/multi_anatomy/stage1_model_a_domain_randomization:$v39/experiments/multi_anatomy/stage1_v39/model_a:$v40/experiments/multi_anatomy/stage1_v40/model_a_adaptation:$v41/model_a_architectures:$v41/temporal_detector"
args=(--root "$blue/artifacts" --v4 "$v4/artifacts/model-a-v4" --adapt-fit "$v40/artifacts/stage1-v40/model_a_adaptation/fits/finetune/fold_00" --runs "$runs" --output "$runs/integration")
sha256sum "$v41/integration/retention.py" > "$runs/integration/source-$SLURM_JOB_ID.sha256"
python="$runtime/envs/sonogym/bin/python"
"$python" "$v41/integration/retention.py" surface "${args[@]}"
"$python" "$v41/integration/retention.py" p2 "${args[@]}" --folds 0 4 8
"$python" "$v41/integration/retention.py" grade "${args[@]}"
