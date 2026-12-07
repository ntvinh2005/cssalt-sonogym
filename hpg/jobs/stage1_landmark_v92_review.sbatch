#!/usr/bin/env bash
#SBATCH --job-name=sg-v92-review
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
set -euo pipefail

rt="${1:?Runtime path}"
release="${2:?V8.2 release directory}"
run="${3:?V9.2 run directory}"
browser_runtime="${4:?Archived Chromium and Node directory}"
shift 4
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$rt/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v92-chromium.XXXXXX")"
export MPLCONFIGDIR="$browser_dir/matplotlib"
"$rt/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v92_review "$release" "$run" "$@"
unzip -q "$browser_runtime/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
"$browser_runtime/node" tests/stage1_model_b_v7_browser.mjs \
  "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" "$run/review" semantic_foreground
