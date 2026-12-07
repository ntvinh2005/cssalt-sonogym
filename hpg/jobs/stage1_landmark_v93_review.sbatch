#!/usr/bin/env bash
#SBATCH --job-name=sg-v93-review
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -euo pipefail

rt="${1:?Runtime path}"
release="${2:?V8.2 release directory}"
v92="${3:?V9.2 run directory}"
run="${4:?V9.3 run directory}"
browser_runtime="${5:?Archived Chromium and Node directory}"
shift 5
nthreads=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="$nthreads" OMP_NUM_THREADS="$nthreads" MKL_NUM_THREADS="$nthreads" MPLBACKEND=Agg
export PYTHONPATH="$rt/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v93-chromium.XXXXXX")"
export MPLCONFIGDIR="$browser_dir/matplotlib"
review_dir="$run/review"
"$rt/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v93_review \
  "$release" "$v92" "$run" --save-dir "$review_dir" "$@"
unzip -q "$browser_runtime/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
"$browser_runtime/node" tests/stage1_model_b_v7_browser.mjs \
  "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" "$review_dir" conservative_foreground
