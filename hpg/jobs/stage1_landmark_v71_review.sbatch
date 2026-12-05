#!/usr/bin/env bash
#SBATCH --job-name=sg-v71-review
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
set -euo pipefail
rt="${1:?}"
source="${2:?}"
v6="${3:?}"
old="${4:?}"
out="${5:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$rt/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-v71-$SLURM_JOB_ID"
python="$rt/envs/sonogym/bin/python"
"$python" -m unittest -v tests.test_stage1_landmark_v71 tests.test_stage1_landmark_v7 tests.test_stage1_landmark_v62 |& tee "$out/regression.txt"
"$python" -m workflows.multi_anatomy.stage1_landmark_v71_review "$source" "$v6" "$old" "$out"
browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v71-chromium.XXXXXX")"
unzip -q "$old/browser_runtime/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
"$old/browser_runtime/node" tests/stage1_model_b_v7_browser.mjs "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" "$out"
