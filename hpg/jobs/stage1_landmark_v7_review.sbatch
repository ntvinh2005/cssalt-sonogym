#!/usr/bin/env bash
#SBATCH --job-name=sg-v7-review
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
set -euo pipefail
runtime="${1:?}"
source="${2:?}"
v51="${3:?}"
v6="${4:?}"
v62="${5:?}"
out="${6:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-v7-$SLURM_JOB_ID"
python="$runtime/envs/sonogym/bin/python"
"$python" -m unittest -v tests.test_stage1_landmark_v7 tests.test_stage1_landmark_v62 |& tee "$out/regression.txt"
"$python" -m workflows.multi_anatomy.stage1_landmark_v7_review "$source" "$v51" "$v6" "$v62" "$out"

if [[ -n "${7:-}" ]]; then
  browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v7-chromium.XXXXXX")"
  unzip -q "$7/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
  "$7/node" tests/stage1_model_b_v7_browser.mjs "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" "$out"
fi
