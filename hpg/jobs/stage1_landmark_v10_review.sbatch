#!/usr/bin/env bash
#SBATCH --job-name=sg-v10-review
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail

rt="${1:?Runtime path}"
release="${2:?V8.2 release directory}"
run="${3:?V10 run directory}"
browser_runtime="${4:?Archived Chromium and Node directory}"
shift 4

browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v10-chromium.XXXXXX")"
export MPLCONFIGDIR="$browser_dir/matplotlib"
review_dir="$run/review"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" \
    -m workflows.multi_anatomy.stage1_landmark_v10_review "$release" "$run" --save-dir "$review_dir" "$@"
unzip -q "$browser_runtime/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
"$browser_runtime/node" tests/stage1_model_b_v7_browser.mjs \
    "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" "$review_dir" anatomical_graph
