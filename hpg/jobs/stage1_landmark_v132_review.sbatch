#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:25:00
set -euo pipefail
project="${1:?}"
out="${2:?}"
browser="$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
cpu=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$project-runtime")
if [[ "${3:-}" != browser-only ]]; then
  "${cpu[@]}" -m unittest discover -s tests -p 'test_stage1_landmark_v*.py' >"$out/regression.txt" 2>&1
  "${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v132_review "$project/artifacts" "$out"
fi
browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v132-chromium.XXXXXX")"
trap 'rm -rf -- "$browser_dir"' EXIT
unzip -q "$browser/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
for case in s0885 s0344; do
  "$browser/node" tests/stage1_model_b_v131_browser.mjs "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" \
      "$out/review" "$case" V13.2
done
