#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
set -euo pipefail
project="${1:?}"
out="${2:?}"
browser="$project/artifacts/stage1-model-b-v7-20261205/browser_runtime"
cpu=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$project-runtime")
if [[ "${3:-}" == package-only ]]; then
  exec "${cpu[@]}" -m experiments.multi_anatomy.stage1_model_b_v13_4a.package_review "$out"
fi
if [[ "${3:-}" != browser-only ]]; then
  "${cpu[@]}" -m unittest discover -s tests -p 'test_stage1_landmark_v*.py' >"$out/regression.txt" 2>&1
  "${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v134a_review "$project/artifacts" "$out"
fi
browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v134a-chromium.XXXXXX")"
trap 'rm -rf -- "$browser_dir"' EXIT
unzip -q "$browser/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
control="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["control"])' "$out/failure_cases.json")"
cases=(s0885 "$control" s0344 s1372 s1233 s1395)
if [[ "${3:-}" == browser-only && -n "${4:-}" ]]; then
  cases=("$4")
fi
for case in "${cases[@]}"; do
  "$browser/node" tests/stage1_model_b_v131_browser.mjs "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" \
      "$out/review" "$case" V13.4-A
done
