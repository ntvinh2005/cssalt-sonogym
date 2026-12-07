#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:24:00
set -euo pipefail
runtime="${1:?SonoGym runtime}"
data="${2:?V10.1 dataset}"
out="${3:?V11 output}"
browser_runtime="${4:?Chromium runtime}"
cpu=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
"${cpu[@]}" -m unittest discover -s tests -p 'test_stage1_landmark_v*.py' >"$out/regression.txt" 2>&1
for phase in predict score review; do
    "${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v11_run "$phase" "$data" "$out"
done
if [[ -f "$out/review/anatomical_part_instances_actor.html" ]]; then
    tmp="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v11-chromium.XXXXXX")"
    unzip -q "$browser_runtime/sonogym-v7-chrome-headless.zip" -d "$tmp"
    "$browser_runtime/node" tests/stage1_model_b_v7_browser.mjs \
        "$tmp/chrome-headless-shell-linux64/chrome-headless-shell" "$out/review" anatomical_part_instances
fi
