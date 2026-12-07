#!/usr/bin/env bash
#SBATCH --job-name=sg-v101-review
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:24:00
set -euo pipefail

runtime="${1:?SonoGym runtime}"
data="${2:?V10.1 artifact root}"
browser_runtime="${3:?Chromium and Node runtime}"
mode="${4:-release}"
browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v101-chromium.XXXXXX")"
export MPLCONFIGDIR="$browser_dir/matplotlib"
arguments=()
review="$data/review"
if [[ "$mode" == pilot ]]; then
  arguments=(--pilot)
  review="$data/pilot_review"
elif [[ "$mode" != release ]]; then
  exit 2
fi
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
  -m workflows.multi_anatomy.stage1_landmark_v101_review "$data" "${arguments[@]}"
mapfile -t cases < <(/usr/bin/python3 -c '
import json,sys
from pathlib import Path
rows=json.loads(Path(sys.argv[1]).read_text())["sessions"]
for role in ("fitting","calibration","held"):
    selected=next((sid for sid,row in rows.items() if row["role"]==role), None)
    if selected: print(selected)
' "$review/review_manifest.json")
unzip -q "$browser_runtime/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
for case in "${cases[@]}"; do
  "$browser_runtime/node" tests/stage1_model_b_v7_browser.mjs \
    "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" "$review/$case" anatomical_graph "$review"
done
