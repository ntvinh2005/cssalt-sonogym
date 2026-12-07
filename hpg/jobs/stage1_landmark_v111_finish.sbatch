#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:35:00
set -euo pipefail
runtime="${1:?SonoGym runtime}"
data="${2:?V10.1 release}"
previous="${3:?V11 output}"
out="${4:?V11.1 output}"
browser="${5:?Chromium runtime}"
cpu=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
"${cpu[@]}" -m unittest discover -s tests -p 'test_stage1_landmark_v*.py' >"$out/regression.txt" 2>&1
"${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v111_run final "$data" "$previous" "$out"
"${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v111_review "$data" "$out"
mapfile -t cases < <(/usr/bin/python3 -c '
import json,sys
from pathlib import Path
rows=json.loads(Path(sys.argv[1]).read_text())["sessions"]
for role in ("calibration","historical","fresh"):
    selected=next((sid for sid,row in rows.items() if row["role"]==role), None)
    if selected: print(selected)
' "$out/review/review_manifest.json")
browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v111-chromium.XXXXXX")"
unzip -q "$browser/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
for case in "${cases[@]}"; do
    "$browser/node" tests/stage1_model_b_v7_browser.mjs \
        "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" \
        "$out/review/$case" anatomical_part_instances "$out/review"
done
