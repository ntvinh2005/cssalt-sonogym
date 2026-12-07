#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:20:00
set -euo pipefail
runtime="${1:?runtime}"
data="${2:?V10.1}"
previous="${3:?V11.1}"
out="${4:?output}"
phase="${5:?phase}"
wrapper=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
run=("${wrapper[@]}" -m workflows.multi_anatomy.stage1_landmark_v112_run)
case "$phase" in
  develop)
    arms=(B0 J0)
    "${run[@]}" develop "$data" "$previous" "$out" --arm "${arms[SLURM_ARRAY_TASK_ID]}"
    ;;
  select)
    "${run[@]}" select "$data" "$previous" "$out"
    ;;
  predict|score)
    roles=(historical fresh)
    "${run[@]}" "$phase" "$data" "$previous" "$out" --role "${roles[SLURM_ARRAY_TASK_ID]}"
    ;;
  review)
    "${wrapper[@]}" -m unittest discover -s tests -p 'test_stage1_landmark_v*.py' >"$out/regression.txt" 2>&1
    "${wrapper[@]}" -m workflows.multi_anatomy.stage1_landmark_v112_review "$data" "$previous" "$out"
    browser="${6:?Chromium runtime}"
    browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v112-chromium.XXXXXX")"
    unzip -q "$browser/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
    mapfile -t cases < <(/usr/bin/python3 -c '
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
for role in ("calibration","historical","fresh"):
    candidates=json.loads((p/(role+".json")).read_text())["sessions"]
    print(max(candidates, key=lambda k: (candidates[k]["semantic_edits"]["J2"]["points_changed"],
                                         len(candidates[k]["operation_quality"]["J2"]))))
' "$out")
    for case in "${cases[@]}"; do
        "$browser/node" tests/stage1_model_b_v7_browser.mjs \
          "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" \
          "$out/review/$case" anatomical_part_instances "$out/review"
    done
    ;;
  *) exit 2 ;;
esac
