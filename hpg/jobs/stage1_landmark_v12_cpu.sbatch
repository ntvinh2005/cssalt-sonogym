#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:28:00
set -euo pipefail
runtime="${1:?}"; shift
phase="${1:?}"; shift
cpu=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
case "$phase" in
  heads|select|retrospective)
    "${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v12_run "$phase" "$@"
    ;;
  review)
    "${cpu[@]}" -m unittest discover -s tests -p 'test_stage1_landmark_v*.py' >"${4:?}/regression.txt" 2>&1
    "${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v12_review "${@:1:4}"
    browser="${5:?}"
    browser_dir="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v12-chromium.XXXXXX")"
    unzip -q "$browser/sonogym-v7-chrome-headless.zip" -d "$browser_dir"
    mapfile -t scenes < <(/usr/bin/python3 -c '
import json,sys
from pathlib import Path
rows=json.loads((Path(sys.argv[1])/"review/review_manifest.json").read_text())["sessions"]
for role in ("calibration","retrospective","target"):
    cases=[sid for sid,r in rows.items() if r["role"]==role]
    if cases: print(cases[0])
' "${4:?}")
    for scene in "${scenes[@]}"; do
        "$browser/node" tests/stage1_model_b_v7_browser.mjs "$browser_dir/chrome-headless-shell-linux64/chrome-headless-shell" \
            "$4/review/$scene" anatomical_part_instances "$4/review"
    done
    ;;
  *) exit 2 ;;
esac
