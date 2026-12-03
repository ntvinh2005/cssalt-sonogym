#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=10G
#SBATCH --time=00:46:00
set -euo pipefail
checkout="$PWD"
source hpg/jobs/common.sh
SONOGYM_PROJECT_DIR="$checkout"
study="${1:?prepared study}"
data="${2:?converted package root}"
cutoff="${3:?absolute epoch cutoff}"
shift 3
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
job_dir="$study/capture-job-$SLURM_JOB_ID"
capture_run_context "$job_dir"
trap 'capture_run_end "$job_dir"' EXIT
plan="$study/prepared"
capture_root="$study/${STAGE1_ACQUISITIONS_DIR:-acquisitions}"
slots="${STAGE1_CAPTURE_SLOTS:-0 1 2 3}"
pose_args=()
if [[ "${STAGE1_SYNCHRONIZED_POSE:-0}" == 1 ]]; then pose_args=(--synchronized-pose); fi
if (( $# )); then
    patients=("$@")
else
    patients=(s1082 s1365 s1361 s0058 s0629 s1371 s0878 s0461 s1391 s1336)
fi
for slot in $slots; do
    for case in "${patients[@]}"; do
        # The first round covers all patients before acquisition repeats.
        [[ "$slot" -le 1 || "$case" != s0629 && "$case" != s1371 ]] || continue
        (( $(date +%s) + 120 < cutoff )) || exit 0
        read -r wide short < <("$PYTHON" - "$plan/anatomical_coverage_audit.json" "$case" "$slot" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    audit = json.load(stream)[sys.argv[2]]
planned = {row["variant"]: row["session"] for row in audit["planned_sessions"] if row["slot"] == int(sys.argv[3])}
if not audit.get("centroid_order_valid"):
    planned = {}
print(planned.get("wide", "-"), planned.get("short", "-"))
PY
)
        if [[ "$wide" = - ]]; then
            echo "$case slot=$slot no eligible schedule"
            continue
        fi
        if [[ "$slot" -gt 1 && -e "$job_dir/$case.prefer-short" ]]; then
            order=("$short")
        else
            order=("$wide" "$short")
        fi
        for session in "${order[@]}"; do
            [[ "$session" != - ]] || continue
            schedule="$plan/$case/schedule/$session"
            destination="$capture_root/$case/$session"
            if [[ -e "$destination/summary.json" ]]; then
                if grep -q '"status": "PASSED"' "$destination/summary.json"; then break; fi
                continue
            fi
            if [[ -e "$destination/launcher.log" ]]; then
                echo "preserving incomplete attempt: $destination"
                continue
            fi
            mkdir -p "$destination"
            export SONOGYM_GUIDANCE_CONFIG="$schedule/guidance.yaml"
            echo "$(date -Is) $case $session start"
            seconds=$((cutoff-$(date +%s)-10))
            if (( seconds > 210 )); then seconds=210; fi
            if (( seconds < 30 )); then exit 0; fi
            rc=0
            timeout --kill-after=8 "$seconds" /usr/bin/time -v -o "$destination/resources.txt" \
                "$PYTHON" workflows/two_stage_navigation/collect_observability.py \
                "${pose_args[@]}" --headless --device cuda:0 --assets-data-dir "$SONOGYM_ASSETS_DATA_DIR" \
                --anatomy-package "$data/$case" --protocol "$schedule/actor_capture.yaml" \
                --session-id "$session" --output-dir "$destination" > "$destination/launcher.log" 2>&1 || rc=$?
            printf '%s\n' "$rc" > "$destination/exit_code.txt"
            echo "$(date -Is) $case $session exit=$rc"
            if [[ ! -s "$destination/summary.json" ]]; then
                echo "collector emitted no receipt: $destination"
                exit 2
            fi
            if [[ "$rc" -eq 0 ]] && grep -q '"status": "PASSED"' "$destination/summary.json"; then break; fi
            if [[ "$session" = "$wide" ]]; then touch "$job_dir/$case.prefer-short"; fi
        done
    done
done
