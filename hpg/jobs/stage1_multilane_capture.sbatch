#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=10G
#SBATCH --time=00:32:00
set -euo pipefail
checkout="$PWD"
source hpg/jobs/common.sh
SONOGYM_PROJECT_DIR="$checkout"
campaign="$1"
packages="$2"
stop="$3"
shift 3
preflight_bound="${SONOGYM_PREFLIGHT_TIMEOUT_SECONDS:-95}"
[[ "$preflight_bound" =~ ^[1-9][0-9]{1,3}$ && "$preflight_bound" -ge 30 ]] || {
    echo "Invalid preflight process timeout" >&2
    exit 2
}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
context="$campaign/capture-job-$SLURM_JOB_ID"
capture_run_context "$context"
trap 'capture_run_end "$context"' EXIT
for patient in "$@"; do
    if [[ "$patient" == s1082 && $((stop-$(date +%s))) -lt 540 ]]; then
        echo "Optional patient $patient left unstarted by deadline"
        continue
    fi
    for stage in preflight raster; do
        left=$((stop-$(date +%s)))
        if (( left < 95 )); then exit 0; fi
        bound=575
        if [[ "$stage" == preflight ]]; then bound=$preflight_bound; fi
        (( bound <= left )) || bound=$left
        name="$(printf '%s_%s' "$patient" "$stage")"
        schedule="$campaign/prepared/schedule/$name"
        destination="$campaign/acquisitions/$name"
        mkdir -p "$destination"
        asset=()
        if [[ "$patient" != s0010 ]]; then asset=(--anatomy-package "$packages/$patient"); fi
        export SONOGYM_GUIDANCE_CONFIG="$schedule/guidance.yaml"
        echo "$(date -Is) $name start"
        rc=0
        timeout --kill-after=8 "$bound" /usr/bin/time -v -o "$destination/resources.txt" \
            "$PYTHON" workflows/two_stage_navigation/collect_observability.py \
            --synchronized-pose --raster-stop-epoch "$(( $(date +%s) + bound - 22 ))" \
            --headless --device cuda:0 --assets-data-dir "$SONOGYM_ASSETS_DATA_DIR" "${asset[@]}" \
            --protocol "$schedule/actor_capture.yaml" --session-id "$name" --output-dir "$destination" \
            > "$destination/launcher.log" 2>&1 || rc=$?
        echo "$rc" > "$destination/exit_code.txt"
        echo "$(date -Is) $name exit=$rc"
        if [[ "$stage" == preflight ]] && ! "$PYTHON" - "$destination/summary.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
row = json.loads(path.read_text())
raise SystemExit(0 if (row["status"] != "FAILED" and row.get("valid_raster_samples", 0) >= 6
                      and row.get("lanes_with_observations", 0) >= 2) else 1)
PY
        then
            echo "$patient frozen preflight criterion failed"
            break
        fi
    done
done
