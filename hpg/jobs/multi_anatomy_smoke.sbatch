#!/usr/bin/env bash
#SBATCH --job-name=sg_multi_anatomy_smoke
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:25:00
set -euo pipefail
checkout="$PWD"
source hpg/jobs/common.sh
SONOGYM_PROJECT_DIR="$checkout"
study="${1:?study directory}"
cache="${2:?versioned data cache}"
cutoff="${3:?absolute epoch cutoff}"
shift 3
capture_seconds="${SONOGYM_SMOKE_CAPTURE_SECONDS:-260}"
[[ "$capture_seconds" =~ ^[1-9][0-9]*$ ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD:$PWD/workflows/two_stage_navigation"
export MPLCONFIGDIR="$study/.matplotlib"
context="$study/job-$SLURM_JOB_ID"
export SONOGYM_GUIDANCE_CONFIG="$checkout/config/guidance_baseline.yaml"
capture_run_context "$context"
trap 'capture_run_end "$context"' EXIT
if [[ "$#" -eq 0 ]]; then
    mapfile -t cases < <("$PYTHON" - "$study/catalog/split.json" <<'PY'
import json,sys
print(*json.load(open(sys.argv[1]))["pilot_development"],sep="\n")
PY
)
    cases+=(s0010)
else
    cases=("$@")
fi
failure=0
for case in "${cases[@]}"; do
    (( $(date +%s) + 65 < cutoff )) || exit 3
    root="$study/smoke/$case"
    package=()
    if [[ "$case" != s0010 ]]; then
        package=(--package "$cache/sonogym-phase31/$case")
    elif [[ ! -d "$root" ]]; then
        "$PYTHON" -m workflows.multi_anatomy.smoke schedule --seed 2026122600 --output "$root"
    fi
    export SONOGYM_GUIDANCE_CONFIG="$root/guidance.yaml"
    if [[ ! -e "$root/capture/capture_summary.json" ]]; then
        stop="$(( $(date +%s) + capture_seconds ))"
        (( stop < cutoff )) || stop="$cutoff"
        if ! timeout --kill-after=10 "$((stop-$(date +%s)+15))" \
            "$PYTHON" -m workflows.mbb_target_guided.capture \
                --protocol "$root/protocol.json" --protocol-sha256 "$(sha256sum "$root/protocol.json" | cut -d' ' -f1)" \
                --schedule "$root/schedule.json" --schedule-sha256 "$(sha256sum "$root/schedule.json" | cut -d' ' -f1)" \
                --stop-epoch "$stop" --record-robot --enable_cameras --headless --device cuda:0 --output "$root/capture" \
                > "$root/capture.log" 2>&1; then
            echo "$case capture failed"
            failure=1
            continue
        fi
    fi
    if ! "$PYTHON" -m workflows.multi_anatomy.smoke inspect "${package[@]}" --output "$root" \
        --humans "$SONOGYM_RUNTIME_DIR/assets/data/HumanModels" > "$root/validation.log" 2>&1; then
        echo "$case validation failed"
        failure=1
    else
        echo "$case validation passed"
    fi
done
exit "$failure"
