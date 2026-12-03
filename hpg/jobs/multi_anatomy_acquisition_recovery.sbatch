#!/usr/bin/env bash
#SBATCH --job-name=sg_acquisition_recovery
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:29:00
set -euo pipefail
checkout="$PWD"
source hpg/jobs/common.sh
SONOGYM_PROJECT_DIR="$checkout"
study="${1:?study directory}"
case="${2:?subject}"
cutoff="${3:?capture cutoff in epoch seconds}"
case "$case" in
    s1365|s1082|s0058-depth|s0878|s1361|s1391|s1336|s0629|s1371) ;;
    *) exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export MPLCONFIGDIR="$study/.matplotlib"
export SONOGYM_GUIDANCE_CONFIG="$checkout/config/guidance_baseline.yaml"
context="$study/job-$SLURM_JOB_ID"
capture_run_context "$context"
trap 'capture_run_end "$context"' EXIT
shopt -s nullglob
for root in "$study/$case"/episode-*; do
    (( $(date +%s) + 75 < cutoff )) || exit 3
    if [[ -e "$root/capture" ]]; then continue; fi
    (cd "$root" && sha256sum --check primary_manifest.sha256)
    export SONOGYM_GUIDANCE_CONFIG="$root/guidance.yaml"
    "$PYTHON" - "$root" <<'PY'
import sys
from pathlib import Path
from workflows.mbb_direct_sonographic.prepare import read_json, verify
folder = Path(sys.argv[1])
protocol = read_json(folder / "protocol.json")
schedule = read_json(folder / "primary_manifest.json")
verify(folder / "guidance.yaml", protocol["guidance_sha256"])
verify(folder / "protocol.json", schedule["configuration_sha256"])
verify(folder / "survey.json", schedule["survey_sha256"])
PY
    stop=$(( $(date +%s) + 420 ))
    if (( stop > cutoff )); then stop="$cutoff"; fi
    if ! timeout --kill-after=10 "$((stop-$(date +%s)+15))" "$PYTHON" -m workflows.mbb_target_guided.capture \
        --protocol "$root/protocol.json" --protocol-sha256 "$(sha256sum "$root/protocol.json" | cut -d' ' -f1)" \
        --schedule "$root/primary_manifest.json" --schedule-sha256 "$(cut -d' ' -f1 "$root/primary_manifest.sha256")" \
        --stop-epoch "$stop" --record-robot --enable_cameras --headless --device cuda:0 --output "$root/capture" \
        > "$root/capture.log" 2>&1; then
        echo "$root capture returned nonzero, retaining its receipts"
    fi
done
