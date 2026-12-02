#!/usr/bin/env bash
#SBATCH --job-name=sg_zero_shot_capture
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:43:00
set -euo pipefail
checkout="$PWD"
source hpg/jobs/common.sh
SONOGYM_PROJECT_DIR="$checkout"
study="${1:?study directory}"
cutoff="${2:?absolute epoch cutoff}"
shift 2
cases=("$@")
if [[ ${#cases[@]} -eq 0 ]]; then cases=(s1082 s1365 s0058); fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export MPLCONFIGDIR="$study/.matplotlib"
context="$study/job-$SLURM_JOB_ID"
export SONOGYM_GUIDANCE_CONFIG="$checkout/config/guidance_baseline.yaml"
capture_run_context "$context"
if [[ "${cases[0]}" == "--resume" ]]; then
    "$PYTHON" -m workflows.multi_anatomy.zero_shot_resume "$study"
    cases=(s1082/continuation s1365/continuation s0058/continuation)
elif [[ "${cases[0]}" == "--conservative" ]]; then
    cases=(s1082/conservative)
fi
trap 'capture_run_end "$context"' EXIT
for case in "${cases[@]}"; do
    (( $(date +%s) + 75 < cutoff )) || exit 3
    root="$study/$case"
    if [[ ! "$case" =~ ^s(1082|1365|0058)(/(continuation|conservative))?$ ]]; then
        echo "Unexpected pilot scope: $case" >&2
        exit 2
    fi
    if [[ ! -s "$root/primary_manifest.sha256" ]]; then
        echo "$case preparation did not produce a capture manifest"
        continue
    fi
    (cd "$root" && sha256sum --check primary_manifest.sha256)
    export SONOGYM_GUIDANCE_CONFIG="$root/guidance.yaml"
    "$PYTHON" - "$root" <<'PY'
from pathlib import Path
import json, sys
from workflows.mbb_direct_sonographic.prepare import verify
folder = Path(sys.argv[1])
cfg = json.loads((folder / "protocol.json").read_text())
verify(folder / "guidance.yaml", cfg["guidance_sha256"])
PY
    stop=$(( $(date +%s) + 720 ))
    if (( stop >= cutoff )); then stop="$cutoff"; fi
    if ! timeout --kill-after=10 "$((stop-$(date +%s)+15))" \
        "$PYTHON" -m workflows.mbb_target_guided.capture \
        --protocol "$root/protocol.json" --protocol-sha256 "$(sha256sum "$root/protocol.json" | cut -d' ' -f1)" \
        --schedule "$root/primary_manifest.json" --schedule-sha256 "$(cut -d' ' -f1 "$root/primary_manifest.sha256")" \
        --stop-epoch "$stop" --record-robot --enable_cameras --headless --device cuda:0 --output "$root/capture" \
        > "$root/capture.log" 2>&1; then
        echo "$case capture returned nonzero; retaining all receipts and continuing"
    fi
done
