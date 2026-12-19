#!/usr/bin/env bash
set -euo pipefail
runtime="${1:?}"
project="${2:?}"
out="${3:?}"
checkout="$PWD"
mapfile -t cohort < "$out/acquisition_cases.txt"
[[ "${#cohort[@]}" == 44 ]]
sid="${cohort[${SLURM_ARRAY_TASK_ID:?}]}"
[[ "$sid" =~ ^s[0-9]{4,6}$ ]]
data="$out/cases/$sid"
parts="$out/partitions.json"
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v101_acquisition)
"${run[@]}" prepare "$data" "$parts" "$sid" "$out/native/$sid"
if [[ ! -s "$data/capture.sha256" ]]; then
    for stage in preflight raster; do
        path="$data/acquisitions/${sid}_${stage}"
        if [[ -e "$path" ]]; then
            mv -T -- "$path" "$path.partial-$SLURM_JOB_ID"
        fi
    done
    export SONOGYM_ALLOWED_CAPTURE_CPUS=2
    export SONOGYM_PREFLIGHT_TIMEOUT_SECONDS=300
    # Isaac startup expects a Blue checkout. All new files and traces still go to the V4 worktree.
    baseline="$project/artifacts/stage1-model-a-v3-20261211/checkout"
    (
        cd "$baseline"
        bash hpg/jobs/stage1_scaled_capture.sbatch "$project/.sonogym.env" "$data" "$data/packages" \
            "$(( $(date +%s) + SONOGYM_PREFLIGHT_TIMEOUT_SECONDS + 635 ))" "$sid"
    )
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$checkout:$checkout/workflows/two_stage_navigation:$checkout/source/spinal_surgery/spinal_surgery/evaluation"
"$runtime/envs/sonogym/bin/python" - "$data" "$parts" "$sid" <<'PY'
from pathlib import Path
import sys
from workflows.multi_anatomy.stage1_landmark_v101_acquisition import verify_capture
data, partition, sid = sys.argv[1:]
result = verify_capture(Path(data), Path(partition), sid)
summary = result["sessions"]["raster"]
if summary["valid_raster_samples"] < 480 or summary["lanes_with_observations"] < 12:
    raise SystemExit(f"Unsuitable raster coverage {sid}: {summary['valid_raster_samples']} frames")
print("Synchronized capture passed", sid, summary["valid_raster_samples"], summary["lanes_with_observations"])
PY
