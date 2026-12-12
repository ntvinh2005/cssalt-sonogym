#!/bin/bash
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
module="$4"
shift 4
exec bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "workflows.multi_anatomy.$module" \
  "$root" "$out" "$@" --workers "${SLURM_ARRAY_TASK_COUNT:-1}" --shard "${SLURM_ARRAY_TASK_ID:-0}"
