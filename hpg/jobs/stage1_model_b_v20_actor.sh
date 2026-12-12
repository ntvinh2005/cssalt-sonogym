#!/bin/bash
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
shift 3
exec bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v20 \
  "$root" "$out" --workers "${SLURM_ARRAY_TASK_COUNT:-1}" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
