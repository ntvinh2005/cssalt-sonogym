#!/usr/bin/env bash
set -euo pipefail
runtime="${1:?}"
out="${2:?}"
shift 2
case_dir=experiments/multi_anatomy/stage1_model_a_v4
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    arms=(A B C D)
    set -- "${arms[${SLURM_ARRAY_TASK_ID}]}"
fi
exec bash "$case_dir/runtime.sbatch" "$runtime" train "$out" "$@"
