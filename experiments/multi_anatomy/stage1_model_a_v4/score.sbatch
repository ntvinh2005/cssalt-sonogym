#!/usr/bin/env bash
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
prior="${3:?}"
out="${4:?}"
stage="${5:?}"
shift 5
dir=experiments/multi_anatomy/stage1_model_a_v4
case "$stage" in
  historical)
    arms=(HISTORICAL A B C D)
    exec bash "$dir/runtime.sbatch" "$runtime" score "$root" "$prior" "$out" historical "${arms[${SLURM_ARRAY_TASK_ID:?}]}"
    ;;
  postselection)
    arms=(HISTORICAL A B C D V3_CONTROL FULL)
    arm="${arms[${SLURM_ARRAY_TASK_ID:?}]}"
    scope=independent
    if [[ "$arm" == V3_CONTROL || "$arm" == FULL ]]; then scope=all; fi
    exec bash "$dir/runtime.sbatch" "$runtime" score "$root" "$prior" "$out" "$scope" "$arm"
    ;;
  real)
    exec bash "$dir/runtime.sbatch" "$runtime" real "$root" "$prior" "$out" "$@" "${SLURM_ARRAY_TASK_ID:?}"
    ;;
  *)
    exit 2
    ;;
esac
