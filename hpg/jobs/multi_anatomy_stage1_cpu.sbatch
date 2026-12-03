#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
runtime="${1:?}"
shift
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLBACKEND=Agg MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-p1-${SLURM_JOB_ID:-manual}"
if [[ -n "${STAGE1_STOP_EPOCH:-}" ]]; then
    remaining=$((STAGE1_STOP_EPOCH - $(date +%s)))
    (( remaining > 20 )) || exit 3
    exec timeout --kill-after=10 "$remaining" "$runtime/envs/sonogym/bin/python" "$@"
fi
exec "$runtime/envs/sonogym/bin/python" "$@"
