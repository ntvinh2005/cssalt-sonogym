#!/usr/bin/env bash
set -euo pipefail
runtime="${1:?}"
shift
case_dir="$PWD/experiments/multi_anatomy/stage1_model_a_v4"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$case_dir:$PWD/experiments/multi_anatomy/stage1_model_a_domain_randomization"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="${SLURM_TMPDIR:-$PWD/artifacts/model-a-v4}/mpl-v4-${SLURM_JOB_ID:-manual}"
program="${1:?}"
shift
exec "$runtime/envs/sonogym/bin/python" "$case_dir/$program.py" "$@"
