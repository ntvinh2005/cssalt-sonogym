#!/usr/bin/env bash
#SBATCH --job-name=sg-b-v6-review
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:09:00
set -euo pipefail
runtime="${1:?}"
source="${2:?}"
v5="${3:?}"
v51="${4:?}"
prior="${5:?}"
out="${6:?}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-v6-$SLURM_JOB_ID"
python="$runtime/envs/sonogym/bin/python"
"$python" -m unittest -v tests.test_stage1_landmark_v6 tests.test_stage1_landmark_v51 |& tee "$out/regression.txt"
"$python" -m workflows.multi_anatomy.stage1_landmark_v6_evaluate "$source" "$v51" "$out"
"$python" -m workflows.multi_anatomy.stage1_landmark_v6_review "$source" "$v5" "$v51" "$prior" "$out" render
