#!/usr/bin/env bash
#SBATCH --job-name=sg-v51-review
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
prior="${4:?}"
out="${5:?}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-v51-$SLURM_JOB_ID"
python="$runtime/envs/sonogym/bin/python"
"$python" -m unittest -v tests/test_stage1_landmark_v51.py tests/test_stage1_landmark_v5.py |& tee "$out/regression.txt"
"$python" -m workflows.multi_anatomy.stage1_landmark_v51_evaluate "$source" "$v5" "$out"
"$python" -m workflows.multi_anatomy.stage1_landmark_v51_review "$source" "$v5" "$prior" "$out"
