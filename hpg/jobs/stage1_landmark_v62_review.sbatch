#!/usr/bin/env bash
#SBATCH --job-name=sg-v62-review
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:08:00
set -euo pipefail
runtime="${1:?}"
source="${2:?}"
v6="${3:?}"
v61="${4:?}"
out="${5:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-v62-$SLURM_JOB_ID"
python="$runtime/envs/sonogym/bin/python"
"$python" -m unittest -v tests.test_stage1_landmark_v62 tests.test_stage1_landmark_v61 |& tee "$out/regression.txt"
"$python" -m workflows.multi_anatomy.stage1_landmark_v62_review "$source" "$v6" "$v61" "$out"
