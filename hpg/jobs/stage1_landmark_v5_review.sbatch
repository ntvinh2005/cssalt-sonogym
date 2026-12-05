#!/usr/bin/env bash
#SBATCH --job-name=sg-v5-review
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=9G
#SBATCH --time=00:16:00
set -euo pipefail
runtime="${1:?Runtime}"
source_data="${2:?Landmark study}"
v2="${3:?Model B V2 study}"
prior="${4:?Raster study}"
out="${5:?V5 output}"
python="$runtime/envs/sonogym/bin/python"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLBACKEND=Agg MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-v5-$SLURM_JOB_ID"
"$python" -m unittest -v tests/test_stage1_landmark_v5.py tests/test_stage1_landmark_v4.py |& tee "$out/regression.txt"
"$python" -m workflows.multi_anatomy.stage1_landmark_v5_evaluate "$source_data" "$v2" "$out"
"$python" -m workflows.multi_anatomy.stage1_landmark_v5_review "$source_data" "$v2" "$prior" "$out"
