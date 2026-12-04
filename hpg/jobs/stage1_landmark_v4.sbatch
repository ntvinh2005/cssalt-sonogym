#!/usr/bin/env bash
#SBATCH --job-name=sg-model-b-v4
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=7G
#SBATCH --time=00:12:00
set -euo pipefail
runtime="${1:?Runtime}"
v1="${2:?V1 artifacts}"
v2="${3:?V2 artifacts}"
prior="${4:?Archived raster and R2}"
out="${5:?V4 output}"
python="$runtime/envs/sonogym/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sonogym-v4-$SLURM_JOB_ID"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
"$python" -m unittest -v tests/test_stage1_landmark_v4.py tests/test_stage1_landmark_v3.py |& tee "$out/regression.txt"
for step in predict evaluate; do
  "$python" -u -m workflows.multi_anatomy.stage1_landmark_v4 "$step" "$v1" "$v2" "$prior" "$out"
done
