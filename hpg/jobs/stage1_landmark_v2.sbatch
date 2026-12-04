#!/usr/bin/env bash
#SBATCH --job-name=sg-model-b-v2
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:30:00
set -euo pipefail
runtime="${1:?Pinned runtime}"
source="${2:?Frozen Model B pilot}"
prior="${3:?Scaled reconstruction}"
out="${4:?V2 study}"
stage="${5:?Stages: audit or fit}"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sg-model-b-v2-$SLURM_JOB_ID"
python="$runtime/envs/sonogym/bin/python"
case "$stage" in
  audit)
    for run in prepare diagnose; do
      "$python" -u -m workflows.multi_anatomy.stage1_landmark_v2_data "$run" "$source" "$prior" "$out"
    done
    ;;
  fit)
    "$python" -m unittest -v tests/test_stage1_landmark_v2.py tests/test_stage1_3d_landmarks.py |& tee "$out/regression.txt"
    for run in fit predict evaluate; do
      "$python" -u -m workflows.multi_anatomy.stage1_landmark_v2 "$run" "$source" "$prior" "$out"
    done
    ;;
  *) exit 2 ;;
esac
