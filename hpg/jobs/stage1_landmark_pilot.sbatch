#!/usr/bin/env bash
#SBATCH --job-name=sg-lm-pilot
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:22:00
set -euo pipefail
runtime="${1:?Pinned runtime}"
prior="${2:?Scaled reconstruction}"
study="${3:?Campaign directory}"
python="$runtime/envs/sonogym/bin/python"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/sg-lm-$SLURM_JOB_ID"
"$python" -m unittest -v tests/test_stage1_3d_landmarks.py tests/test_stage1_scaled_surface.py tests/test_stage1_multilane.py tests/test_stage1_learned_surface.py 2>&1 | tee "$study/regression.txt"
if [[ "${4:-}" == resume-calibration ]]; then
    steps=(calibrate predict evaluate)
else
    "$python" -u -m workflows.multi_anatomy.stage1_landmark_observability observe "$prior" "$study" --review "$study/annotation_review.json"
    steps=(gate fit predict evaluate)
fi
for step in "${steps[@]}"; do
    "$python" -u -m workflows.multi_anatomy.stage1_landmark_model_b "$step" "$prior" "$study"
done
"$python" -u -m workflows.multi_anatomy.stage1_landmark_review "$prior" "$study"
