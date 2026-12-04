#!/usr/bin/env bash
#SBATCH --job-name=sg-lm-model-a
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:27:00
set -euo pipefail
runtime="${1:?Runtime}"
prior="${2:?Scaled surface study}"
study="${3:?Campaign}"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
"$runtime/envs/sonogym/bin/python" -u -m workflows.multi_anatomy.stage1_landmark_model_a "$prior" "$study"
