#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=24G
#SBATCH --time=00:45:00
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
source="$4"
shift 4
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v33-nested.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 && -n "$CUDA_VISIBLE_DEVICES" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$stage/matplotlib"
tar -xzf "$source" -C "$stage"
cd "$stage"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
sha256sum "$source"
nvidia-smi --query-gpu=name,driver_version --format=csv
for action in "$@"; do
    "$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v33_nested "$action" "$root" "$out"
done
