#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:25:00
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
source="$4"
shift 4
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v33-information.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$stage/matplotlib"
sha256sum "$source"
tar -xzf "$source" -C "$stage"
cd "$stage"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
python="$runtime/envs/sonogym/bin/python"
for action in "$@"; do
    if [[ "$action" == information ]]; then
        "$python" -m workflows.multi_anatomy.stage1_landmark_v33_information "$root" "$out/acquisition"
    elif [[ "$action" == learned ]]; then
        "$python" -m workflows.multi_anatomy.stage1_landmark_v33_information "$root" "$out/acquisition" --learned-readout "$out/nested"
    elif [[ "$action" == evaluate ]]; then
        "$python" -m workflows.multi_anatomy.stage1_landmark_v33_evaluate "$root" "$out"
    elif [[ "$action" == assets || "$action" == training ]]; then
        "$python" -m workflows.multi_anatomy.stage1_landmark_v33_training_data "$root" "$out/dataset" "$out/nested" "$action"
    else
        exit 64
    fi
done
