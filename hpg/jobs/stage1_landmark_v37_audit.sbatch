#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:08:00
set -euo pipefail
runtime="$1"
archive="$2"
shift 2
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/v37-audit.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$stage/matplotlib"
sha256sum "$archive"
tar -xzf "$archive" -C "$stage"
cd "$stage"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
"$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v37_audit "$1" "$2" "$3/preflight" --preflight
"$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v37_audit "$@"
