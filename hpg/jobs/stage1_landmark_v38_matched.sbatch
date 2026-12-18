#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:06:00
set -euo pipefail
runtime="$1"
archive="$2"
root="$3"
prior="$4"
out="$5"
tmp=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/v38-matched.XXXXXX")
trap 'rm -r -- "$tmp"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$tmp/matplotlib"
sha256sum "$archive"
tar -xzf "$archive" -C "$tmp"
cd "$tmp"
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
status=0
"$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.stage1_landmark_v38_matched "$root" "$prior" "$tmp/results" || status=$?
if [[ -d "$tmp/results" ]]; then
    mkdir -p "$out"
    cp -a "$tmp/results/." "$out"
fi
exit "$status"
