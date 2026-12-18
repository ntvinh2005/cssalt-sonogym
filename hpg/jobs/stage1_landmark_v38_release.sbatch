#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:08:00
set -euo pipefail
runtime="$1"
source="$2"
root="$3"
prior="$4"
run="$5"
action="$6"
tmp=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/v38-release.XXXXXX")
trap 'rm -r -- "$tmp"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 ]]
sha256sum "$source"
tar -xzf "$source" -C "$tmp"
cd "$tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$runtime/envs/stage1-python:$PWD:$PWD/workflows/two_stage_navigation:$PWD/source/spinal_surgery/spinal_surgery/evaluation"
export MPLCONFIGDIR="$tmp/matplotlib"
node=/apps/nodejs/22.12.0/bin/node
py="$runtime/envs/sonogym/bin/python"
review="$tmp/review"
if [[ "$action" == verify ]]; then
    mkdir -p "$tmp/checks" "$run/review"
    "$py" -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$tmp/checks/regression.log" 2>&1
    "$py" -m workflows.multi_anatomy.stage1_landmark_v38_review build "$root" "$prior" "$run" "$review"
    set +e
    SONOGYM_V38_ONLY=1 "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
        "$review/viewer" "$review/viewer" "$tmp/checks" > "$tmp/checks/chromium.log" 2>&1
    status=$?
    set -e
    cp -a "$tmp/checks" "$review/"
    cp -a "$review/." "$run/review/"
    exit "$status"
elif [[ "$action" == package ]]; then
    "$py" -m workflows.multi_anatomy.stage1_landmark_v38_review package "$root" "$prior" "$run" "$run/review"
else
    exit 2
fi
