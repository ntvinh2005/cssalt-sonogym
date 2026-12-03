#!/usr/bin/env bash
#SBATCH --job-name=sg_expansion_plan
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -euo pipefail
study="$1"
runtime="$2"
packages="$3"
approval="$4"
exposure="$5"
cutoff="$6"
shift 6
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$study/.matplotlib"
git rev-parse HEAD
approval_hash="$(sha256sum "$approval" | cut -d' ' -f1)"
failed=0
for case in "$@"; do
    (( $(date +%s) + 60 < cutoff )) || exit 3
    if ! "$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.expansion_plan \
            --study "$study" --packages "$packages" --approval "$approval" \
            --approval-sha256 "$approval_hash" --exposure "$exposure" --case "$case"; then
        echo "Preparation failed for $case" >&2
        failed=1
    fi
done
exit "$failed"
