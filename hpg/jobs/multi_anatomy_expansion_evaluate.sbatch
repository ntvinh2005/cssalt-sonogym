#!/usr/bin/env bash
#SBATCH --job-name=sg_expansion_evaluate
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:15:00
set -euo pipefail
mode="${1:?primary or final}"
study="${2:?campaign directory}"
runtime="${3:?SonoGym runtime}"
packages="${4:?patient package directory}"
artifacts="${5:?historical artifacts directory}"
cutoff="${6:?absolute epoch cutoff}"
py="$runtime/envs/sonogym/bin/python"
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$study/.matplotlib"
git rev-parse HEAD
label_batch() {
    local name="$1"
    shift
    for case in "$@"; do
        (( $(date +%s) + 45 < cutoff )) || return 3
        [[ -f "$study/$name/$case/plan.json" ]] || continue
        [[ ! -f "$study/$name/$case/labeling_report.json" ]] || continue
        if ! "$py" -m workflows.multi_anatomy.expansion_label --study "$study/$name" --packages "$packages" --case "$case"; then
            echo "Labeling failed for $name/$case" >&2
        fi
    done
}
development=(s0878 s1361 s1391 s1336)
case "$mode" in
    primary)
        label_batch development "${development[@]}"
        for case in "${development[@]}"; do
            (( $(date +%s) + 60 < cutoff )) || exit 3
            [[ -f "$study/development/$case/labeling_report.json" ]] || continue
            if ! "$py" -m workflows.multi_anatomy.expansion_plan --primary "$study/development" \
                    --study "$study/continuation" --packages "$packages" --case "$case"; then
                echo "Continuation preparation failed for $case" >&2
            fi
        done
        ;;
    final)
        label_batch development "${development[@]}"
        label_batch continuation "${development[@]}"
        label_batch validation s0629 s1371
        "$py" -m workflows.multi_anatomy.expansion_registry --study "$study" \
            --historical "$artifacts/mbb-target-guided-053242" --recovery "$artifacts/multi-anatomy-acquisition-recovery-190236" \
            --training "$artifacts/mbb-direct-target-training-064121" --fit "$artifacts/multi-anatomy-m1-fit-232005" \
            --matched "$artifacts/mbb-direct-target-autonomous-072551" --output "$study/results"
        "$py" -m workflows.multi_anatomy.expansion_review --study "$study" --packages "$packages" --output "$study/figures"
        ;;
    *) exit 2 ;;
esac
