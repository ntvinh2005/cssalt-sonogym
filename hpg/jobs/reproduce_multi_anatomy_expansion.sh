#!/usr/bin/env bash
set -euo pipefail
mode="${1:?plan, primary, label, continuation, final, or validation-review}"
root="${2:?project root with historical artifacts}"
study="${3:?destination outside the tracked source tree}"
cutoff="${4:?campaign cutoff epoch seconds}"
upstream="$root/artifacts"
runtime="$root-runtime"
packages="$root-data/TotalSegmentator/v2.0.1-subset-10047263/sonogym-phase31"
approval="$upstream/multi-anatomy-m1-fit-232005/annotation_decision.json"
exposure="$upstream/multi-anatomy-010738/catalog/historical_exposure.json"
machine="$upstream/mbb-direct-target-autonomous-072551/robot-53628524/context/machine-config.env"
cases=(s0878 s1361 s1391 s1336)
mkdir -p "$study"
deadline="$(date -d "@$((cutoff - 600))" +%FT%T)"
submit=(sbatch --parsable --deadline="$deadline")
case "$mode" in
    plan)
        "${submit[@]}" --output="$study/plan-%j.log" hpg/jobs/multi_anatomy_expansion_plan.sbatch \
            "$study/development" "$runtime" "$packages" "$approval" "$exposure" "$cutoff" "${cases[@]}"
        ;;
    primary)
        dependency="${5:?preparation job ID}"
        "${submit[@]}" --dependency="afterany:$dependency" --array=0-3%1 --output="$study/capture-%A_%a.log" \
            --export="ALL,SONOGYM_CONFIG_FILE=$machine" hpg/jobs/multi_anatomy_expansion_capture.sbatch \
            "$study/development" "$((cutoff - 600))" "${cases[@]}"
        ;;
    label|final)
        dependency="${5:?capture job or array ID}"
        step="$mode"
        if [[ "$mode" == label ]]; then step=primary; fi
        "${submit[@]}" --dependency="afterany:$dependency" --output="$study/evaluate-$step-%j.log" \
            hpg/jobs/multi_anatomy_expansion_evaluate.sbatch "$step" "$study" "$runtime" "$packages" "$upstream" "$cutoff"
        ;;
    continuation)
        eligible=()
        for case in "${cases[@]}"; do
            if [[ -f "$study/continuation/$case/plan.json" ]]; then eligible+=("$case"); fi
        done
        (( ${#eligible[@]} > 0 )) || exit 0
        "${submit[@]}" --array="0-$(("${#eligible[@]}" - 1))%1" --output="$study/continuation-%A_%a.log" \
            --export="ALL,SONOGYM_CONFIG_FILE=$machine" hpg/jobs/multi_anatomy_expansion_capture.sbatch \
            "$study/continuation" "$((cutoff - 1200))" "${eligible[@]}"
        ;;
    validation-review)
        export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
        export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
        export MPLBACKEND=Agg MPLCONFIGDIR="$study/.matplotlib"
        "$runtime/envs/sonogym/bin/python" -m workflows.multi_anatomy.expansion_validation \
            --phase32 "$upstream/multi-anatomy-annotation-20261202T044557Z" --packages "$packages" \
            --reader-a "$study/validation-reader-a" --reader-b "$study/validation-reader-b" \
            --output "$study/validation-review-sealed"
        ;;
    *) exit 2 ;;
esac
