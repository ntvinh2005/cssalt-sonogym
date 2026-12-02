#!/usr/bin/env bash
#SBATCH --job-name=sg_recovery_evaluate
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:14:00
set -euo pipefail
mode="${1:?geometry, standard, depth, or review}"
previous="${2:?previous zero-shot study}"
study="${3:?output directory}"
runtime="${4:?SonoGym runtime}"
packages="${5:?patient packages}"
review="${6:?sealed reference directory}"
training="${7:?frozen M1 training artifact}"
t4="${8:?frozen T4 initialization}"
cutoff="${9:?absolute epoch cutoff}"
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$study/.matplotlib"
(( $(date +%s) + 30 < cutoff ))
git rev-parse HEAD
py="$runtime/envs/sonogym/bin/python"
common=(--previous "$previous" --study "$study" --packages "$packages" --review "$review")
case "$mode" in
    geometry)
        "$py" -m workflows.multi_anatomy.depth_recovery prepare "${common[@]}"
        ;;
    standard)
        shopt -s nullglob
        models="$training/run-53623441/models"
        for episode in "$study"/s1365/episode-* "$study"/s1082/episode-*; do
            (( $(date +%s) + 30 < cutoff ))
            frames="$episode/capture/public/frames.jsonl"
            if [[ -s "$frames" ]] && rg -q '"image_valid": true' "$frames" && [[ ! -e "$episode/inference/prediction_seal.json" ]]; then
                "$py" -m workflows.multi_anatomy.zero_shot_inference \
                    --public "$episode/capture/public" --m1 "$models/M1.pt" \
                    --frozen "$models/frozen.json" --t4 "$t4" --output "$episode/inference"
            fi
        done
        "$py" -m workflows.multi_anatomy.recovery_dataset "${common[@]}" --results "$study/results"
        ;;
    depth)
        "$py" -m workflows.multi_anatomy.depth_recovery score "${common[@]}"
        ;;
    review)
        "$py" -m workflows.multi_anatomy.recovery_review --previous "$previous" --study "$study" --packages "$packages"
        ;;
    *)
        echo "Unknown recovery evaluation mode" >&2
        exit 2
        ;;
esac
