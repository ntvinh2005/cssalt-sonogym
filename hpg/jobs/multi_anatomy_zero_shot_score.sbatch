#!/usr/bin/env bash
#SBATCH --job-name=sg_zero_shot_score
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:18:00
set -euo pipefail
study="${1:?study directory}"
runtime="${2:?runtime directory}"
packages="${3:?checked patient packages}"
review="${4:?sealed review directory}"
smoke="${5:?archived smoke directory}"
training="${6:?frozen M1 training artifact}"
t4="${7:?frozen T4 initialization}"
cutoff="${8:?absolute epoch cutoff}"
results="${9:-$study}"
(( $(date +%s) + 30 < cutoff ))
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
export MPLBACKEND=Agg MPLCONFIGDIR="$study/.matplotlib"
py="$runtime/envs/sonogym/bin/python"
models="$training/run-53623441/models"
pred=(--m1 "$models/M1.pt" --frozen "$models/frozen.json" --t4 "$t4")
git rev-parse HEAD
git status --short
for case in s1082 s1365 s0058; do
    for folder in "$study/$case" "$study/$case/continuation" "$study/$case/conservative"; do
        (( $(date +%s) + 30 < cutoff )) || exit 3
        root="$folder/capture"
        if [[ -s "$root/public/frames.jsonl" && ! -e "$folder/inference/prediction_seal.json" ]]; then
            if ! "$py" -m workflows.multi_anatomy.zero_shot_inference --public "$root/public" \
                "${pred[@]}" --output "$folder/inference"; then
                echo "No predictions sealed for $folder"
            fi
        fi
    done
done
"$py" -m workflows.multi_anatomy.zero_shot_evaluate \
    --study "$study" --review "$review" --packages "$packages" --smoke "$smoke" --results "$results"
old="$training/evaluation_verified/prospective"
if (( $(date +%s) + 40 < cutoff )) && [[ ! -e "$study/historical_parity/prediction_seal.json" ]]; then
    "$py" -m workflows.multi_anatomy.zero_shot_inference \
        --public "$training/run-53623441/prospective-capture/public" "${pred[@]}" \
        --frame-seal "$old/prediction_seal.json" --output "$study/historical_parity" || true
fi
