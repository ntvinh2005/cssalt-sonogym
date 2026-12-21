#!/bin/bash
#SBATCH --job-name=sg-v42-lineage-report
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --output=artifacts/stage1-v42/lineage/job-%j.log
source experiments/multi_anatomy/stage1_v42/lineage/environment.sh
folds="$shared/cssalt-sonogym-v40/artifacts/stage1-v40/global_vertebra/cache/folds.json"
detectors=("$@")
if (( ${#detectors[@]} == 0 )); then detectors=(scratch dual); fi
output="$lane_dir/evidence-${detectors[*]}"
output="${output// /-}"
mkdir -p "$output"
source_dir=experiments/multi_anatomy/stage1_v42/lineage
sha256sum "$source_dir"/{publish.py,breakdown.py,semantic.py,relations.py,environment.sh} > "$lane_dir/source-$SLURM_JOB_ID.sha256"
"$python" -m "$v42_package.publish" --out "$lane_dir" --folds "$folds" --public "$output/provenance.json" --detectors "${detectors[@]}"
"$python" -m "$v42_package.breakdown" --out "$lane_dir" --folds "$folds" --reference "$blue/artifacts/stage1-model-b-v17-20261211/evaluation" --official "$shared/sonogym-v34/repair" --output "$output/fixed_stage_breakdown.json" --private-csv "$output/per_anatomy_private.csv" --detectors "${detectors[@]}"
