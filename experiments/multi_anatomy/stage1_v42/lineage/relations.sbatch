#!/bin/bash
#SBATCH --job-name=sg-v42-e2-ancestry
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-dev,hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=01:35:00
#SBATCH --output=artifacts/stage1-v42/lineage/job-%j.log
source experiments/multi_anatomy/stage1_v42/lineage/environment.sh
folds="$shared/cssalt-sonogym-v40/artifacts/stage1-v40/global_vertebra/cache/folds.json"
sha256sum experiments/multi_anatomy/stage1_v42/lineage/{relations.py,semantic.py,environment.sh} > "$lane_dir/source-$SLURM_JOB_ID.sha256"
"$python" -m "$v42_package.relations" "${base[@]}" --folds "$folds" --detector "${1:-scratch}" "${@:2}"
