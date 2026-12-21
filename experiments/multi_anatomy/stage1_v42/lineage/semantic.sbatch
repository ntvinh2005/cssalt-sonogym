#!/bin/bash
#SBATCH --job-name=sg-v42-jlong-ancestry
#SBATCH --account=anest-dept
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:15:00
#SBATCH --output=artifacts/stage1-v42/lineage/job-%j.log
source experiments/multi_anatomy/stage1_v42/lineage/environment.sh
folds="$shared/cssalt-sonogym-v40/artifacts/stage1-v40/global_vertebra/cache/folds.json"
sha256sum experiments/multi_anatomy/stage1_v42/lineage/{semantic.py,environment.sh} > "$lane_dir/source-$SLURM_JOB_ID.sha256"
"$python" -m "$v42_package.semantic" "$1" "${base[@]}" --folds "$folds" --detector "${2:-scratch}" "${@:3}"
