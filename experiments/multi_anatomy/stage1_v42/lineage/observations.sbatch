#!/bin/bash
#SBATCH --job-name=sg-v42-observations
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gpus=l4:1
#SBATCH --mem=12G
#SBATCH --time=00:55:00
#SBATCH --output=artifacts/stage1-v42/lineage/job-%j.log
source experiments/multi_anatomy/stage1_v42/lineage/environment.sh
sha256sum experiments/multi_anatomy/stage1_v42/lineage/{reconstruct.py,dual.py,environment.sh} > "$lane_dir/source-$SLURM_JOB_ID.sha256"
if [[ "${1:-scratch}" == scratch ]]; then
  "$python" -m "$v42_package.reconstruct" inventory "${reconstruct[@]}"
  "$python" -m "$v42_package.reconstruct" fit "${reconstruct[@]}"
fi
"$python" -m "$v42_package.reconstruct" replay "${reconstruct[@]}" --detector "${1:-scratch}"
