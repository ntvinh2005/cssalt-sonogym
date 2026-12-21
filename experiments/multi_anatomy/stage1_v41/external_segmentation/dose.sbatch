#!/usr/bin/env bash
#SBATCH --job-name=sg-v41-fpn-dose
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gpus=l4:1
#SBATCH --mem=20G
#SBATCH --time=00:50:00
#SBATCH --output=artifacts/stage1-v41/external_segmentation/job-%j.log
set -euo pipefail
base=experiments/multi_anatomy/stage1_v41/external_segmentation
run=artifacts/stage1-v41
sha256sum "$base"/{run.py,source.py,bcdu.py,env.sh} > "$run/external_segmentation/source-$SLURM_JOB_ID.sha256"
for dose in 1 4; do
  bash "$base/env.sh" fit --fit-dose "$dose" --a1 "$run/data_efficiency" --methods scratch imagenet ultrabones sonogym
done
