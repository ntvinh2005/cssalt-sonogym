#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-a-fit
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --gres=gpu:l4:1
#SBATCH --time=04:00:00
#SBATCH --output=artifacts/stage1-v40/model_a_adaptation/fit-%x-%j.log
set -euo pipefail
mode="$1"
shift
base=experiments/multi_anatomy/stage1_v40/model_a_adaptation
date --iso-8601=seconds
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
sha256sum "$base"/{data,train}.py "$base"/{runtime.sh,fit.sbatch}
bash "$base/runtime.sh" train --method smoke --job "$SLURM_JOB_ID"
if [[ "$mode" == pilot ]]; then
    for arm in scratch finetune; do
        bash "$base/runtime.sh" train --method "$arm" --fold 1 --job "$SLURM_JOB_ID" "$@"
    done
else
    bash "$base/runtime.sh" train --method "$mode" --job "$SLURM_JOB_ID" "$@"
fi
date --iso-8601=seconds
