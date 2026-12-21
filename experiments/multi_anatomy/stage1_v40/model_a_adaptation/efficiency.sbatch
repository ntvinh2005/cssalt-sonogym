#!/usr/bin/env bash
#SBATCH --job-name=sg-v40-a-efficiency
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=14G
#SBATCH --gres=gpu:l4:1
#SBATCH --time=02:30:00
#SBATCH --output=artifacts/stage1-v40/model_a_adaptation/fit-%x-%j.log
set -euo pipefail
base=experiments/multi_anatomy/stage1_v40/model_a_adaptation
sha256sum "$base"/{data,train,simulation_audit}.py "$base"/{runtime.sh,efficiency.sbatch}
for count in 1 2 4; do
    bash "$base/runtime.sh" train --method finetune --training-subject-limit "$count" \
        --fold 1 --fold 2 --fold 6 --job "$SLURM_JOB_ID"
done
bash "$base/runtime.sh" simulation_audit --device cuda --fold 0 --fold 1 \
    --method scratch --method finetune --method dense --method gradual --method replay025 --method replay100
