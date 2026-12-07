#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:20:00
set -euo pipefail
runtime="${1:?SonoGym runtime}"
out="${2:?V11.1 output}"
arm="${3:?B2 or J1}"
for seed in 61 113 257; do
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
        -m workflows.multi_anatomy.stage1_landmark_v111_train train "$out" "$arm" "$seed"
done
