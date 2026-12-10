#!/usr/bin/env bash
#SBATCH --job-name=sg-v152-model-c
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=14G
#SBATCH --time=00:25:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
study=experiments/multi_anatomy/stage1_model_c_v15_2
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_transition_v152_model "$root" "$out" "$@"
}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for arm in C1 C2; do
    run train --arm "$arm" >"$out/logs/train-$arm.log" 2>&1
    run calibration --arm "$arm" >"$out/logs/validation-$arm.log" 2>&1
done
run calibrate
bash "$study/data.sbatch" "$runtime" "$root" "$out" held-public
for arm in C1 C2; do
    run held --arm "$arm" >"$out/logs/inference-$arm.log" 2>&1
done
run freeze
