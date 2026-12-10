#!/usr/bin/env bash
#SBATCH --job-name=sg-v152-eval
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
study=experiments/multi_anatomy/stage1_model_c_v15_2
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_transition_v152_evaluate "$root" "$out" "$@"
}
run integrate
bash "$study/data.sbatch" "$runtime" "$root" "$out" held-labels
run evaluate
