#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:25:00
set -euo pipefail
runtime="${1:?SonoGym runtime}"
data="${2:?V10.1 dataset}"
out="${3:?V11 output}"
shift 3
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 2 ]]
failure=0
for arm in "$@"; do
    status=0
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
        -m workflows.multi_anatomy.stage1_landmark_v11_run train "$data" "$out" --arm "$arm" || status=$?
    printf '%s %s\n' "$arm" "$status" >>"$out/training-${SLURM_JOB_ID}.status"
    if (( status != 0 )); then failure=1; fi
done
exit "$failure"
