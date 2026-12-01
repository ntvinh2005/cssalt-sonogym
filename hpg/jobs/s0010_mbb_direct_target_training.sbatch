#!/usr/bin/env bash
#SBATCH --job-name=sg_direct_target_train
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:35:00

set -euo pipefail
checkout="$PWD"
project_cpus=$(squeue -A anest-dept --states=RUNNING,COMPLETING,CONFIGURING -h -o '%u|%j|%C' |
    awk -F'|' -v owner="$USER" '$1 == owner || $2 ~ /^(sg_|sonogym)/ {cores += $3} END {print cores+0}')
[[ "$project_cpus" -le 4 ]]
source "$checkout/hpg/jobs/common.sh"
SONOGYM_PROJECT_DIR="$checkout"
export SONOGYM_GUIDANCE_CONFIG="$checkout/config/guidance_baseline.yaml"
export PYTHONPATH="$checkout/source/spinal_surgery:$SONOGYM_RUNTIME_DIR/envs/stage1-python:$checkout/source/spinal_surgery/spinal_surgery/evaluation:$checkout:$checkout/workflows/two_stage_navigation"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/sonogym-direct-training-$SLURM_JOB_ID"

study="${1:?Study output}"
t4="${2:?T4 checkpoint}"
stop_epoch="${3:?Acquisition cutoff epoch}"
split_sha="${4:?Frozen partition SHA256}"
plan_sha="${5:?Frozen schedule SHA256}"
plan_config_sha="${6:?Frozen acquisition protocol SHA256}"
train_config=experiments/unity_two_stage_transfer/mbb_direct_target_training_v1.json
plan="$study/prospective/prospective_manifest.json"
plan_config="$study/prospective/capture_protocol.json"
[[ "$(git rev-parse HEAD)" == "${MBB_TRAIN_COMMIT:?Expected training revision}" ]]
[[ "$(sha256sum "$study/split/split.json" | cut -d' ' -f1)" == "$split_sha" ]]
[[ "$(sha256sum "$plan" | cut -d' ' -f1)" == "$plan_sha" ]]
[[ "$(sha256sum "$plan_config" | cut -d' ' -f1)" == "$plan_config_sha" ]]
[[ "$(sha256sum "$SONOGYM_GUIDANCE_CONFIG" | cut -d' ' -f1)" == "468ff865b17aa20ca685254f13ad00d300fed3b1932dd173f8d38a0a9eb834cb" ]]

destination="$study/run-$SLURM_JOB_ID"
capture_run_context "$destination"
trap 'capture_run_end "$destination"' EXIT
cp "$train_config" "$plan" "$plan_config" "$destination/context/"
sha256sum "$t4" "$train_config" "$study/split/split.json" "$plan" "$plan_config" > "$destination/context/inputs.sha256"

"$PYTHON" -m workflows.mbb_target_training.train --config "$train_config" --split "$study/split" \
    --t4 "$t4" --output "$destination/models"
if (( $(date +%s) + 270 < stop_epoch )); then
    "$PYTHON" -m workflows.mbb_target_guided.capture --protocol "$plan_config" \
        --protocol-sha256 "$plan_config_sha" --schedule "$plan" --schedule-sha256 "$plan_sha" \
        --stop-epoch "$stop_epoch" --headless --device cuda:0 --enable_cameras --record-robot \
        --output "$destination/prospective-capture"
else
    printf '%s\n' 'Omitted pending prospective capture due to campaign time limit' > "$destination/prospective_status.txt"
fi
