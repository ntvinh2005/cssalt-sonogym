#!/usr/bin/env bash
#SBATCH --job-name=sg_mbb_target_guided
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=30G
#SBATCH --time=00:25:00

set -euo pipefail
checkout="$PWD"
# Limit SonoGym and the submitting user's other work on the shared account.
project_cpus=$(squeue -A anest-dept --states=RUNNING,COMPLETING,CONFIGURING -h -o '%u|%j|%C' |
    awk -F'|' -v owner="$USER" '$1 == owner || $2 ~ /^(sg_|sonogym)/ {cores += $3} END {print cores+0}')
[[ "$project_cpus" -le 4 ]]
source "$checkout/hpg/jobs/common.sh"
SONOGYM_PROJECT_DIR="$checkout"
export SONOGYM_GUIDANCE_CONFIG="$checkout/config/guidance_baseline.yaml"
export PYTHONPATH="$checkout/source/spinal_surgery:$SONOGYM_RUNTIME_DIR/envs/stage1-python:$checkout/source/spinal_surgery/spinal_surgery/evaluation:$checkout:$checkout/workflows/two_stage_navigation"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/sonogym-mbb-target-guided-$SLURM_JOB_ID"
export PYTHONDONTWRITEBYTECODE=1

study="${1:?Study output directory}"
schedule="${2:?Sealed schedule JSON}"
schedule_sha="${3:?SHA-256 of the sealed schedule}"
protocol_sha="${4:?SHA-256 of the frozen configuration}"
stop_epoch="${5:?Timestamp after which an acquisition cannot start}"
record="${6:-yes}"
protocol=experiments/unity_two_stage_transfer/mbb_target_guided_acquisition_v1.json
[[ "$(git rev-parse HEAD)" == "${MBB_CAPTURE_COMMIT:?Expected execution revision}" ]]
[[ "$(sha256sum "$protocol" | cut -d' ' -f1)" == "$protocol_sha" ]]
[[ "$(sha256sum "$schedule" | cut -d' ' -f1)" == "$schedule_sha" ]]
[[ "$(sha256sum "$SONOGYM_GUIDANCE_CONFIG" | cut -d' ' -f1)" == "468ff865b17aa20ca685254f13ad00d300fed3b1932dd173f8d38a0a9eb834cb" ]]

destination="$study/capture-$SLURM_JOB_ID"
capture_run_context "$destination"
cp "$protocol" "$schedule" "$destination/context/"
sha256sum "$protocol" "$schedule" "$SONOGYM_GUIDANCE_CONFIG" > "$destination/context/input.sha256"
visual=()
if [[ "$record" == yes ]]; then
    visual=(--enable_cameras --record-robot)
fi
trap 'capture_run_end "$destination"' EXIT
"$PYTHON" -m workflows.mbb_target_guided.capture \
    --protocol "$protocol" --protocol-sha256 "$protocol_sha" \
    --schedule "$schedule" --schedule-sha256 "$schedule_sha" \
    --stop-epoch "$stop_epoch" --headless --device cuda:0 "${visual[@]}" \
    --output "$destination/session"
