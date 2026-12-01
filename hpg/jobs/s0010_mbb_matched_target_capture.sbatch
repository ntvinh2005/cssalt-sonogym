#!/usr/bin/env bash
#SBATCH --job-name=sg_matched_target
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:25:00

set -euo pipefail
checkout="$PWD"
project_cpus=$(squeue -A anest-dept --states=RUNNING,COMPLETING,CONFIGURING -h -o '%u|%j|%C' |
    awk -F'|' -v owner="$USER" '$1 == owner || $2 ~ /^(sg_|sonogym)/ {cores += $3} END {print cores+0}')
[[ "$project_cpus" -le 4 ]]
source "$checkout/hpg/jobs/common.sh"
SONOGYM_PROJECT_DIR="$checkout"
export SONOGYM_GUIDANCE_CONFIG="$checkout/config/guidance_baseline.yaml"
export PYTHONPATH="$checkout/source/spinal_surgery:$SONOGYM_RUNTIME_DIR/envs/stage1-python:$checkout/source/spinal_surgery/spinal_surgery/evaluation:$checkout:$checkout/workflows/two_stage_navigation"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/sonogym-matched-target-$SLURM_JOB_ID"
study="${1:?Study path}"
cutoff="${2:?Absolute stop epoch}"
seal="${3:?SHA-256 of the manifest-of-checksums}"
[[ "$(git rev-parse HEAD)" == "${MBB_VERIFY_COMMIT:?Expected acquisition commit}" ]]
[[ "$(sha256sum "$study/plan/SHA256SUMS" | cut -d' ' -f1)" == "$seal" ]]
(cd "$study/plan" && sha256sum -c SHA256SUMS)
[[ "$(sha256sum "$SONOGYM_GUIDANCE_CONFIG" | cut -d' ' -f1)" == "468ff865b17aa20ca685254f13ad00d300fed3b1932dd173f8d38a0a9eb834cb" ]]
out="$study/capture-$SLURM_JOB_ID"
capture_run_context "$out"
trap 'capture_run_end "$out"' EXIT
protocol="$study/plan/capture_protocol.json"
protocol_sha=$(sha256sum "$protocol" | cut -d' ' -f1)
for pass in pass1 pass2 pass3 pass4; do
    if (( $(date +%s) + 150 >= cutoff )); then
        printf '%s\n' "$pass skipped_at_cutoff" >> "$out/execution.txt"
        break
    fi
    plan="$study/plan/${pass}_manifest.json"
    plan_sha=$(sha256sum "$plan" | cut -d' ' -f1)
    code=0
    "$PYTHON" -m workflows.mbb_target_guided.capture --protocol "$protocol" --protocol-sha256 "$protocol_sha" \
        --schedule "$plan" --schedule-sha256 "$plan_sha" --stop-epoch "$cutoff" \
        --headless --device cuda:0 --output "$out/$pass" || code=$?
    printf '%s %s\n' "$pass" "$code" >> "$out/execution.txt"
done
