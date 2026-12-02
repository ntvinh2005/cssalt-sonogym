#!/usr/bin/env bash
#SBATCH --job-name=sg_multi_anatomy_cpu
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:35:00
set -euo pipefail
[[ "${SLURM_JOB_ACCOUNT:-}" == "anest-dept" ]]
mode="${1:?pilot, resume-pilot or expand}"
study="${2:?study directory}"
runtime="${3:?runtime directory}"
cache="${4:?versioned data cache}"
ssm="${5:?historical shape model directory}"
cutoff="${6:?absolute epoch deadline}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$study/.matplotlib"
py="$runtime/envs/sonogym/bin/python"
catalog="$study/catalog"
record=10047263
archive="$cache/Totalsegmentator_dataset_small_v201.zip"
source_cache="$cache/native"
packages="$cache/sonogym-phase31"
mkdir -p "$catalog" "$packages"
receipt="$catalog/archive_verification.json"
[[ "$(date +%s)" -lt "$cutoff" ]]
git rev-parse HEAD
git status --short
if [[ "$mode" == pilot ]]; then
    if [[ ! -e "$archive" ]]; then
        "$py" -m workflows.multi_anatomy verify-source --record "$record" --archive "$archive.part" \
            --metadata "$cache/zenodo.json" --output "$catalog/download-part-verified.json"
        mv -n "$archive.part" "$archive"
        chmod a-w "$archive"
    fi
    "$py" -m workflows.multi_anatomy verify-source --record "$record" --archive "$archive" \
        --metadata "$cache/zenodo.json" --output "$receipt"
    "$py" -m workflows.multi_anatomy catalog --receipt "$receipt" --output "$catalog" \
        --humans "$runtime/assets/data/HumanModels" --ssm "$ssm" \
        --prior-manifest experiments/unity_two_stage_transfer/mbb_direct_target_training_v1.json \
        --prior-manifest experiments/unity_two_stage_transfer/stage2_dataset_protocol_v14.yaml \
        --prior-manifest experiments/unity_two_stage_transfer/mbb_ssm_v1.json
elif [[ "$mode" == resume-pilot ]]; then
    [[ -s "$receipt" && -s "$catalog/split.sha256" ]]
elif [[ "$mode" == expand ]]; then
    "$py" - "$study" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
wanted = json.loads((root/"catalog/split.json").read_text())["pilot_development"]
for case in wanted:
    if not json.loads((root/"smoke"/case/"smoke_validation.json").read_text())["pass"]:
        raise ValueError("pilot smoke did not pass")
PY
else
    exit 2
fi
mapfile -t cases < <("$py" - "$catalog/split.json" "$mode" <<'PY'
import json
from pathlib import Path
import sys
s = json.loads(Path(sys.argv[1]).read_text())
print(*s["pilot_development"] if sys.argv[2] in ("pilot", "resume-pilot") else s["cases"].keys(),sep="\n")
PY
)
(( ${#cases[@]} >= 3 ))
for case in "${cases[@]}"; do
    [[ "$(date +%s)" -lt "$cutoff" ]]
    "$py" -m workflows.multi_anatomy stage --receipt "$receipt" --split "$catalog/split.json" \
        --cache "$source_cache" --case "$case"
    /usr/bin/time -v "$py" -m workflows.multi_anatomy convert --source "$source_cache/$case" \
        --output "$packages/$case"
    "$py" -m workflows.multi_anatomy verify-package --package "$packages/$case"
    if [[ "$mode" == pilot || "$mode" == resume-pilot ]]; then
        seed="$((2026122601 + 10#${case#s}))"
        [[ -d "$study/smoke/$case" ]] || "$py" -m workflows.multi_anatomy.smoke schedule \
            --package "$packages/$case" --output "$study/smoke/$case" --seed "$seed"
    fi
done
