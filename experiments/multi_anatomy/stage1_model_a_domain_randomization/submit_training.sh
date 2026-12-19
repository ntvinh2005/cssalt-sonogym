#!/usr/bin/env bash
# Submit a serialized set of matched fits after the renderer integrity pilot passes.
set -euo pipefail
runtime="${1:?runtime directory}"
root="${2:?frozen source artifacts directory}"
out="${3:?campaign output directory}"
pilot="${4:?completed pilot job ID}"
script=experiments/multi_anatomy/stage1_model_a_domain_randomization/campaign.sbatch
receipt="$out/slurm_training.tsv"

exec 9>"$out/slurm_submit.lock"
flock -n 9
(cd "$out" && sha256sum --check pilot_pass.sha256 && sha256sum --check frozen.sha256)
python3 - "$out/pilot_pass.json" "$pilot" <<'PY'
import json
import sys
from pathlib import Path

card = json.loads(Path(sys.argv[1]).read_text())
if str(card["job"]) != sys.argv[2] or card["poses"] != 256 or len(card["anatomies"]) != 4:
    raise SystemExit("Pilot receipt does not match the requested completed job")
PY
state=$(sacct -j "$pilot" -X -n -P -o State,ExitCode)
[[ "$state" == "COMPLETED|0:0" ]]
if [[ ! -f "$receipt" ]]; then
    [[ -z "$(squeue -A anest-dept -h -o '%i' -t RUNNING,COMPLETING,CONFIGURING,SUSPENDED)" ]]
    printf 'stage\tarm\tjob_id\tdependency\n' > "$receipt"
fi

submit() {
    local stage="$1" arm="$2" dependency="$3" response id
    id=$(awk -v stage="$stage" -v arm="$arm" '$1 == stage && $2 == arm {print $3}' "$receipt")
    if [[ -z "$id" ]]; then
        local options=()
        if [[ -n "$dependency" ]]; then
            options+=(--dependency="$dependency" --kill-on-invalid-dep=yes)
        fi
        response=$(sbatch --parsable "${options[@]}" --job-name="sg-a2dr-$stage-$arm" \
            --output="$out/$stage-$arm-%j.log" "$script" "$runtime" "$root" "$out" "$stage" "$arm")
        id="${response%%;*}"
        [[ "$id" =~ ^[0-9]+$ ]]
        printf '%s\t%s\t%s\t%s\n' "$stage" "$arm" "$id" "${dependency:-none}" >> "$receipt"
    fi
    printf '%s\n' "$id"
}

previous=
for arm in CONTROL E1 E2 E3a E3b; do
    generation=$(submit generate "$arm" "${previous:+afterany:$previous}")
    previous=$(submit train "$arm" "afterok:$generation")
done
cat "$receipt"
