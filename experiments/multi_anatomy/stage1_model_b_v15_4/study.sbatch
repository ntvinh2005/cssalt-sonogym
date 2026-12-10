#!/usr/bin/env bash
#SBATCH --job-name=sg-v154-study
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
folds=(fold-0 fold-1 fold-2 fold-3)
history=(calibration retrospective)
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "workflows.multi_anatomy.stage1_transition_v154_$1" "$root" "$out" "${@:2}"
}
batch() {
    local module="$1" step="$2" stage pid status=0
    shift 2
    local -a pids=()
    for stage in "$@"; do
        run "$module" "$step" --stage "$stage" >"$out/logs/$module-$step-$stage.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    return "$status"
}
run data -2
run oracle observe
batch oracle fit "${folds[@]}"
batch oracle actor "${folds[@]}"
batch evaluate score "${folds[@]}"
run evaluate decide
batch oracle fit "${history[@]}"
batch oracle actor "${history[@]}"
batch evaluate score "${history[@]}"
run evaluate reproduce
if python3 -c 'import json,sys; raise SystemExit(not json.load(open(sys.argv[1]))["sensitivity"])' "$out/development.json"; then
    batch oracle sensitivity "${folds[@]}"
    batch oracle sensitivity "${history[@]}"
    batch evaluate sensitivity "${folds[@]}"
    batch evaluate sensitivity "${history[@]}"
fi
