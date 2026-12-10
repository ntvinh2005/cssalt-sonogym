#!/usr/bin/env bash
#SBATCH --job-name=sg-v154-views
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
mkdir -p "$out/logs"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_transition_v154_data "$root" "$out" "$1"
}
run -1
pids=()
for s in 0 1 2 3; do
    run "$s" >"$out/logs/annotation-$s.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
