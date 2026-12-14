#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
action="$4"
shift 4
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v32.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
tar -xzf "$out/base.tar.gz" -C "$stage"
tar -xzf "$out/overlay.tar.gz" -C "$stage"
cd "$stage"
run() {
    local module="$1"
    shift
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "workflows.multi_anatomy.stage1_landmark_v32${module}" "$root" "$out" "$@"
}
case "$action" in
    inventory|score|repair|repair-score|observation) run "" "$action" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@" ;;
    round1|summary|nested|features|check-actor-seals) run "" "$action" "$@" ;;
    pilot-prepare) run _pilot prepare ;;
    pilot-score) run _pilot score ;;
    pilot-actor) run _pilot actor --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@" ;;
    hard-fold) run _training_gate fold --shard "${SLURM_ARRAY_TASK_ID:-0}" ;;
    hard-summary) run _training_gate summary ;;
    verify)
        for pattern in 'test_stage1_landmark*.py' 'test_stage1_model_a_v[23].py'; do
            bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p "$pattern" -v
        done ;;
    viewer)
        run _review viewer
        node=/apps/nodejs/22.12.0/bin/node
        "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
        "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
            "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" V32-E0 ;;
    package)
        tar -xzf "$out/reports.tar.gz" -C "$stage"
        run _review package ;;
    *) exit 2 ;;
esac
