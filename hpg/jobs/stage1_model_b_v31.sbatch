#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:15:00
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
action="$4"
shift 4
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v31.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
tar -xzf "$out/base.tar.gz" -C "$stage"
if [[ "$action" == observe ]]; then
    mkdir -p "$stage/experiments/multi_anatomy/stage1_model_b_v31"
    cp "$out/data.py" "$stage/workflows/multi_anatomy/stage1_landmark_v31_data.py"
    cp "$out/protocol.json" "$stage/experiments/multi_anatomy/stage1_model_b_v31/protocol.json"
else
    tar -xzf "$out/overlay.tar.gz" -C "$stage"
fi
cd "$stage"
run() {
    local module="$1"
    shift
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "workflows.multi_anatomy.stage1_landmark_v31${module}" "$root" "$out" "$@"
}
case "$action" in
  observe) for phase in "$@"; do if [[ "$phase" == held ]]; then run _data held --patch-only; else run _data "$phase"; fi; done ;;
  probe) run _probe "$@" ;;
  relation) run _relation "$@" --shard "${SLURM_ARRAY_TASK_ID:-0}" ;;
  train) run _train "$@" ;;
  actor|fit-actor|controls) run _actor "$action" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@" ;;
  held-actors)
    run _actor controls --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
    run _actor actor --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@" ;;
  fit-score|select|score) run _evaluate "$action" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@" ;;
  summary) run _relation summary; run _evaluate summary ;;
  verify)
    for pattern in 'test_stage1_landmark*.py' 'test_stage1_model_a_v[23].py'; do
      bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p "$pattern" -v
    done
    ;;
  viewer)
    run _review viewer
    node=/apps/nodejs/22.12.0/bin/node
    "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
    "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
      "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" V31-A2
    ;;
  package)
    tar -xzf "$out/reports.tar.gz" -C "$stage"
    run _review package ;;
  *) exit 2 ;;
esac
