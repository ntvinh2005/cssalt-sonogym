#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
action="$4"
shift 4
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "workflows.multi_anatomy.stage1_landmark_v28$1" "$root" "$out" "${@:2}"
}
case "$action" in
  lock-capacity|lock-decisions)
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v28_lock "$out" "${action#lock-}"
    ;;
  capacity) run _capacity --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@" ;;
  trace) run _decisions --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@" ;;
  score) phase="$1"; shift; run _evaluate score "$phase" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@" ;;
  summary) run _evaluate summary ;;
  viewer)
    run _review viewer
    node=/apps/nodejs/22.12.0/bin/node
    "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
    "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
      "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" V28-JLong-D1
    ;;
  package) run _review package ;;
  tests)
    for pattern in 'test_stage1_landmark*.py' 'test_stage1_model_a_v[23].py'; do
      bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p "$pattern" -v
    done
    ;;
esac
