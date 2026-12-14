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
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "workflows.multi_anatomy.stage1_landmark_v27$1" "$root" "$out" "${@:2}"
}
shard="${SLURM_ARRAY_TASK_ID:-0}"
case "$action" in
  prepare|lock-method|summary) run _evaluate "$action" ;;
  baseline) run "" baseline --shard "$shard" "$@" ;;
  fit-score) run _evaluate fitting --shard "$shard" "$@" ;;
  held-score) run _evaluate held --shard "$shard" "$@" ;;
  fitting|held)
    run "" "$action" --shard "$shard" "$@"
    run _evaluate "$action" --shard "$shard" "$@"
    ;;
  tests)
    for pattern in 'test_stage1_landmark*.py' 'test_stage1_model_a_v[23].py'; do
      bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p "$pattern" -v
    done
    ;;
  viewer)
    run _review viewer
    node=/apps/nodejs/22.12.0/bin/node
    "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
    "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
      "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" V27-Selected-G1
    ;;
  package) run _review package ;;
esac
