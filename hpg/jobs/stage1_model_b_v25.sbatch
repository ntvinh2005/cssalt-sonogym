#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=00:25:00

set -euo pipefail
runtime="$1"
root="$2"
out="$3"
stage="$4"
shift 4

run_python() {
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" "$@"
}
case "$stage" in
  fit|held)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25 "$root" "$out" "$stage" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
    ;;
  lock|select)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25 "$root" "$out" "$stage" "$@"
    ;;
  summary)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25_summary "$root" "$out"
    ;;
  viewer)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25_review "$root" "$out" viewer
    node=/apps/nodejs/22.12.0/bin/node
    "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
    "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
      "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" V25
    ;;
  package)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25_review "$root" "$out" package "$@"
    ;;
  tests)
    for pattern in 'test_stage1_landmark*.py' 'test_stage1_model_a_v[23].py'; do
      run_python -m unittest discover -s tests -p "$pattern" -v
    done
    ;;
esac
