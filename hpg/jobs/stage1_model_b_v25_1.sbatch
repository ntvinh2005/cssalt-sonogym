#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=01:30:00
set -euo pipefail
runtime="$1"
root="$2"
v25="$3"
out="$4"
action="$5"
shift 5
run_python() {
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" "$@"
}
case "$action" in
  lock|audit-gate|baseline-gate)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25_1 "$root" "$v25" "$out" "$action"
    ;;
  audit|baseline|variants)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25_1 "$root" "$v25" "$out" "$action" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
    ;;
  evaluate)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25_1_evaluate "$root" "$v25" "$out"
    ;;
  tests)
    for pattern in 'test_stage1_landmark*.py' 'test_stage1_model_a_v[23].py'; do
      run_python -m unittest discover -s tests -p "$pattern" -v
    done
    ;;
  viewer)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25_1_review "$root" "$v25" "$out" viewer
    node=/apps/nodejs/22.12.0/bin/node
    "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
    "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
      "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" V25_1_D0 V25_1_D1 V25_1_D2 V25_1_D3
    ;;
  package)
    run_python -m workflows.multi_anatomy.stage1_landmark_v25_1_review "$root" "$v25" "$out" package
    ;;
esac
