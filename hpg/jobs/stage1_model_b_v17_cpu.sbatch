#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=14G
#SBATCH --time=01:50:00
#SBATCH --job-name=sg-b-v17-cpu
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
action="$4"
shift 4
call() {
  local stage="$1"
  shift
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "workflows.multi_anatomy.stage1_landmark_v17_$stage" "$root" "$out" "$@"
}
case "$action" in
  frozen)
    for stage in "$@"; do
      call actor "$stage"
      call adapt "$stage"
      if [[ "$stage" == final ]]; then call adapt final E5-control; fi
    done
    ;;
  adapted)
    call adapt final
    call adapt final E5-control
    ;;
  evaluation)
    call evaluate "$@"
    ;;
  review)
    for pattern in 'test_stage1_landmark_v17.py' 'test_stage1_landmark_v16*.py' 'test_stage1_landmark_v11*.py' 'test_stage1_landmark_v9_model.py' 'test_stage1_model_a_v[23].py'; do
      bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p "$pattern" -v
    done > "$out/regression.log" 2>&1
    call update
    call report
    ;;&
  review|publish)
    call review viewer
    node=/apps/nodejs/22.12.0/bin/node
    "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
    "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
      "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/review/verification" B3 B4 B5 \
      > "$out/browser.log" 2>&1
    call review package
    ;;
esac
