#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=14G
#SBATCH --time=00:35:00
#SBATCH --job-name=sg-b-v18-review
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
action="${4:-review}"
call() {
  local stage="$1"
  shift
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m "workflows.multi_anatomy.stage1_landmark_v18_$stage" "$root" "$out" "$@"
}
case "$action" in
  review)
    for pattern in 'test_stage1_landmark_v18.py' 'test_stage1_landmark_v17.py' 'test_stage1_landmark_v16*.py'; do
      bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m unittest discover -s tests -p "$pattern" -v
    done > "$out/regression.log" 2>&1
    call report
    ;;&
  review|publish)
    call review viewer
    node=/apps/nodejs/22.12.0/bin/node
    "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
    "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
      "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/review/verification" V17-frozen B5 V18 \
      > "$out/browser.log" 2>&1
    call review package
    ;;
esac
