#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
archive="$4"
action="$5"
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v35-review.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 ]]
sha256sum "$archive"
tar -xzf "$archive" -C "$stage"
cd "$stage"
py() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" "$@"
}
node=/apps/nodejs/22.12.0/bin/node
case "$action" in
    verify)
        mkdir -p "$out/verification"
        py -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$out/verification/regression.log" 2>&1
        py -m unittest discover -s tests -p 'test_stage1_model_c_v35.py' >> "$out/verification/regression.log" 2>&1
        py -m unittest discover -s tests -p 'test_stage1_multi*.py' >> "$out/verification/regression.log" 2>&1
        py -m unittest discover -s tests -p 'test_stage1_synchronization.py' >> "$out/verification/regression.log" 2>&1
        py -m workflows.multi_anatomy.stage1_model_c_v35_review "$root" "$out" viewer
        "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer" > "$out/verification/fusion.log"
        SONOGYM_V35_ONLY=1 "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
          "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" > "$out/verification/chromium.log"
        ;;
    browser)
        py -m workflows.multi_anatomy.stage1_model_c_v35_review "$root" "$out" viewer
        SONOGYM_V35_ONLY=1 "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
          "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" > "$out/verification/chromium.log"
        ;;
    package)
        py -m workflows.multi_anatomy.stage1_model_c_v35_review "$root" "$out" package ;;
    *) exit 2 ;;
esac
