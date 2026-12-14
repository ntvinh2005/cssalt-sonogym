#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:55:00
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
source="$4"
action="$5"
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v33-review.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 ]]
tar -xzf "$source" -C "$stage"
cd "$stage"
function py() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" "$@"
}
node=/apps/nodejs/22.12.0/bin/node
case "$action" in
    verify)
        mkdir -p "$out/verification"
        py -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$out/verification/regression.log" 2>&1
        py -m unittest discover -s tests -p 'test_stage1_multi*.py' >> "$out/verification/regression.log" 2>&1
        py -m unittest discover -s tests -p 'test_stage1_synchronization.py' >> "$out/verification/regression.log" 2>&1
        py -m workflows.multi_anatomy.stage1_landmark_v33_review "$root" "$out" viewer
        "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer" > "$out/verification/fusion.log"
        "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
            "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" V32-E0 ;;
    viewer-quick)
        py -m workflows.multi_anatomy.stage1_landmark_v33_review "$root" "$out" viewer
        SONOGYM_V33_ONLY=1 "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome             "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" ;;
    package)
        sha256sum docs/research/PHASE1_MODEL_B_V33* > "$stage/reports.sha256"
        py -m workflows.multi_anatomy.stage1_landmark_v33_release "$out" docs/research
        sha256sum -c "$stage/reports.sha256"
        py -m workflows.multi_anatomy.stage1_landmark_v33_review "$root" "$out" package ;;
    *) exit 2 ;;
esac
