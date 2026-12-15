#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
set -euo pipefail
runtime="$1"
source="$2"
root="$3"
out="$4"
action="$5"
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/v37-review.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 ]]
sha256sum "$source"
tar -xzf "$source" -C "$stage"
cd "$stage"
py() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" "$@"
}
node=/apps/nodejs/22.12.0/bin/node
if [[ "$action" == verify ]]; then
    mkdir -p "$out/verification"
    py -m workflows.multi_anatomy.stage1_landmark_v37_evaluate "$out" "$root/stage1-model-b-v17-20261211"
    py -m unittest discover -s tests -p 'test_stage1_landmark*.py' > "$out/verification/regression.log" 2>&1
    py -m workflows.multi_anatomy.stage1_landmark_v37_review "$root" "$out" viewer
    "$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer" > "$out/verification/fusion.log"
    SONOGYM_V37_ONLY=1 "$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome \
        "$root/stage1-pipeline-replay-bmode-20261211/before" "$out/review/viewer" "$out/verification" > "$out/verification/chromium.log"
elif [[ "$action" == package ]]; then
    py -m workflows.multi_anatomy.stage1_landmark_v37_review "$root" "$out" package
else
    exit 2
fi
