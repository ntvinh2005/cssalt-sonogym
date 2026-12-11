#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --job-name=sg-ma-v3-review
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
before="$4"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_model_a_v3_report "$root" "$out"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_model_a_v3_review viewer "$root" "$out"
node=/apps/nodejs/22.12.0/bin/node
"$node" workflows/multi_anatomy/pipeline_replay/check.mjs "$out/review/viewer"
"$node" workflows/multi_anatomy/pipeline_replay/verify_scan.js /apps/chrome/bin/chrome "$before" "$out/review/viewer" "$out/review/verification"
