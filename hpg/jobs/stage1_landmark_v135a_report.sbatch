#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:12:00
set -euo pipefail
runtime="${1:?}"
out="${2:?}"
runner=hpg/jobs/multi_anatomy_stage1_cpu.sbatch
module=experiments.multi_anatomy.stage1_model_b_v13_5a
bash "$runner" "$runtime" -m "$module.audit_descendants" "$out"
bash "$runner" "$runtime" -m "$module.diagnostics" "$out"
bash "$runner" "$runtime" -m "$module.summarize" "$out" "$out/result_tables.md" \
  docs/research/PHASE1_MODEL_B_V13_5A_PER_ANATOMY.md
bash "$runner" "$runtime" -m "$module.scaling_plot" "$out"
