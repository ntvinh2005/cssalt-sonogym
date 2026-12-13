#!/bin/bash
set -euo pipefail
runtime="$1"
archive="$2"
out="$3"
mode="$4"
folds=(fold-0 fold-2 fold-3)
fold="${folds[${SLURM_ARRAY_TASK_ID:?}]}"
exec bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v22_detector "$archive" "$out" "$mode" "$fold"
