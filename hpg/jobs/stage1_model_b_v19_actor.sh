#!/bin/bash
set -euo pipefail
exec bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$1" -m workflows.multi_anatomy.stage1_landmark_v19 "$2" "$3" --workers 2 --shard "$SLURM_ARRAY_TASK_ID" --cohort "$4"
