#!/usr/bin/env bash
set -euo pipefail
exec bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$1" -m workflows.multi_anatomy.stage1_landmark_v138_run fold "$2" "$3" --index "${SLURM_ARRAY_TASK_ID:?}"
