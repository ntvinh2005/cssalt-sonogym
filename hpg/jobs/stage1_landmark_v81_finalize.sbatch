#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:18:00
set -euo pipefail
rt="${1:?}"
work="${2:?}"
source="${3:?}"
v5="${4:?}"
v51="${5:?}"
v6="${6:?}"
v8="${7:?}"
reviews="${8:?}"
release="${9:?}"
browser="${10:?}"
out="${11:?}"
shift 11
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" -m workflows.multi_anatomy.stage1_landmark_v81_dataset \
    "$work" "$source" "$v5" "$v51" "$v6" "$v8" "$reviews" "$release"
bash hpg/jobs/stage1_landmark_v81_review.sbatch "$rt" "$work" "$release" "$v8" "$browser" "$out" "$@"
