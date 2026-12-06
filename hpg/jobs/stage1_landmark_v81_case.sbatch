#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=14G
#SBATCH --time=00:18:00
set -euo pipefail
config="${1:?}"
rt="${2:?}"
data="${3:?}"
source="${4:?}"
prior="${5:?}"
v5="${6:?}"
v51="${7:?}"
case="${8:?}"
export SONOGYM_ALLOWED_CAPTURE_CPUS=2
bash hpg/jobs/stage1_scaled_capture.sbatch "$config" "$data" "$data/packages" "$(( $(date +%s) + 900 ))" "$case"
bash hpg/jobs/stage1_landmark_v81_inference.sbatch "$rt" "$data" "$source" "$prior" "$v51" "$case"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" -m workflows.multi_anatomy.stage1_landmark_v81_data reference "$data" "$case"
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" -m workflows.multi_anatomy.stage1_landmark_v81_quality "$data" "$source" "$v5" "$case"
