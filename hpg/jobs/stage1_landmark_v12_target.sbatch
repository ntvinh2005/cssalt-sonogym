#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:55:00
set -euo pipefail
project="${1:?}"
data="${2:?}"
work="${3:?}"
batch="${4:?pilot or extension}"
runtime="${project}-runtime"
[[ "${SLURM_JOB_ACCOUNT:-}" == anest-dept && "${SLURM_CPUS_PER_TASK:-0}" -eq 2 ]] || exit 2
if [[ "$batch" == pilot ]]; then first=0; last=5; else first=6; last=7; fi
mapfile -t ids < <(/usr/bin/python3 -c '
import json,sys
from pathlib import Path
print(*json.loads((Path(sys.argv[1])/"roles.json").read_text())["roles"]["D16-Core"][8:],sep="\n")
' "$work")
for ((i=first;i<=last;i++)); do
  sid="${ids[i]}"
  log="$work/target-$sid-$SLURM_JOB_ID.log"
  status=0
  (
      bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v12_acquire "$data" "$work" "$sid" "$i" &&
      bash hpg/jobs/stage1_landmark_v101_case.sbatch "$project" "$work/target" "$sid" capture &&
      bash hpg/jobs/stage1_landmark_v101_reference.sbatch "$runtime" "$work/target" "$sid" --panels
  ) >"$log" 2>&1 || status=$?
  printf '%s\t%s\t%s\n' "$sid" "$status" "$log" | tee -a "$work/target-$SLURM_JOB_ID.tsv"
done
