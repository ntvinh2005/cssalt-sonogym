#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=14G
#SBATCH --time=02:40:00
set -euo pipefail

project="${1:?SonoGym project root}"
output="${2:?V10.1 output directory}"
list="${3:?Sealed partition-derived anatomy list}"
runtime="${project}-runtime"
phase="${4:-acquisition}"
[[ "$phase" == acquisition || "$phase" == development ]] || exit 2
# The case driver independently checks each participant against the partition.
bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -c '
import sys
from pathlib import Path
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed, check
p=Path(sys.argv[1])
record=sealed(p/"privileged/reference_policy.json")
check(p/"partitions.json",record["partitions_sha256"])
' "$output"
mapfile -t cases < "$list"
mkdir -p "$output/batches"
failed=0
for case in "${cases[@]}"; do
  [[ "$case" =~ ^s[0-9]{4,6}$ ]] || exit 2
  start=$(date +%s)
  log="$output/batches/$case-$SLURM_JOB_ID.log"
  rc=0
  env -u SLURM_ARRAY_TASK_ID bash hpg/jobs/stage1_landmark_v101_case.sbatch \
    "$project" "$output" "$case" reference > "$log" 2>&1 || rc=$?
  if [[ "$rc" -eq 0 && "$phase" == development ]]; then
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" \
      -m workflows.multi_anatomy.stage1_landmark_v101_benchmark base "$project/artifacts" "$output" --case "$case" \
      >> "$log" 2>&1 || rc=$?
  fi
  printf '%s %s %s %s\n' "$case" "$rc" "$(( $(date +%s)-start ))" "$log" |
    tee -a "$output/batches/$SLURM_JOB_ID.tsv"
  if [[ "$rc" -ne 0 ]]; then failed=1; fi
done
exit "$failed"
