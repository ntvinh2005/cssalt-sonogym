#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:25:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
runner=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
"${runner[@]}" -m unittest discover -s tests -p 'test_stage1_landmark_v*.py' >"$out/regression.txt" 2>&1
"${runner[@]}" -m workflows.multi_anatomy.stage1_landmark_v134b_review "$root" "$out"
