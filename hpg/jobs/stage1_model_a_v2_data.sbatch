#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
#SBATCH --job-name=sg-ma2-data
set -euo pipefail
rt="$1"
root="$2"
out="$3"
run() {
  bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$rt" -c \
    'import sys; from pathlib import Path; from workflows.multi_anatomy.stage1_model_a_v2_data import prepare,seal_data; r,o=map(Path,sys.argv[1:3]); prepare(r,o,int(sys.argv[3]),4) if len(sys.argv)==4 else seal_data(r,o)' \
     "$root" "$out" "$@"
}
pids=()
for i in 0 1 2 3; do run "$i" & pids+=("$!"); done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
((status==0))
run
