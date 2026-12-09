#!/usr/bin/env bash
#SBATCH --job-name=sg-v151-audit
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:20:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
steps=("${@:4}")
if ((${#steps[@]} == 0)); then
    steps=(reproduce select evaluate)
fi
mkdir -p "$out/logs"
for step in "${steps[@]}"; do
    pids=()
    status=0
    for stage in fold-0 fold-1 fold-2 fold-3 calibration retrospective; do
        bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -c '
import sys
from pathlib import Path
from workflows.multi_anatomy import stage1_landmark_v151 as audit
step,root,out,stage=sys.argv[1:]
getattr(audit,step)(Path(root),Path(out),stage)
' "$step" "$root" "$out" "$stage" >"$out/logs/$step-$stage.log" 2>&1 &
        pids+=("$!")
        if ((${#pids[@]} == 4)); then
            for pid in "${pids[@]}"; do wait "$pid" || status=1; done
            pids=()
        fi
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if ((status)); then exit "$status"; fi
    if [[ "$step" == reproduce ]]; then
        bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -c '
import sys
from pathlib import Path
from workflows.multi_anatomy.stage1_landmark_v151 import check_reproduction
check_reproduction(Path(sys.argv[2]),Path(sys.argv[1]))
' "$root" "$out"
    fi
    if [[ "$step" == select ]]; then
        bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -c '
import sys
from pathlib import Path
from workflows.multi_anatomy.stage1_landmark_v151 import seal_selections
seal_selections(Path(sys.argv[1]))
' "$out"
    fi
done
