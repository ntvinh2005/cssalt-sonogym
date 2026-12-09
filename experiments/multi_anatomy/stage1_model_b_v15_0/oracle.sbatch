#!/usr/bin/env bash
#SBATCH --job-name=sg-v150-oracle
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:25:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
mkdir -p "$out/logs"
run() {
    bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" -m workflows.multi_anatomy.stage1_landmark_v150_oracle \
        "$root" "$out" "$@"
}
status=0
pids=()
for fold in 0 1 2 3; do
    run D28 "$fold" >"$out/logs/oracle-$fold.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if ((status)); then exit "$status"; fi

bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime" - "$out" <<'PY'
from pathlib import Path
import sys
from run_stage1_confirmation import file_sha256
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt

out=Path(sys.argv[1])
files=[out/"oracle"/f"fold-{i}"/"freeze.json" for i in range(4)]
for p in files:
    sealed(p)
receipt(out/"development_freeze.json", {"fold_sha256": {str(p):file_sha256(p) for p in files},
        "protocol_code_sha256":file_sha256(Path("workflows/multi_anatomy/stage1_landmark_v150_oracle.py")),
        "visual_review_sha256":file_sha256(out/"visual_review.json")})
PY
run calibration >"$out/logs/oracle-calibration.log" 2>&1 &
a=$!
run retrospective >"$out/logs/oracle-retrospective.log" 2>&1 &
b=$!
wait "$a" || status=1
wait "$b" || status=1
if ((status)); then exit "$status"; fi
run aggregate
