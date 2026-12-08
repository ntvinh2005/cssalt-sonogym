#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:15:00
set -euo pipefail
runtime="${1:?}"
root="${2:?}"
out="${3:?}"
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
"${run[@]}" -m workflows.multi_anatomy.stage1_landmark_v137_run gate "$root" "$out"
if python3 - "$out/gate.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    authorized = any(r["train"] for r in json.load(f)["decisions"].values())
raise SystemExit(0 if authorized else 1)
PY
then
    for i in {0..3}; do
        "${run[@]}" -m workflows.multi_anatomy.stage1_landmark_v137_train train "$root" "$out" --fold "$i"
    done
fi
"${run[@]}" -m workflows.multi_anatomy.stage1_landmark_v137_train historical "$root" "$out"
"${run[@]}" -m experiments.multi_anatomy.stage1_model_b_v13_7.review "$root" "$out"
