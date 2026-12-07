#!/usr/bin/env bash
#SBATCH --job-name=sg-v93-final
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail

runtime="${1:?SonoGym runtime path}"
release="${2:?V8.2 release directory}"
v9="${3:?V9 run directory}"
v91="${4:?V9.1 run directory}"
v92="${5:?V9.2 run directory}"
run="${6:?V9.3 run directory}"
inputs=("$release" "$v9" "$v91" "$v92" "$run")
cpu=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "$runtime")
runner=("${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v93_run)

decision="$("${cpu[@]}" -c 'import sys; from pathlib import Path; from workflows.multi_anatomy.stage1_landmark_v6_data import sealed; print(sealed(Path(sys.argv[1]))["run_g2"])' "$run/g1_development.json")"
case "$decision" in
    True)
        "${cpu[@]}" -m workflows.multi_anatomy.stage1_landmark_v93_binary train \
            --release "$release" --v9-run "$v9" --v92-run "$v92" --output "$run"
        "${runner[@]}" g2 "${inputs[@]}"
        ;;
    False) ;;
    *) exit 2 ;;
esac
"${runner[@]}" freeze "${inputs[@]}"
"${runner[@]}" final "${inputs[@]}"
"${runner[@]}" plots "${inputs[@]}"
