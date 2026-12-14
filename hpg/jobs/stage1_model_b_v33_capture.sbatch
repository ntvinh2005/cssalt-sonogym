#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=22G
#SBATCH --time=00:35:00
set -euo pipefail
out="$1"
profile="$2"
mode="$3"
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v33-capture.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 && -n "$CUDA_VISIBLE_DEVICES" ]]
set -a
source "$profile"
set +a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$SONOGYM_CACHE_DIR/xdg" OMNI_USER_DIR="$SONOGYM_CACHE_DIR/omniverse"
export MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen WANDB_MODE=disabled
export PATH="$SONOGYM_ENV_PREFIX/bin:$PATH"
tar -xzf "$out/capture-source.tar.gz" -C "$stage"
cd "$stage"
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
python -m workflows.multi_anatomy.stage1_landmark_v33_capture "$out/../sonogym-v32" "$out/acquisition"
python - "$out/acquisition/capture_plan.json" "$mode" > "$stage/entries.tsv" <<'PY'
import json, sys
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
for p in s["entries"]:
    if sys.argv[2] == "preflight" and p["case"] not in s["preflight_cases"]:
        continue
    print(p["case"], p["arm"], p["package"], p["guidance"], sep="\t")
PY
nvidia-smi --query-gpu=name,driver_version --format=csv
while IFS=$'\t' read -r case arm package guidance; do
    d="$out/acquisition/plans/$case/$arm"
    dest="$out/acquisition/$mode/$case/$arm"
    export SONOGYM_GUIDANCE_CONFIG="$guidance"
    mkdir -p "$dest"
    printf '%s %s %s\n' "$(date -Is)" "$case" "$arm"
    rc=0
    timeout --kill-after=8 155 python workflows/two_stage_navigation/collect_observability.py \
      --synchronized-pose --raster-stop-epoch "$(( $(date +%s) + 125 ))" --headless --device cuda:0 \
      --assets-data-dir "$SONOGYM_ASSETS_DATA_DIR" --anatomy-package "$package" \
      --protocol "$d/protocol.yaml" --session-id "$case-$arm" --output-dir "$dest" > "$dest/launcher.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$dest/exit_code.txt"
done < "$stage/entries.tsv"
