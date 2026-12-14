#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=22G
#SBATCH --time=00:46:00
set -euo pipefail
runtime="$1"
root="$2"
out="$3"
profile="$4"
stage=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sonogym-v32-capture.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
[[ "$SLURM_JOB_ACCOUNT" == anest-dept && "$SLURM_CPUS_PER_TASK" == 4 && -n "$CUDA_VISIBLE_DEVICES" ]]
set -a
source "$profile"
set +a
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$SONOGYM_CACHE_DIR/xdg" OMNI_USER_DIR="$SONOGYM_CACHE_DIR/omniverse"
export MPLBACKEND=Agg QT_QPA_PLATFORM=offscreen WANDB_MODE=disabled
export PATH="$SONOGYM_ENV_PREFIX/bin:$PATH"
tar -xzf "$out/base.tar.gz" -C "$stage"
tar -xzf "$out/overlay.tar.gz" -C "$stage"
cd "$stage"
export PYTHONPATH="$PWD/source/spinal_surgery:$PWD/source/spinal_surgery/spinal_surgery/evaluation:$PWD/workflows/two_stage_navigation:$PWD"
python - "$out/pilot/plan.json" > "$stage/entries.tsv" <<'PY'
import json,sys
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
for p in s["roles"]:
    print(p["case"],p["arm"],sep="\t")
PY
nvidia-smi --query-gpu=name,driver_version --format=csv
while IFS=$'\t' read -r case arm; do
    d="$out/pilot/plans/$case/$arm"
    dest="$out/pilot/captures/$case/$arm"
    specs=$(python - "$d/plan.json" <<'PY'
import json,sys
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
print(s["package"], s["guidance"], sep="\t")
PY
)
    IFS=$'\t' read -r package guidance <<< "$specs"
    export SONOGYM_GUIDANCE_CONFIG="$guidance"
    mkdir -p "$dest"
    printf '%s %s %s\n' "$(date -Is)" "$case" "$arm"
    if [[ ! -e "$dest/exit_code.txt" ]]; then
        rc=0
        timeout --kill-after=8 145 python workflows/two_stage_navigation/collect_observability.py \
          --synchronized-pose --raster-stop-epoch "$(( $(date +%s) + 120 ))" --headless --device cuda:0 \
          --assets-data-dir "$SONOGYM_ASSETS_DATA_DIR" --anatomy-package "$package" \
          --protocol "$d/protocol.yaml" --session-id "$case-$arm" --output-dir "$dest" > "$dest/launcher.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" > "$dest/exit_code.txt"
    fi
done < "$stage/entries.tsv"
