#!/bin/bash
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --gpus=l4:1
#SBATCH --mem=18G
#SBATCH --time=24:00:00
#SBATCH --output=artifacts/stage1-v45/%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source experiments/multi_anatomy/stage1_v43/simulation_data/environment.sh
export OLD43="$shared/cssalt-sonogym-v43/artifacts/stage1-v43" BLUE="$blue" SHARED="$shared" FOLDS="$folds" PREV="$previous"
export REV=$(git rev-parse HEAD)
export PYTHONNOUSERSITE=1 V4="$v4/artifacts/model-a-v4" RUNTIME="$runtime"
export MPLCONFIGDIR="$repository/artifacts/stage1-v45/mpl-$SLURM_JOB_ID"
echo "$REV $SLURM_JOB_ID $*"
"$python" - "$SLURM_JOB_ID" "$@" <<'HASH'
import hashlib,json,sys
from pathlib import Path
files=list(Path("experiments/multi_anatomy/stage1_v45").glob("*.py"))
files+=list(Path("experiments/multi_anatomy/stage1_v45").glob("*.json"))
files+=list(Path("experiments/multi_anatomy/stage1_v42/lineage").glob("*.py"))
record={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
folder=Path("artifacts/stage1-v45/runtime");folder.mkdir(parents=True,exist_ok=True)
(folder/("-".join(sys.argv[1:])+".json")).write_text(json.dumps(record,indent=2))
HASH
"$python" -m "experiments.multi_anatomy.stage1_v45.$1" "${@:2}"
