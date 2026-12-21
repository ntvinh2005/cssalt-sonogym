#!/usr/bin/env bash
#SBATCH --job-name=sg-v39-inventory
#SBATCH --account=anest-dept
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:08:00
#SBATCH --output=artifacts/stage1-v39/coordinator/inventory-%j.log
set -euo pipefail
repo=$PWD
orange=${SONOGYM_ORANGE:-$(dirname "$repo")}
blue=${SONOGYM_BLUE:-/blue/lampotan/share/vinhnguyen1/cssalt-sonogym}
runtime=${SONOGYM_RUNTIME:-${blue}-runtime}
v4="$orange/cssalt-sonogym-model-a-v4/artifacts/model-a-v4"
out="$repo/artifacts/stage1-v39/coordinator/inventory"
roots=(--artifact-root "$blue/artifacts" --artifact-root "$v4")
for d in "$orange"/sonogym-v[0-9]*; do
    [[ -d "$d" ]] && roots+=(--artifact-root "$d")
done
echo "git_head=$(git rev-parse HEAD)"
sha256sum experiments/multi_anatomy/stage1_v39/coordinator/inventory.{py,sbatch}
"$runtime/envs/sonogym/bin/python" experiments/multi_anatomy/stage1_v39/coordinator/inventory.py \
    --index "$v4/provenance/full_v201_index.json" --cohort "$v4/cohort.json" \
    --inventory "$v4/provenance/anatomy_inventory.json" \
    --cavalcanti "$blue/experiments/multi_anatomy/cavalcanti_zero_shot" --out "$out" "${roots[@]}"
