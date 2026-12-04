#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=10G
#SBATCH --time=00:40:00
set -euo pipefail
export SONOGYM_CONFIG_FILE="${1:?Pinned machine configuration}"
shift
exec bash hpg/jobs/stage1_multilane_capture.sbatch "$@"
