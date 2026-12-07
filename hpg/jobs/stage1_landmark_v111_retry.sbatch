#!/usr/bin/env bash
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=14G
#SBATCH --time=00:24:00
set -euo pipefail
project="${1:?SonoGym root}"
prior="${2:?V10.1 release}"
out="${3:?V11.1 output root}"
case_id="${4:?original fresh case}"
ledger="${5:-$out/replacements.json}"
run=(bash hpg/jobs/multi_anatomy_stage1_cpu.sbatch "${project}-runtime")
entry=(bash hpg/jobs/stage1_landmark_v101_case.sbatch "$project" "$out")
first="$out/cases/$case_id/acquisitions/${case_id}_preflight/summary.json"
preserved="$out/batches/$case_id-first-preflight-${SLURM_JOB_ID}.json"
cp "$first" "$preserved"
start=$(date +%s)
status=0
"${entry[@]}" "$case_id" reference >>"$out/batches/$case_id-${SLURM_JOB_ID}.log" 2>&1 || status=$?
if [[ "$status" -eq 0 ]]; then
    printf '%s 0 %s %s\n' "$case_id" "$(( $(date +%s)-start ))" "$out/batches/$case_id-${SLURM_JOB_ID}.log" >"$out/batches/${SLURM_JOB_ID}.tsv"
    exit 0
fi
replacement=$("${run[@]}" -c '
from pathlib import Path
import sys
from run_stage1_confirmation import file_sha256, read_json
from workflows.multi_anatomy.stage1_landmark_v6_data import sealed
from workflows.multi_anatomy.stage1_landmark_v81_data import receipt
out, case, first, second = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
def failure(row):
    if row.get("captured_prefix_frames") == 0 and "Home return did not converge after 80 steps" in row.get("error", ""):
        return "frozen preflight home-return incompatibility"
    if (row.get("status") == "PARTIAL" and 0 <= row.get("valid_raster_samples", -1) < 6
            and row.get("raster_failures", {}).get("MOTION_NOT_CONVERGED", 0) > 0
            and row.get("raw_to_acoustic_bone_mismatch_pixels") == 0):
        return "frozen preflight motion support below six valid raster poses"
    return None
reason = failure(read_json(first))
if reason is None or reason != failure(read_json(second)):
    raise ValueError("This replacement requires the same measured preflight incompatibility on two executions")
roster = sealed(out/"confirmation_plan.json")
path = Path(sys.argv[5])
prior = sealed(path)["substitutions"] if path.exists() else []
existing = next((r for r in prior if r["replacement"] == case), None)
original = existing["original"] if existing else case
band = next(row for row in roster["strata"] if original in row["initial"])
attempted = {sid for r in prior for sid in [r["replacement"], *r.get("rejected_replacements", [])]}
replacement = next(sid for sid in band["replacements"] if sid not in attempted)
evidence = {str(p):file_sha256(p) for p in (first, second)}
if existing:
    existing.setdefault("rejected_replacements", []).append(case)
    existing.setdefault("replacement_failures", {})[case] = reason
    existing["replacement"] = replacement
    existing["failure_receipts"].update(evidence)
else:
    prior.append({"original":original, "replacement":replacement, "failure":reason, "failure_receipts":evidence})
receipt(path, {"confirmation_plan_sha256":file_sha256(out/"confirmation_plan.json"),"substitutions":prior})
print(replacement)
' "$out" "$case_id" "$preserved" "$first" "$ledger")
"${run[@]}" -m workflows.multi_anatomy.stage1_landmark_v111_source "$prior" "$out" --cases "$replacement"
start=$(date +%s)
log="$out/batches/$replacement-${SLURM_JOB_ID}.log"
status=0
"${entry[@]}" "$replacement" reference >"$log" 2>&1 || status=$?
printf '%s %s %s %s\n' "$replacement" "$status" "$(( $(date +%s)-start ))" "$log" \
  >"$out/batches/${SLURM_JOB_ID}.tsv"
exit "$status"
