#!/usr/bin/env bash
#SBATCH --job-name=sg_direct_target_robot
#SBATCH --account=anest-dept
#SBATCH --qos=anest-dept
#SBATCH --partition=hpg-turin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:l4:1
#SBATCH --mem=12G
#SBATCH --time=00:18:00

set -euo pipefail
checkout="$PWD"
project_cpus=$(squeue -A anest-dept --states=RUNNING,COMPLETING,CONFIGURING -h -o '%u|%j|%C' |
    awk -F'|' -v owner="$USER" '$1 == owner || $2 ~ /^(sg_|sonogym)/ {cores += $3} END {print cores+0}')
[[ "$project_cpus" -le 4 ]]
source "$checkout/hpg/jobs/common.sh"
SONOGYM_PROJECT_DIR="$checkout"
export SONOGYM_GUIDANCE_CONFIG="$checkout/config/guidance_baseline.yaml"
export PYTHONPATH="$checkout/source/spinal_surgery:$SONOGYM_RUNTIME_DIR/envs/stage1-python:$checkout/source/spinal_surgery/spinal_surgery/evaluation:$checkout:$checkout/workflows/two_stage_navigation:$checkout/workflows/reconstruction_s0010:$checkout/workflows/perception_s0010"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/sonogym-direct-target-robot-$SLURM_JOB_ID"
study="${1:?Study path}"
original="${2:?Unmodified historical scan context}"
stage1="${3:?Stage 1 actor result}"
checkpoint="${4:?Frozen M1 only}"
t4="${5:?Frozen L5 segmentation model}"
gate="${6:?Sealed decision JSON}"
mode="${7:?shadow, autonomous, feasibility, m1-native, m1-evidence or m1-independent}"
cutoff="${8:?Absolute stop epoch}"
requested_seed="${9:-}"
[[ "$(git rev-parse HEAD)" == "${MBB_VERIFY_COMMIT:?Expected robot implementation revision}" ]]
[[ "$(sha256sum "$gate" | cut -d' ' -f1)" == "${MBB_GATE_SHA:?Expected examination receipt SHA}" ]]
(( $(date +%s) + 120 < cutoff ))
out="$study/robot-$SLURM_JOB_ID"
capture_run_context "$out"
trap 'capture_run_end "$out"' EXIT
context="$out/context"
cp "$gate" "$context/readiness.json"
if [[ "$mode" == "m1-independent" ]]; then
    replay="$study/replay"
    [[ "$(sha256sum "$replay/A4_EVALUATION.json" | cut -d' ' -f1)" == "${MBB_REPLAY_GATE_SHA:?Expected replay receipt SHA}" ]]
    "$PYTHON" - "$replay" "$context/readiness.json" "$study/tests-final.log" <<'PY_GATE'
from pathlib import Path
import sys

from workflows.mbb_target_verification.independent_replay import verify_fresh_gate

verify_fresh_gate(*map(Path, sys.argv[1:]))
PY_GATE
fi
if [[ "$mode" == "m1-evidence" ]]; then
    replay="$study/replay"
    [[ "$(sha256sum "$replay/A3_EVALUATION.json" | cut -d' ' -f1)" == "${MBB_REPLAY_GATE_SHA:?Expected replay receipt SHA}" ]]
    "$PYTHON" - "$replay" "$context/readiness.json" "$study/tests-final.log" <<'PY'
from pathlib import Path
import sys
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify

root, config, tests = map(Path, sys.argv[1:])
gate = read_json(root / "A3_EVALUATION.json")
verify(root / "A3_DECISIONS.json", gate["sealed_decisions_sha256"])
verify(tests, gate["regression_sha256"])
if (gate["protocol_sha256"] != digest(config) or not gate["fresh_execution_authorized_by_replay"]
        or not gate["historical_parity"] or not gate["all_regression_tests_pass"]
        or gate["incorrect_a3_replay_acceptances"] or gate["correct_a3_replay_acceptances"] < 1):
    raise SystemExit("A3 did not clear the frozen independent replay gate")
PY
fi
if [[ "$mode" == "m1-native" ]]; then
    replay="$study/replay"
    [[ "$(sha256sum "$replay/REPLAY_EVALUATION.json" | cut -d' ' -f1)" == "${MBB_REPLAY_GATE_SHA:?Expected replay receipt SHA}" ]]
    "$PYTHON" - "$replay" "$context/readiness.json" <<'PY'
from pathlib import Path
import sys
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify
root, config = map(Path, sys.argv[1:])
gate = read_json(root / "REPLAY_EVALUATION.json")
verify(root / "REPLAY_DECISIONS.json", gate["sealed_decisions_sha256"])
if (gate["protocol_sha256"] != digest(config) or not gate["fresh_execution_authorized_by_replay"]
        or gate["incorrect_native_replay_acceptances"] or gate["correct_native_replay_acceptances"] < 1):
    raise SystemExit("native verifier did not clear the frozen independent replay gate")
PY
fi
"$PYTHON" - "$original" "$context" "$mode" "$requested_seed" <<'PY'
from pathlib import Path
import sys

import yaml

from workflows.mbb_target_verification.live import authorize
from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify

origin, out = map(Path, sys.argv[1:3])
mode = sys.argv[3]
authorize(mode, out / "readiness.json")
study = read_json(Path("experiments/unity_two_stage_transfer/mbb_direct_target_verification_v1.json"))
seed = study["robot_seed"]
if mode in {"feasibility", "m1-native", "m1-evidence", "m1-independent"}:
    if mode == "m1-independent":
        from workflows.mbb_target_verification.independent_live import protocol
    elif mode == "m1-evidence":
        from workflows.mbb_target_verification.evidence_live import protocol
    elif mode == "m1-native":
        from workflows.mbb_target_verification.native_live import protocol
    else:
        from workflows.mbb_target_verification.feasibility import protocol

    frozen = protocol(out / "readiness.json")
    seed = int(sys.argv[4])
    if seed not in frozen["session_seeds"] or seed == study["robot_seed"]:
        raise ValueError("unapproved or previously used feasibility seed")
    for name, key in (("protocol", "scan"), ("profile", "profile"), ("revision", "revision"),
                      ("readiness", "readiness")):
        extension = "json" if name == "readiness" else "yaml"
        verify(origin / f"{name}.{extension}", frozen[f"{key}_sha256"])
    (out / "historical_readiness.json").write_bytes((origin / "readiness.json").read_bytes())
if seed in {*study["reserved_seeds"], *study["acquisition_seeds"]}:
    raise ValueError("robot seed is not separate from prospective or reserved sessions")
for name in ("protocol", "profile", "revision"):
    source = origin / f"{name}.yaml"
    if name != "profile":
        verify(source, source.with_suffix(".sha256").read_text().split()[0])
    config = yaml.safe_load(source.read_text())
    output = out / source.name
    if name == "protocol":
        output.write_bytes(source.read_bytes())
    elif name == "profile":
        config["capture_seeds"] = [seed]
        output.write_text(yaml.safe_dump(config))
    else:
        config.update(seeds=[seed], demo_seed=seed)
        output.write_text(yaml.safe_dump(config))
    output.with_suffix(".sha256").write_text(f"{digest(output)}  {output.name}\n")
(out / "seed.txt").write_text(f"{seed}\n")
PY
seed=$(cat "$context/seed.txt")
sha256sum "$stage1" "$checkpoint" "$t4" "$context/protocol.yaml" "$context/profile.yaml" \
    "$context/revision.yaml" "$context/readiness.json" > "$context/inputs.sha256"
timeout --kill-after=8 "$((cutoff - $(date +%s) - 8))" "$PYTHON" \
    workflows/two_stage_navigation/capture_simple_landmark_sweep.py \
    --protocol "$context/protocol.yaml" --revision "$context/revision.yaml" \
    --stage1-actor "$stage1" --stage1-session cf7_00 --seed "$seed" \
    --robustness-arm E1-M --robustness-profile "$context/profile.yaml" \
    --direct-target-mode "$mode" --direct-target-checkpoint "$checkpoint" --direct-target-t4 "$t4" \
    --direct-target-readiness "$context/readiness.json" --record-direct-target-evaluator-pose \
    --direct-target-stop-epoch "$((cutoff - 40))" --headless --device cuda:0 --enable_cameras --record-robot \
    --output "$out/session"
(cd "$out/session" && sha256sum -c direct_target_actor.sha256)
"$PYTHON" - "$out/session" "$mode" <<'PY'
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
failure = folder / "direct_target_error.txt"
if failure.exists():
    raise SystemExit(failure.read_text())
run = json.loads((folder / "actor_result.json").read_text())
actor = json.loads((folder / "direct_target_actor.json").read_text())
if (not run["completed_trajectory"] or run["frame_count"] != len(actor["frames"])
        or (sys.argv[2] == "shadow"
            and run["frame_count"] + len(run["failed_moves"]) != actor["planned_initial"])):
    raise SystemExit("robot capture did not finish its frozen sequence or image ledger")
if sys.argv[2] in {"feasibility", "m1-native", "m1-evidence", "m1-independent"}:
    commands = actor["local_commands_dispatched"]
    if len(commands) > 24 or run["action_steps"] > 16500:
        raise SystemExit("frozen feasibility motion or capture budget exceeded")
    if actor["accepted"] and not any(
        actor["frames"][i].get("source_for_local") == actor["source_for_local"]
        and actor["frames"][i]["distinct_from_source"] and actor["frames"][i]["new_image_hash"]
        for i in actor["verifier"]["support_frames"]
    ):
        raise SystemExit("accepted region lacks fresh distinct local support")
    if sys.argv[2] == "m1-evidence" and actor["accepted"] and any(
        actor["frames"][i]["evidence_role"] != "CONFIRMATION_ELIGIBLE"
        for i in actor["verifier"]["support_frames"]
    ):
        raise SystemExit("a proposal contributed to the accepted A3 region")
    if sys.argv[2] == "m1-independent":
        from workflows.mbb_target_verification.independent_verifier import DISCOVERY_PROPOSAL_ONLY
        if actor["accepted"]:
            source = actor["source_for_local"]
            support = actor["verifier"]["support_frames"]
            if (actor["frames"][source]["evidence_role"] != DISCOVERY_PROPOSAL_ONLY
                    or len(support) < 2 or source in support
                    or any(not (actor["frames"][i]["local"]
                                and actor["frames"][i]["source_for_local"] == source
                                and actor["frames"][i]["evidence_role"] == "CONFIRMATION_ELIGIBLE")
                           for i in support)):
                raise SystemExit("A4 release does not use exclusively independent local confirmations")

PY

