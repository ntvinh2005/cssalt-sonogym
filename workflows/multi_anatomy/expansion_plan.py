"""Verify provisional references and seal patient-specific acquisition episodes."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import ledger
from workflows.mbb_target_guided.survey import ECHO, HISTORICAL, balanced
from .acquisition_recovery import SETTINGS, make_episodes, ranked_views, refine_survey
from .zero_shot_prepare import HISTORICAL_CAPTURE, SPLIT, SPLIT_SHA, prepare_case

DEVELOPMENT = ("s0878", "s1361", "s1391", "s1336")
VALIDATION = ("s0629", "s1371")
MARGIN = [2, 2, float(np.deg2rad(3))]


def approved_reference(approval, authorized_hash, case):
    verify(approval, authorized_hash)
    record = read_json(approval)
    item = record["cases"][case]
    if item["status"] != "APPROVED_PROVISIONAL_SIMULATOR_REFERENCE" or item["failed_checks"]:
        raise ValueError(f"{case} lacks an approved provisional reference")
    shared = item["shared_patch"]
    path = Path(shared["path"])
    verify(path, shared["sha256"])
    with np.load(path, allow_pickle=False) as arrays:
        core = arrays["annotation_core"]
        uncertainty = arrays["annotation_uncertainty_region"]
    if (core.shape != (shared["core_samples"], 3) or uncertainty.shape != (shared["uncertainty_samples"], 3)
            or not np.isfinite(core).all() or not np.isfinite(uncertainty).all()):
        raise ValueError(f"{case} provisional reference arrays disagree with approval")
    return core, uncertainty, {"reviewed_file": str(path), "reviewed_sha256": shared["sha256"],
                               "approval_sha256": authorized_hash, "reviewed_core": len(core),
                               "full_uncertainty": len(uncertainty), "clinical_expert_signoff": "NOT_ESTABLISHED"}


def prepare(args):
    verify(SPLIT, SPLIT_SHA)
    split, exposure = read_json(SPLIT), read_json(args.exposure)
    case = args.case
    expected_partition = "development" if case in DEVELOPMENT else "validation"
    if case not in split[expected_partition]:
        raise ValueError("Patient membership differs from the frozen split")
    reference = approved_reference(args.approval, args.approval_sha256, case)
    old, historical = read_json(HISTORICAL_CAPTURE), read_json(HISTORICAL)
    verify(ECHO, old["echo_rules_sha256"])
    seed = 2026123600 + 40 * (DEVELOPMENT + VALIDATION).index(case)
    args.output = args.study / "geometry"
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.output / case
    protocol, survey = prepare_case(args, case, split, exposure, historical, old, reference_bundle=reference,
                                    seed=seed, grid=(12, 10), select_primary=False)
    survey += refine_survey(survey, args.packages / case, base / "reference.npz", protocol, np.asarray(MARGIN),
                            maximum=2000 - len(survey))
    bounds = np.asarray(protocol["workspace"])
    eligible = [r for r in survey if r["static_feasible"] and
                (np.minimum(r["command"] - bounds[0], bounds[1] - r["command"]) >= MARGIN).all()]
    target = sum(r["potential_first_hit_columns"] >= 3 for r in eligible)
    selected = ranked_views(eligible, [], protocol, 144) if target else []
    settings = {"seed": seed, "episode_size": 30, "translation_stage_mm": 8.,
                "orientation_stage_rad": .15, "margin": MARGIN}
    out = args.study / case
    episodes = make_episodes(out, base, protocol, survey, selected, settings)
    write_json(out / "plan.json", {"case": case, "partition": expected_partition, "surveyed": len(survey),
                                   "static_feasible": sum(r["static_feasible"] for r in survey),
                                   "in_plane": sum(r.get("core_samples_in_plane", 0) > 0 for r in survey),
                                   "in_fov": sum(r.get("core_samples_in_fov", 0) > 0 for r in survey),
                                   "potential_first_hit": sum(r.get("potential_first_hit_columns", 0) >= 3 for r in survey),
                                   "ranked_eligible": len(eligible), "eligible_targets": target,
                                   "planned_commands": len(selected), "purposes": dict(Counter(r["purpose"] for r in selected)),
                                   "planned_episodes": episodes, "settings": settings, "used_model_predictions": False})
    print(case, len(survey), target, len(selected), flush=True)


def continuation(args):
    """Schedule novel views or finish eligible commands skipped after a primary guard stop."""
    case = args.case
    if case not in DEVELOPMENT:
        raise ValueError("The continuation is limited to development cases")
    primary = args.primary / case
    report = read_json(primary / "labeling_report.json")
    plan = read_json(primary / "plan.json")
    survey = read_json(primary / "survey.json")
    protocol = read_json(primary / "protocol.json")
    verify(primary / "reference.npz", protocol["reference_sha256"])
    supports = report["gate_measures"]["positive_images"]
    episodes = sorted(primary.glob("episode-*"))
    events = [r for episode in episodes for r in ledger(episode / "capture/attempts.jsonl")]
    guard_stops = sum(r["status"] == "safety_stop" and "'command_clamped': True" in r["reason"] for r in events)
    recovery = not supports and bool(guard_stops)
    if not (supports or recovery):
        print(case, "no returned target evidence or interrupted eligible schedule to continue")
        return
    reasons = "unattempted_primary_commands_after_workspace_guard" if recovery else "novel_followup_after_supported_capture"
    margin = np.asarray(SETTINGS["s1082"]["margin"] if guard_stops else MARGIN)
    bounds = np.asarray(protocol["workspace"])
    early = sorted((r for r in survey if r.get("core_samples_in_fov", 0) and r["candidate_id"] < 10000),
                   key=lambda r: (-r["potential_first_hit_columns"], -r["score"], r["candidate_id"]))
    if not recovery and len(survey) < 2000 and early:
        survey.extend(refine_survey(survey, args.packages / case, primary / "reference.npz", protocol,
                                    margin, maximum=2000 - len(survey),
                                    centers=[r["command"] for r in early]))
    by_id = {r["candidate_id"]: r for r in survey}
    previous = [by_id[r["candidate_id"]] for episode in episodes
                for r in read_json(episode / "primary_manifest.json")["waypoints"]]
    used = {r["candidate_id"] for r in previous}
    if recovery:
        attempted = {r["candidate_id"] for r in events if r["status"] == "attempt_started"}
        available, previous = [r for r in previous if r["candidate_id"] not in attempted], [
            r for r in previous if r["candidate_id"] in attempted]
    else:
        available = [r for r in survey if r["candidate_id"] not in used]
    eligible = [r for r in available if r["static_feasible"]
                and (np.minimum(r["command"] - bounds[0], bounds[1] - r["command"]) >= margin).all()]
    rank = sorted((r for r in eligible if r["potential_first_hit_columns"] >= 3),
                  key=lambda r: (-r["score"], -r["potential_first_hit_columns"], r["candidate_id"]))
    targets = balanced(rank, 18 if recovery else 54, previous, protocol["ranking"], "geometry_target")
    if not targets:
        print(case, "no new distinct geometrically supported view for a continuation")
        return
    ranked = ranked_views(eligible, [*previous, *targets], protocol, 36)
    controls = [r for r in ranked if r["purpose"] != "geometry_target"][:min(18, max(6, len(targets) // 3))]
    selected = targets + controls
    settings = {**plan["settings"], "seed": plan["settings"]["seed"] + 12,
                "margin": margin.tolist(),
                "episode_size": 12 if guard_stops else plan["settings"]["episode_size"]}
    source = args.primary / "geometry" / case
    out = args.study / case
    episodes = make_episodes(out, source, protocol, survey, selected, settings)
    write_json(out / "plan.json", {"case": case, "partition": "development",
                                   "surveyed": len(survey), "primary_positive_count": supports,
                                   "purpose_of_batch": reasons, "primary_workspace_guard_stops": guard_stops,
                                   "planned_commands": len(selected), "purposes": dict(Counter(r["purpose"] for r in selected)),
                                   "planned_episodes": episodes, "settings": settings, "used_model_predictions": False})
    print(case, "followup", len(survey), len(selected), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "packages", "approval", "exposure", "primary"):
        parser.add_argument(f"--{key}", type=Path, required=key in {"study", "packages"})
    parser.add_argument("--case", choices=DEVELOPMENT + VALIDATION, required=True)
    parser.add_argument("--approval-sha256")
    args = parser.parse_args()
    if args.primary:
        continuation(args)
    elif args.approval and args.approval_sha256 and args.exposure:
        prepare(args)
    else:
        parser.error("primary acquisition requires --approval, --approval-sha256 and --exposure")
