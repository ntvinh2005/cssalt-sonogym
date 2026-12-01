"""Verify sealed A4 executions, score anatomy offline, and render the acquired evidence."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from two_stage_navigation.contracts import ultrasound_sha256
from workflows.mbb_direct_sonographic.prepare import read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import POSITIVE
from workflows.mbb_target_training.evaluate import read_ledger

from .evidence_replay import load_seal
from .evidence_review import compare_pair, scatter_rc
from .evidence_verifier import CONFIRMATION_ELIGIBLE
from .feasibility import FEASIBILITY_FIELDS
from .image_echo import echo_for
from .independent_live import EXPERIMENT, MODE, protocol
from .independent_verifier import DISCOVERY_PROPOSAL_ONLY, IndependentAttempt, discovery_role
from .live import BASE, M1_SHA, RULES_SHA, STAGE1_SHA, THRESHOLD
from .native_verifier import observation
from .review import LABELS, bmode, scale
from .robot_review import NATIVE_MODE, evaluate, shadow_video


def replay_sealed_attempts(actor, rows, images, rules, config):
    hashes, previous, attempts = set(), [], []
    tracker = None

    def close_attempt():
        nonlocal tracker
        decision = tracker.decision(previous)
        attempts.append(decision)
        previous.extend(tracker.groups[g["id"]] for g in decision["hypotheses"] if g["independently_supported"])
        tracker = None

    for i, (frame, row, image) in enumerate(zip(rows, actor["frames"], images, strict=True)):
        if (frame["frame_sequence"] != i or row["acquisition_id"] != frame["acquisition_id"]
                or frame["frame_sha256"] != row["frame_sha256"]
                or ultrasound_sha256(image) != frame["frame_sha256"]):
            raise ValueError("actor and public capture identity differ")
        public = {k: frame[k] for k in FEASIBILITY_FIELDS}
        rec = observation(public, row, actor["stage1_l5_command_boundary"],
                          tracker.source.acquisition if row["local"] and tracker else None,
                          tracker.index if row["local"] and tracker else None)
        echo = echo_for(image, row, rules, config)
        if echo != row["image_only_echo"]:
            raise ValueError("live A3 echo qualification differs from offline public replay")
        if row["local"]:
            if tracker is None or row["source_for_local"] != tracker.source.frame:
                raise ValueError("local image has no matching live attempt")
            commands = actor["local_commands_dispatched"]
            command = commands[row["local_command_index"]]
            if command["source_frame"] != tracker.source.frame or command["command"] != public["requested_relative_pose_index"]:
                raise ValueError("executed local frame does not match its dispatch")
            event = tracker.add(rec, echo)
            if event["association"] != row["online_association"] or event["role"] != row["evidence_role"]:
                raise ValueError("sealed local association differs")
        else:
            if tracker:
                close_attempt()
            if row["evidence_role"] != discovery_role(rec, echo, rules):
                raise ValueError("discovery role differs")
            if len(attempts) < len(actor["local_attempts"]):
                source_window = actor["local_attempts"][len(attempts)]
                if i == source_window["source_frame"]:
                    tracker = IndependentAttempt(rec, echo, len(attempts), rules, hashes)
        hashes.add(rec.image_hash)

    if tracker:
        close_attempt()
    if json.dumps(attempts, sort_keys=True) != json.dumps(actor["evidence_attempts"], sort_keys=True):
        raise ValueError("public re-execution does not reproduce all completed attempts")
    accepted = [a for a in attempts if a["accepted"]]
    if len(accepted) > 1 or bool(accepted) != actor["accepted"]:
        raise ValueError("inconsistent release state")
    if accepted and (actor["verifier"] != actor["evidence_attempts"][-1]
                     or accepted[0]["source_frame"] != actor["source_for_local"]
                     or not rows[accepted[0]["latest_observed_frame"]]["image_valid"]):
        raise ValueError("accepted result departs from causal online attempt")


def verify_fresh_actor(session):
    seal = session / "direct_target_actor.sha256"
    expected_files = {"direct_target_actor.json", "direct_target_heatmaps.npz",
                      "public/frames.jsonl", "public/ultrasound.npz"}
    entries = [line.split() for line in seal.read_text().splitlines()]
    if len(entries) != 4 or {name for _, name in entries} != expected_files:
        raise ValueError("incomplete actor receipt")
    for sha, path in entries:
        verify(session / path, sha)
    actor, result = (read_json(session / f) for f in ("direct_target_actor.json", "actor_result.json"))
    context = session.parent / "context"
    config = protocol(context / "readiness.json")
    verify(context / "readiness.json", actor["readiness_sha256"])
    verify(context / "historical_readiness.json", config["readiness_sha256"])
    if (actor["mode"] != MODE or actor["experiment"] != EXPERIMENT or actor["actor_fields"] != list(FEASIBILITY_FIELDS)
            or actor["stage1_provenance"] != "historical actor-visible cf7_00" or result["stage1_sha256"] != STAGE1_SHA
            or actor["stage1_l5_command_boundary"] != result["stage1_region"]["ambiguous_z"][0]
            or actor["original_readiness_status"] != "NOT_READY" or actor["threshold"] != THRESHOLD
            or actor["m1_sha256"] != M1_SHA or result["seed"] not in config["session_seeds"]
            or result["protocol_sha256"] != config["scan_sha256"] or not result["completed_trajectory"]
            or actor["incomplete_attempt"] or actor["planned_initial"] != config["initial_waypoints"]
            or len(actor["local_commands_dispatched"]) > config["local_attempt_budget"]
            or result["action_steps"] > config["action_steps"]):
        raise ValueError("live output does not satisfy the frozen A4 contract")
    rows = read_ledger(session / "public/frames.jsonl")
    if not len(rows) == len(actor["frames"]) == result["frame_count"] or not rows:
        raise ValueError("capture denominator differs from the frozen actor report")
    rules_path = BASE / "mbb_direct_sonographic_v2.json"
    verify(rules_path, RULES_SHA)
    with np.load(session / "public/ultrasound.npz", allow_pickle=False) as archive:
        replay_sealed_attempts(actor, rows, archive["ultrasound"], read_json(rules_path), config)
    return actor, result


def case_geometry(rows, ref, attempt, path):
    source = attempt["source_frame"]
    groups = attempt["hypotheses"]
    selected = attempt["support_frames"]
    entries = [(source, "Excluded discovery", "#bb512d", "x")]
    entries += [(i, "Confirmed local" if i in selected else "Unreleased local", "#137985", "o")
                for i in groups[0]["support_frames"]]
    entries += [(i, "Competing or separate", "#8a6ab6", "^")
                for g in groups[1:] for i in dict.fromkeys([g["anchor_frame"], *g["support_frames"]])]
    entries += [(i, "Ambiguous", "#c48614", "+") for i in attempt["ambiguous_frames"]]
    fig = plt.figure(figsize=(12, 5.5), layout="constrained")
    cloud = fig.add_subplot(121, projection="3d")
    cloud.scatter(*ref[source][::6].T, color="#9a9a9a", alpha=.55, s=4, label="L5 reference (offline)")
    for i, label, color, marker in entries:
        points = np.asarray(rows[i]["candidate_xyz_mm"])
        if points.size:
            cloud.scatter(*points.T, color=color, marker=marker, s=16, label=f"{label} {i}")
    if selected:
        center = np.median(np.asarray(attempt["region_xyz_mm"]), axis=0)
        cloud.scatter(*center, color="#0b555c", marker="*", s=125, edgecolor="white",
                      linewidth=.5, label="Final local-only median")
    axes = ("Base X (mm)", "Base Y (mm)", "Base Z (mm)")
    cloud.set(xlabel=axes[0], ylabel=axes[1], zlabel=axes[2], title="A4 regional hypotheses")
    cloud.legend(fontsize=7, loc="best")
    trajectory = fig.add_subplot(122, projection="3d")
    xyz = 1000 * np.asarray([r["actor_base_to_ee_position_m"] for r in rows])
    trajectory.plot(*xyz.T, color="#b2b2b2", linewidth=1, label="Executed path")
    plotted = set()
    for i, label, color, _ in entries:
        pose = np.asarray(rows[i]["actor_base_to_ee_rotation_columns"])
        trajectory.scatter(*xyz[i], color=color, s=24, label=label if label not in plotted else None)
        plotted.add(label)
        trajectory.quiver(*xyz[i], *pose[:, 1], length=4, color=color, linewidth=1)
        trajectory.text(*xyz[i], str(i), fontsize=7)
    trajectory.set(xlabel=axes[0], ylabel=axes[1], zlabel=axes[2], title="Achieved probe poses and plane normals")
    trajectory.legend(fontsize=7)
    fig.suptitle(attempt["status"].replace("_", " "))
    fig.savefig(path, dpi=205)
    plt.close(fig)


def draw_attempt(job, rows, images, heatmaps, overlays, ref, attempt, out):
    ids = list(dict.fromkeys([attempt["source_frame"], *attempt["hypotheses"][0]["support_frames"],
                              *attempt["ambiguous_frames"][:1],
                              *[g["anchor_frame"] for g in attempt["hypotheses"][1:3]]]))
    if len(ids) == 1:
        first_local = next((a["frame"] for a in attempt["associations"] if rows[a["frame"]].get("visibility")), None)
        if first_local is not None:
            ids.append(first_local)
    fig, panels = plt.subplots(len(ids), 3, figsize=(11, 2.55 * len(ids)), layout="constrained", squeeze=False)
    for i, (raw, online, offline) in zip(ids, panels, strict=True):
        row = rows[i]
        for ax in (raw, online, offline):
            bmode(ax, images[i])
        kind = ("Excluded discovery" if i == attempt["source_frame"] else
                "Confirmed local" if i in attempt["support_frames"] else "Unreleased local")
        scale(raw)
        raw.set_title(f"Raw B-mode · frame {i} · {kind}", fontsize=9)
        online.imshow(np.ma.masked_less(heatmaps[i], .10), cmap="magma", alpha=.65, vmin=0, vmax=1)
        scatter_rc(online, row.get("candidate_pixels", []), "#249ddf", marker="s", size=9)
        echo = row["image_only_echo"]
        scatter_rc(online, echo["nearby_qualified_peaks_rc"], "#ffd43b")
        scatter_rc(online, echo["matched_peaks_rc"], "#48e9f7", marker="+", size=27)
        online.set_title(f"{row['evidence_role'].replace('_', ' ')}\nM1 {row.get('confidence', 0.):.3f} · {echo['matched_columns']} echo columns",
                         fontsize=8)
        scatter_rc(offline, np.argwhere(overlays["target_geometry_mask"][i]), "#748fef")
        scatter_rc(offline, np.argwhere(overlays["target_visibility_mask"][i]), "#54e09b", marker="+", size=27)
        offline.set_title(f"Offline anatomical evaluation · {LABELS.get(row.get('visibility'), 'invalid exposure')}",
                          fontsize=8)
    fig.suptitle(f"{job} · Blue candidate, yellow echo peaks, cyan matches, green offline target evidence", fontsize=10)
    fig.savefig(out / f"{job}-bmode-and-evidence.png", dpi=200)
    plt.close(fig)
    case_geometry(rows, ref, attempt, out / f"{job}-regions-and-viewpoints.png")


def build_figure(job, rows, images, heatmaps, overlays, ref, attempts, out):
    for attempt in attempts:
        name = f"{job} attempt {attempt['attempt'] + 1}"
        draw_attempt(name, rows, images, heatmaps, overlays, ref, attempt, out)


def fresh(opts):
    actor, result = verify_fresh_actor(opts.robot)
    rows, images, heatmaps, masks, references, info = evaluate(opts, actor_verifier=lambda _: (actor, result))
    if not info["information_boundary"]["initial_scan_matches_nonprivileged_shadow"]:
        raise ValueError("initial trajectory differs from the actor-visible baseline")
    if info["online_offline_inference_parity"]["classification_changes"]:
        raise ValueError("batch inference and live prediction disagree at the frozen operating threshold")
    final, decision = info["final"], actor["verifier"]
    accepted = actor["accepted"]
    selected = decision["support_frames"] if accepted else []
    support = [{k: rows[i][k] for k in ("frame_sequence", "visibility", "image_supported_core_columns",
                                       "center_to_qualified_echo_mm", "core_center_distance_mm",
                                       "envelope_center_distance_mm", "frame_sha256")} for i in selected]
    anatomical = bool(support) and all(r["visibility"] in POSITIVE and r["image_supported_core_columns"] > 0
                                      and r["center_to_qualified_echo_mm"] is not None
                                      and r["center_to_qualified_echo_mm"] <= 2 for r in support)
    status = ("FAILED_DISCOVERY" if not actor["local_attempts"] else "FAILED_LOCAL_VERIFICATION")
    if accepted:
        status = ("FEASIBLE_IN_SESSION" if anatomical and final["median_core_mm"] <= 2
                  and final["median_point_core_mm"] <= 2 else "FAILED_INDEPENDENT_ANATOMICAL_CORRESPONDENCE")
    rules = read_json(BASE / "mbb_direct_sonographic_v2.json")
    view_audit = []
    if selected:
        source = decision["source_frame"]
        if source in selected or len(selected) < 2 or any(not rows[i]["local"] for i in selected):
            raise ValueError("A4 confirmation is not local-view-only")
        source_rec = observation(rows[source], rows[source], actor["stage1_l5_command_boundary"])
        local = [observation(rows[i], rows[i], actor["stage1_l5_command_boundary"]) for i in selected]
        view_audit = [compare_pair(a, b, rows, rules) for a, b in
                      [*((source_rec, v) for v in local), *combinations(local, 2)]]
        if not all(p["distinct"] for p in view_audit):
            raise ValueError("A4 supporting views are pose redundant")
    past_hashes = set()
    for historical in opts.novelty_prior:
        past_hashes.update(r["frame_sha256"] for r in read_ledger(historical / "public/frames.jsonl"))
    audited_novel = [i for i, row in enumerate(rows) if row["image_valid"] and row["novel_exact_image"]
                     and row["frame_sha256"] not in past_hashes]
    info.update(feasibility_verdict=status, online_support_offline_audit=support, achieved_view_pairs=view_audit,
                completed_local_attempts=len(actor["evidence_attempts"]), action_steps=result["action_steps"],
                discovery_proposals=sum(r["evidence_role"] == DISCOVERY_PROPOSAL_ONLY for r in rows),
                local_dispatched=len(actor["local_commands_dispatched"]),
                local_confirmation_eligible=sum(r["local"] and r["evidence_role"] == CONFIRMATION_ELIGIBLE for r in rows),
                rejected_attempts=dict(Counter(a["status"] for a in actor["evidence_attempts"] if not a["accepted"])),
                local_associations=dict(Counter(r["online_association"] for r in rows if r["local"])),
                eligible_local_frame_ids=[r["frame_sequence"] for r in rows
                                          if r["local"] and r["evidence_role"] == CONFIRMATION_ELIGIBLE],
                exact_novel_valid_images=len(audited_novel), exact_novel_confirming_images=len(set(selected) & set(audited_novel)))
    info["information_boundary"]["sealed_online_attempts_reproduced_from_public_bmode_and_pose"] = True
    write_json(opts.output / "session_results.json", info)
    overlays = {key: np.stack([a[key] for a in masks]) for key in masks[0]}
    build_figure(f"A4 seed {result['seed']}", rows, images, heatmaps, overlays, references,
                 actor["evidence_attempts"], opts.output)
    video_rows = [{**r, "online_association": r.get("online_association", r["evidence_role"])} for r in rows]
    shadow_video(opts.robot, video_rows, images, heatmaps, masks, references,
                 {**info, "mode": NATIVE_MODE, "status": f"A4 {'ACCEPTED' if accepted else 'ABSTAINED'}"}, opts.output)


def historical(prior, replay, output):
    decisions = load_seal(replay, "A4_DECISIONS")
    evaluated = read_json(replay / "A4_EVALUATION.json")
    verify(replay / "A4_DECISIONS.json", evaluated["sealed_decisions_sha256"])
    checksums = {line.split()[1]: line.split()[0] for line in (prior / "SHA256SUMS").read_text().splitlines()}
    output.mkdir()
    for job, session in decisions["sessions"].items():
        robot = prior / f"robot-{job}/session"
        folder = prior / f"review-{job}"
        for name in ("frame_results.json", "evaluator_only_overlays.npz"):
            path = folder / name
            verify(path, checksums[str(path.relative_to(prior))])
        offline = read_json(folder / "frame_results.json")
        rows = [{**r, "image_only_echo": a["echo"], "evidence_role": a["role"]}
                for r, a in zip(offline, session["frames"], strict=True)]
        with np.load(robot / "public/ultrasound.npz") as archive:
            images = archive["ultrasound"]
        with np.load(robot / "direct_target_heatmaps.npz") as archive:
            heatmaps = archive["heatmaps"]
        with np.load(folder / "evaluator_only_overlays.npz") as overlays:
            build_figure(f"A4 replay {job}", rows, images, heatmaps, overlays, overlays["reference_robot_base_mm"],
                         session["A4"], output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("historical", "fresh", "figures"))
    for key in ("prior", "replay", "robot", "reference", "labels", "semantics", "checkpoint", "t4",
                "pool", "historical", "prospective", "prior-robot", "output"):
        p.add_argument(f"--{key}", type=Path)
    p.add_argument("--novelty-prior", type=Path, nargs="*", default=[])
    args = p.parse_args()
    if args.mode == "historical":
        historical(args.prior, args.replay, args.output)
    elif args.mode == "figures":
        actor, result = verify_fresh_actor(args.robot)
        rows = read_json(args.output / "frame_results.json")
        with (np.load(args.robot / "public/ultrasound.npz") as ultrasound,
              np.load(args.robot / "direct_target_heatmaps.npz") as heat,
              np.load(args.output / "evaluator_only_overlays.npz") as overlays):
            build_figure(f"A4 seed {result['seed']}", rows, ultrasound["ultrasound"], heat["heatmaps"], overlays,
                         overlays["reference_robot_base_mm"], actor["evidence_attempts"], args.output)
    else:
        fresh(args)
