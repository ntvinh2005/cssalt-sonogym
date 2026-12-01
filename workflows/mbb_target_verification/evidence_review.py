"""Render replay confirmation evidence separately from frozen anatomical overlays."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from workflows.mbb_direct_sonographic.prepare import read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import csv_table
from .evidence_replay import load_seal
from .evidence_verifier import PROPOSAL_ONLY, gap
from .native_verifier import diameter, is_distinct, observation
from .native_review import retain_archived_video
from .review import LABELS, bmode, scale


def scatter_rc(ax, points, color, marker="o", size=12):
    xy = np.asarray(points).reshape(-1, 2)
    if len(xy):
        ax.scatter(xy[:, 1], xy[:, 0], c=color, s=size, marker=marker)


def echoes_plot(job, ids, rows, images, heatmaps, overlays, offline, output):
    fig, axes = plt.subplots(len(ids), 3, figsize=(11, 2.5 * len(ids)), layout="constrained", squeeze=False)
    for i, panels in zip(ids, axes):
        record = rows[i]
        for ax in panels:
            bmode(ax, images[i])
        scale(panels[0])
        panels[0].set_title(f"Archived B-mode · frame {i}", fontsize=9)
        panels[1].imshow(np.ma.masked_where(heatmaps[i] < .10, heatmaps[i]), cmap="magma", alpha=.65, vmin=0, vmax=1)
        scatter_rc(panels[1], record["candidate_pixels"], "#249ddf", marker="s", size=10)
        scatter_rc(panels[1], record["echo"]["nearby_qualified_peaks_rc"], "#ffd43b", size=11)
        scatter_rc(panels[1], record["echo"]["matched_peaks_rc"], "#48e9f7", marker="+", size=28)
        disp = record["role"].replace("_", " ")
        panels[1].set_title(f"{disp}\nM1 {record['confidence']:.3f} · {record['echo']['matched_columns']} matched columns", fontsize=8)
        scatter_rc(panels[2], np.argwhere(overlays["target_geometry_mask"][i]), "#748fef")
        scatter_rc(panels[2], np.argwhere(overlays["target_visibility_mask"][i]), "#54e09b", marker="+", size=27)
        label = LABELS[offline[i]["visibility"]]
        panels[2].set_title(f"Offline anatomical evaluator · {label}", fontsize=8)
    fig.suptitle(f"Job {job} · Yellow: qualified peaks · cyan crosses: same-column matches\n"
                 "Middle: M1 component in blue · right: independent L5 target projection and echoes", fontsize=10)
    fig.savefig(output, dpi=194)
    plt.close(fig)


def spatial_plot(cases, output):
    fig = plt.figure(figsize=(11, 5), layout="constrained")
    palette = ["#a34b4a", "#167496", "#397c59", "#8865ad"]
    for j, (job, data, scored, reference) in enumerate(cases, 1):
        axis = fig.add_subplot(1, len(cases), j, projection="3d")
        attempt = next(a for a in data["A3"] if a["accepted"])
        support = attempt["support_frames"]
        first = support[0]
        ref = reference[first]
        axis.scatter(*ref[::6].T, color="#a4a4a4", alpha=.45, s=3, label="Offline reference")
        for color, i in zip(palette, support):
            points = np.asarray(data["frames"][i]["region_xyz_mm"])
            kind = "Source" if i == attempt["source_frame"] else "Local"
            axis.scatter(*points.T, color=color, s=15, alpha=.85, label=f"{kind} frame {i}")
        for group in attempt["hypotheses"][1:]:
            points = np.asarray(data["frames"][group["anchor_frame"]]["region_xyz_mm"])
            axis.scatter(*points.T, color="#a78b64", s=14, marker="x", label=f"Separate frame {group['anchor_frame']}")
        state = "offline checks passed" if scored["independently_correct"] else "offline echo requirement failed"
        axis.set(title=f"{job} · {state}", xlabel="Base X (mm)", ylabel="Base Y (mm)", zlabel="Base Z (mm)")
        axis.legend(loc="upper left", fontsize=7)
    fig.suptitle("A3 released regions in replay · bone reference shown for offline comparison")
    fig.savefig(output, dpi=195)
    plt.close(fig)


def compare_pair(a, b, frames, rules):
    p, q = [np.asarray(frames[i]["actor_base_to_ee_position_m"]) for i in (a.frame, b.frame)]
    ra, rb = np.asarray(a.rotation), np.asarray(b.rotation)
    angle = np.rad2deg(np.arccos(np.clip((np.sum(ra * rb) - 1.) / 2, -1, 1)))
    plane = np.rad2deg(np.arccos(np.clip(abs(ra[:, 1] @ rb[:, 1]), 0, 1)))
    return {"frames": [a.frame, b.frame], "distinct": is_distinct(a, b, rules),
            "translation_mm": float(1000 * np.linalg.norm(p-q)), "rotation_deg": float(angle),
            "plane_orientation_deg": float(plane), "region_p95_mm": gap(a, b),
            "combined_diameter_mm": diameter(np.concatenate([a.region_mm, b.region_mm]))}


def run(prior, replay, output):
    a3 = load_seal(replay, "A3_DECISIONS")
    evaluated = read_json(replay / "A3_EVALUATION.json")
    verify(replay / "A3_DECISIONS.json", evaluated["sealed_decisions_sha256"])
    checksums = {line.split()[1]: line.split()[0] for line in (prior / "SHA256SUMS").read_text().splitlines()}
    rule_file = Path("experiments/unity_two_stage_transfer/mbb_direct_sonographic_v2.json")
    rules = read_json(rule_file)
    output.mkdir(parents=True, exist_ok=False)
    actor_rows, associations, cases, audit, videos = [], [], [], {}, []
    for job, data in a3["sessions"].items():
        folder = prior / f"robot-{job}/session"
        meta = read_json(folder / "actor_result.json")
        acquisition = read_json(folder / "direct_target_actor.json")["frames"]
        review = prior / f"review-{job}"
        for name in ("frame_results.json", "evaluator_only_overlays.npz"):
            verify(review / name, checksums[f"review-{job}/{name}"])
        offline = read_json(review / "frame_results.json")
        with np.load(folder / "public/ultrasound.npz", allow_pickle=False) as a:
            images = a["ultrasound"]
        with np.load(folder / "direct_target_heatmaps.npz", allow_pickle=False) as a:
            heatmaps = a["heatmaps"]
        with np.load(review / "evaluator_only_overlays.npz", allow_pickle=False) as a:
            overlays = {k: a[k] for k in a.files}
        reference = overlays.pop("reference_robot_base_mm")
        frames = data["frames"]
        acceptances = evaluated["sessions"][job]["acceptances"]
        pairs, observations = [], []
        for i, r in enumerate(frames):
            actor_rows.append({"job": job, **{k: r[k] for k in ("frame", "acquisition", "image_hash", "role",
                                                               "confidence", "extent_mm", "source", "attempt")},
                               "association": r.get("association"), "echo_reason": r["echo"]["reason"],
                               "matched_columns": r["echo"]["matched_columns"],
                               "actor_center_to_echo_mm": r["echo"]["center_to_echo_mm"],
                               "offline_visibility": offline[i]["visibility"]})
            observations.append(observation(offline[i], acquisition[i], meta["stage1_region"]["ambiguous_z"][0]))
        for attempt in data["A3"]:
            for event in attempt["associations"]:
                associations.append({"job": job, "source_frame": attempt["source_frame"], **event})
        picks = sorted({i for a in acceptances for i in (a["source_frame"], *(s["frame_sequence"] for s in a["support"]))})
        for a in acceptances:
            source = a["source_frame"]
            support = [s["frame_sequence"] for s in a["support"]]
            for index, i in enumerate(support):
                for j in support[index+1:]:
                    pairs.append(compare_pair(observations[i], observations[j], offline, rules))
            actor_peaks = np.asarray(frames[source]["echo"]["matched_peaks_rc"]).reshape(-1, 2)
            evidence = overlays["target_visibility_mask"][source]
            audit.setdefault(job, []).append({
                "source": source, "source_role": frames[source]["role"], "actor_matched_peaks_rc": actor_peaks.tolist(),
                "offline_peaks_rc": np.argwhere(evidence).tolist(),
                "matched_peaks_on_offline_evidence": int(evidence[tuple(actor_peaks.T)].sum()) if len(actor_peaks) else 0,
                "support": support, "support_pair_geometry": pairs,
            })
            cases.append((job, data, a, reference))
        uncertain = [r["frame"] for r in frames if r.get("association") == "AMBIGUOUS_HYPOTHESIS"]
        proposed = [r["frame"] for r in frames if r["role"] == PROPOSAL_ONLY]
        competing = [r["frame"] for a in data["A3"] if a["accepted"] for r in a["associations"] if r["association"] == "SEPARATE_HYPOTHESIS"]
        picks = list(dict.fromkeys(picks + proposed[:1] + uncertain[:1] + competing[:1]))
        if picks:
            echoes_plot(job, picks, frames, images, heatmaps, overlays, offline, output / f"{job}-echo-evidence.png")
        videos.append(retain_archived_video(prior, job, output))
    if cases:
        spatial_plot(cases, output / "A3_replay_regions.png")
    csv_table(output / "A3_FRAME_ROLES.csv", actor_rows)
    csv_table(output / "A3_ASSOCIATIONS.csv", associations)
    write_json(output / "RELEASE_ECHO_GEOMETRY_AUDIT.json", audit)
    write_json(output / "ARCHIVED_VIDEO_VERIFICATION.json", videos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "replay", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    run(**vars(parser.parse_args()))

