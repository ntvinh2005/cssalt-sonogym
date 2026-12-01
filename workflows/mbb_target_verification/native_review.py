"""Render archived ultrasound with sealed native replay and independent echo evidence."""

import argparse
from pathlib import Path
import shutil

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from workflows.mbb_direct_sonographic.prepare import digest, read_json, verify, write_json
from workflows.mbb_target_guided.evaluate import csv_table
from .review import LABELS, bmode, overlays, scale


def image_panels(picks, images, heat, masks, rows, title, dest):
    fig, axs = plt.subplots(len(picks), 3, figsize=(10., 3.15 * len(picks)), layout="constrained", squeeze=False)
    for i, panels in zip(picks, axs):
        row = rows[i]
        for ax in panels:
            bmode(ax, images[i])
        scale(panels[0])
        panels[0].set_title(f"Archived B-mode · frame {i:03d}", fontsize=10)
        panels[1].imshow(np.ma.masked_where(heat[i] < .12, heat[i]), cmap="magma", vmin=0, vmax=1, alpha=.65)
        if row["model_detected"]:
            extent = np.zeros(images[i].shape, dtype=bool)
            extent[tuple(np.asarray(row["candidate_pixels"]).T)] = True
            overlays(panels[1], extent, "#29ddf3", 6)
        panels[1].set_title(f"Frozen M1 · confidence {row.get('confidence', 0):.3f}", fontsize=10)
        overlays(panels[2], masks["target_geometry_mask"][i], "#77b5ff")
        overlays(panels[2], masks["target_visibility_mask"][i], "#60f0a7")
        echo = row.get("center_to_qualified_echo_mm")
        description = f"\nCenter to qualified echo {echo:.2f} mm" if echo is not None else ""
        panels[2].set_title(f"Offline · {LABELS[row['visibility']]}{description}", fontsize=9)
    fig.suptitle(title + "\nBlue: reference projection · green: qualified echo · cyan: M1 candidate", fontsize=10)
    fig.savefig(dest, dpi=190)
    plt.close(fig)


def retain_archived_video(prior, job, output):
    review = prior / f"review-{job}"
    receipt = read_json(review / "video_verified.json")
    source = review / receipt["path"]
    verify(source, receipt["sha256"])
    retained = output / f"{job}-historical-active-simulator.mp4"
    shutil.copyfile(source, retained)
    decoder, count = cv2.VideoCapture(str(retained)), 0
    try:
        while True:
            ok, frame = decoder.read()
            if not ok:
                break
            if tuple(frame.shape[:2][::-1]) != tuple(receipt["dimensions_px"]):
                raise ValueError("archived frame dimensions differ")
            count += 1
    finally:
        decoder.release()
    if count != receipt["decoded_frames"]:
        raise ValueError("archived video frame count differs")
    return {"job": job, "file": retained.name, "frames": count, "sha256": digest(retained),
            "scope": "actual previous simulator execution, not a fresh acquisition or native-verifier release"}


def run(prior, replay, output):
    sealed = replay / "REPLAY_DECISIONS.json"
    verify(sealed, (replay / "REPLAY_DECISIONS.sha256").read_text().split()[0])
    scored = read_json(replay / "REPLAY_EVALUATION.json")
    verify(sealed, scored["sealed_decisions_sha256"])
    decisions = read_json(sealed)["sessions"]
    manifest = {line.split()[1]: line.split()[0] for line in (prior / "SHA256SUMS").read_text().splitlines()}
    output.mkdir(parents=True)
    associations, groups, frame_rows, videos = [], [], [], []
    for job, result in decisions.items():
        archived = prior / f"robot-{job}/session"
        review = prior / f"review-{job}"
        for rel in ("frame_results.json", "evaluator_only_overlays.npz"):
            verify(review / rel, manifest[f"review-{job}/{rel}"])
        rows = read_json(review / "frame_results.json")
        with np.load(archived / "public/ultrasound.npz", allow_pickle=False) as source:
            images = source["ultrasound"]
        with np.load(archived / "direct_target_heatmaps.npz", allow_pickle=False) as source:
            heat = source["heatmaps"]
        with np.load(review / "evaluator_only_overlays.npz", allow_pickle=False) as source:
            masks = {key: source[key] for key in ("target_geometry_mask", "target_visibility_mask")}
        for index, a in enumerate(result["A2"]):
            for e in a["associations"]:
                associations.append({"job": job, "source_frame": a["source_frame"], **e, "offline_visibility": rows[e["frame"]]["visibility"]})
            for g in a["hypotheses"]:
                groups.append({"job": job, "attempt": index, "source_frame": a["source_frame"], "decision": a["status"], **g})
        for row in rows:
            frame_rows.append({"job": job, **{key: row.get(key) for key in (
                "frame_sequence", "acquisition_id", "frame_sha256", "actor_base_to_ee_position_m",
                "actor_base_to_ee_rotation_columns", "local", "source_for_local", "local_command_index",
                "image_valid", "confidence", "candidate_extent_mm", "status", "visibility", "core_center_distance_mm")}})
        incorrect = [x for x in scored["sessions"][job]["A2"]["acceptances"] if not x["independently_correct"]]
        correct = [x for x in scored["sessions"][job]["A2"]["acceptances"] if x["independently_correct"]]
        for kind, acceptances in (("unsupported_release", incorrect), ("supported_release", correct)):
            for a in acceptances:
                picks = [p["frame_sequence"] for p in a["support"]]
                outcome = ("fails the independent echo check" if kind == "unsupported_release"
                           else "passes independent echo and geometry checks")
                title = f"{job} · A2 replay {outcome}"
                image_panels(picks, images, heat, masks, rows, title, output / f"{job}-{kind}.png")
        negatives = [i for i, r in enumerate(rows) if r["model_detected"] and r["visibility"] in
                     {"TARGET_OUT_OF_PLANE", "TARGET_OUT_OF_FOV", "TARGET_OCCLUDED"}]
        if negatives:
            picks = sorted(negatives, key=lambda i: (
                not rows[i]["local"], -rows[i]["confidence"]))[:2]
            image_panels(picks, images, heat, masks, rows, f"{job} · Other M1 hypotheses on archived frames",
                         output / f"{job}-contradictory_candidates.png")
        videos.append(retain_archived_video(prior, job, output))
    csv_table(output / "A2_ASSOCIATIONS.csv", associations)
    csv_table(output / "A2_HYPOTHESES.csv", groups)
    csv_table(output / "REPLAY_FRAMES.csv", frame_rows)
    write_json(output / "ARCHIVED_VIDEO_VERIFICATION.json", videos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior", "replay", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    run(**vars(parser.parse_args()))

