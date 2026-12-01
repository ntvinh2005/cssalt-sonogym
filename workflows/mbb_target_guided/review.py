"""Draw survey geometry and actual B-mode with separate evidence overlays."""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import cKDTree

from workflows.mbb_direct_sonographic.prepare import read_json, verify, write_json
from workflows.mbb_direct_target_learning.label_pilot import POSITIVE
from workflows.mbb_direct_target_learning.review_pilot import draw_bmode, make_page, points

COLORS = {"outside plane": "#b6babf", "in plane outside FOV": "#9688ae", "in FOV below 3 first hits": "#d27a3c",
          "≥3 first hits": "#007d83", "planned acquisition": "#302541"}


def category(item):
    if item.get("potential_first_hit_columns", 0) >= 3:
        return "≥3 first hits"
    if item.get("core_columns", 0):
        return "in FOV below 3 first hits"
    if item.get("core_samples_in_plane", 0):
        return "in plane outside FOV"
    return "outside plane"


def plot_survey(rows, planned, out):
    bounds = ((118, 167), (100, 172))
    orientation = [p for p in rows if p["static_feasible"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    for name in list(COLORS)[:-1]:
        commands = np.array([r["command"] for r in orientation if category(r) == name])
        if not len(commands):
            continue
        alpha = .16 if name == "outside plane" else .6
        count = sum(category(r) == name for r in orientation)
        axes[0].scatter(commands[:, 0], commands[:, 1], label=f"{name} ({count})", s=16, alpha=alpha, c=COLORS[name])
        axes[1].scatter(np.rad2deg(commands[:, 2]), commands[:, 0], s=14, alpha=alpha, c=COLORS[name])
    selected = np.array([r["command"] for r in planned])
    axes[0].scatter(selected[:, 0], selected[:, 1], label=f"planned acquisition ({len(selected)})", marker="x",
                    s=19, alpha=.27, c=COLORS["planned acquisition"])
    axes[1].scatter(np.rad2deg(selected[:, 2]), selected[:, 0], marker="x", s=18, alpha=.28,
                    c=COLORS["planned acquisition"])
    axes[0].set(xlabel="Command X (volume index)", ylabel="Command Z (volume index)",
                xlim=bounds[0], ylim=bounds[1], title="Contact positions")
    axes[1].set(xlabel="Native in-plane direction (degrees)", ylabel="Command X (volume index)", title="Plane directions")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=8)
    fig.suptitle("Offline survey of the frozen right L5 reference")
    fig.savefig(out / "command_geometry.png", dpi=220)
    plt.close(fig)


def plot_planes(poses, surface, core, uncertainty, out, title, count):
    from vtk import vtkXMLPolyDataReader
    from vtk.util.numpy_support import vtk_to_numpy

    if not poses:
        return
    reader = vtkXMLPolyDataReader()
    reader.SetFileName(str(surface))
    reader.Update()
    xyz = vtk_to_numpy(reader.GetOutput().GetPoints().GetData())
    center = core.mean(axis=0)
    fig = plt.figure(figsize=(12, 5), layout="constrained")
    for j, (elev, azim, label) in enumerate(((29, -75, "Posterior and superior"), (27, 27, "Right lateral")), 1):
        ax = fig.add_subplot(1, 2, j, projection="3d")
        ax.scatter(*xyz[::2].T, s=1, alpha=.17, c="#656572", depthshade=False)
        ax.scatter(*uncertainty[::3].T, s=1.2, alpha=.18, c="#eca659", depthshade=False)
        ax.scatter(*core[::6].T, s=2.9, alpha=.8, c="#008884", depthshade=False)
        for i, row in enumerate(poses[:count]):
            corners = np.asarray(row.get("executed_plane_corners_ras_mm", row.get("plane_corners_ras_mm")))
            color = plt.colormaps["tab10"](i)
            ax.add_collection3d(Poly3DCollection([corners], alpha=.19, facecolor=color, edgecolor=color, linewidth=1))
            label_id = row.get("frame_sequence", row["candidate_id"])
            midpoint = corners.mean(axis=0)
            if np.max(np.abs(midpoint - center)) < 58:
                ax.text(*midpoint, str(label_id), fontsize=8, color=color)
        span = np.array([43, 50, 40])
        for lo, hi, set_lim in zip(center - span, center + span, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
            set_lim(lo, hi)
        ax.set_box_aspect(span)
        ax.set(xlabel="Right (mm)", ylabel="Anterior (mm)", zlabel="Superior (mm)", title=label)
        ax.view_init(elev, azim)
    fig.suptitle(title)
    fig.savefig(out, dpi=215)
    plt.close(fig)


def contact_sheet(rows, arrays, ids, out):
    fig, panels = plt.subplots(4, 4, figsize=(12.5, 13), layout="constrained")
    for ax in panels.flat:
        ax.axis("off")
    for i, ax in zip(ids, panels.flat):
        frame = rows[i]
        image = arrays["ultrasound"][i]
        shape = image.shape
        core = arrays["target_geometry_mask"][i]
        support = arrays["target_visibility_mask"][i]
        uncertainty = arrays["target_uncertainty_mask"][i]
        draw_bmode(ax, image, (-.5, shape[1] - .5, -.5, shape[0] - .5), 10)
        points(ax, uncertainty & ~core, "Uncertainty", marker=".", size=3, alpha=.5)
        points(ax, core, "Core footprint", marker="s", size=7, alpha=.9, hollow=True)
        points(ax, support, "Echo-supported core", marker="+", size=17)
        frame_kind = "direct" if frame["visibility"] == "TARGET_VISIBLE" else "partial"
        ax.set_title(f"Frame {frame['frame_sequence']:03d} · pose {frame.get('positive_pose_group', 'duplicate')}\n"
                     f"{frame_kind} · plane group {frame.get('positive_orientation_neighborhood', '–')}", fontsize=8)
    key = [("Core footprint", "#ffc743"), ("Echo-supported core", "#49eda4"), ("Uncertainty", "#efad70")]
    fig.legend([Line2D([0], [0], color=c, marker="o", linestyle="none") for _, c in key],
               [name for name, _ in key], loc="outside lower center", ncols=3)
    fig.suptitle("Qualifying target echoes in freshly executed simulated views")
    fig.savefig(out, dpi=175)
    plt.close(fig)


def plot_geometry_echo(rows, candidates, out):
    fig, panels = plt.subplots(1, 2, figsize=(12, 5.3), layout="constrained")
    success = np.array([r["visibility"] in POSITIVE for r in rows])
    scores = np.array([[r["predicted_first_hit_columns"], r["first_visible_core_candidate_columns"],
                        r["image_supported_core_columns"]] for r in rows])
    for pos, ax in enumerate(panels, 1):
        x, y = scores[:, 0], scores[:, pos]
        for values, mask, color in (("Qualifying B-mode", success, "#007d83"),
                                    ("Below echo criterion", ~success, "#af5f28")):
            xy, counts = np.unique(np.c_[x[mask], y[mask]], axis=0, return_counts=True)
            ax.scatter(*xy.T, s=11 + counts * 8, c=color, label=values, alpha=.72)
        upper = max(x.max(), y.max()) + 1
        ax.plot([0, upper], [0, upper], c="#555555", alpha=.40, linestyle=":")
        ax.axvline(2.5, c="#555555", alpha=.40, linestyle="--")
        ax.axhline(2.5, c="#555555", alpha=.40, linestyle="--")
        ax.set(xlim=(-.5, upper), ylim=(-.5, upper), xlabel="Nominal geometry first-hit columns",
               ylabel=("Executed-pose first-hit columns" if pos == 1 else "B-mode supported columns"))
    panels[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Nominal first-hit geometry, executed projection and actual echoes")
    fig.savefig(out / "geometry_to_echo.png", dpi=215)
    plt.close(fig)

    # Use paired corners to describe the nominal/actual displacement of each recorded plane.
    by_id = {p["candidate_id"]: p for p in candidates}
    residuals = []
    for i, row in enumerate(rows):
        nominal = np.array(by_id[row["candidate_id"]]["plane_corners_ras_mm"])
        measured = np.array(row["executed_plane_corners_ras_mm"])
        nd = np.cross(nominal[1] - nominal[0], nominal[3] - nominal[0])
        ed = np.cross(measured[1] - measured[0], measured[3] - measured[0])
        denominator = np.linalg.norm(nd) * np.linalg.norm(ed)
        if not denominator:
            continue
        normal_angle = np.rad2deg(np.arccos(np.clip(abs(nd @ ed / denominator), 0, 1)))
        residuals.append({"frame_sequence": row["frame_sequence"], "candidate_id": row["candidate_id"],
                          "nominal_executed_corners_rms_mm": float(np.sqrt(np.mean(np.sum((nominal - measured)**2, axis=1)))),
                          "plane_normal_angle_deg": float(normal_angle),
                          "predicted_first_hit_columns": int(scores[i, 0]),
                          "executed_first_hit_columns": int(scores[i, 1]),
                          "qualifying_echo_columns": int(scores[i, 2]), "disposition": row["geometry_echo_disposition"]})
    write_json(out / "geometry_to_echo.json", residuals)


def summarize_control_anatomy(rows, arrays, out):
    """Describe competitors around the actual negative and inconclusive captures."""
    from scipy.ndimage import maximum_filter1d

    report = {}
    for name, chosen in (("all_nonpositive", [i for i, r in enumerate(rows) if r["visibility"] not in POSITIVE]),
                         ("control_nonpositive", [i for i, r in enumerate(rows)
                                                  if r["purpose"] != "geometry_target" and
                                                  r["visibility"] not in POSITIVE])):
        identities, l4 = Counter(), 0
        for i in chosen:
            labels = arrays["anatomical_labels"][i]
            tp, sap = (bool((labels == label).any()) for label in (1, 2))
            identities["both_TP_and_SAP" if tp and sap else "TP_only" if tp else "SAP_only" if sap else "neither"] += 1
            first_l4 = arrays["first_bone_mask"][i] & (arrays["raw_simulator_labels"][i] == 28)
            close_echo = maximum_filter1d(arrays["qualifying_echo_mask"][i], 5, axis=0)
            l4 += int((first_l4 & close_echo).any(axis=0).sum() >= 3)
        report[name] = {"images": len(chosen), "right_L5_interface_classes": dict(identities),
                        "images_with_first_L4_and_nearby_echo_in_at_least_three_columns": l4}
    write_json(out / "control_anatomy.json", report)


def movie(capture, out, rows, arrays):
    import cv2

    if not (capture / "camera").is_dir():
        return
    eligible = [i for i, r in enumerate(rows) if (capture / "camera" / f"{r['frame_sequence']:03d}.jpg").is_file()]
    if not eligible:
        return
    # A contact image was captured only after moving to each recorded pose.
    path = out / "actual_acquisition.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5., (1024, 640))
    if not writer.isOpened():
        raise RuntimeError("MP4 writer could not be opened")
    try:
        for i in eligible:
            frame, image = rows[i], arrays["ultrasound"][i]
            robot = cv2.imread(str(capture / "camera" / f"{frame['frame_sequence']:03d}.jpg"))
            canvas = np.zeros((640, 1024, 3), dtype=np.uint8)
            canvas[49:559, :680] = cv2.resize(robot, (680, 510))
            lo, hi = np.percentile(image, [5, 99.5])
            gray = np.uint8(255 * np.clip((image - lo) / max(hi - lo, 1.e-6), 0, 1))
            sonogram = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            sonogram[arrays["target_geometry_mask"][i]] = (49, 179, 241)
            sonogram[arrays["target_visibility_mask"][i]] = (118, 233, 63)
            canvas[98:498, 700:1000] = cv2.resize(sonogram, (300, 400), interpolation=cv2.INTER_NEAREST)
            for msg, y in ((f"Offline acquisition | frame {frame['frame_sequence']:03d}", 34),
                           ((frame["visibility"] + "   " + frame["purpose"]).replace("_", " "), 600)):
                cv2.putText(canvas, msg, (24, y), cv2.FONT_HERSHEY_SIMPLEX, .66, (240, 240, 240), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    reader = cv2.VideoCapture(str(path))
    actual = 0
    while True:
        ok, img = reader.read()
        if not ok:
            break
        if img.shape[:2] != (640, 1024):
            raise ValueError("wrong decoded acquisition video size")
        actual += 1
    reader.release()
    if actual != len(eligible):
        raise ValueError(f"acquisition video frame count mismatch {actual} != {len(eligible)}")


def run(opts):
    schedule = read_json(opts.schedule)
    verify(opts.survey, schedule["survey_sha256"])
    rows = read_json(opts.survey)
    ids = {p["candidate_id"] for p in schedule["waypoints"]}
    planned = sorted((r for r in rows if r["candidate_id"] in ids), key=lambda r: (-r["score"], r["candidate_id"]))
    opts.output.mkdir(parents=True, exist_ok=False)
    plot_survey(rows, planned, opts.output)
    with np.load(opts.reference, allow_pickle=False) as atlas:
        core, uncertainty = (atlas[k] for k in ("annotation_core", "annotation_uncertainty_region"))
    if opts.surface:
        representatives = [next((r for r in planned if r["family"] == f), None)
                           for f in ("longitudinal", "oblique", "near_transverse")]
        plot_planes([r for r in representatives if r], opts.surface, core, uncertainty,
                    opts.output / "nominal_planes.png", "Nominal survey planes and evaluator-only anatomy", 3)
    if opts.evaluation is None:
        return
    meta = read_json(opts.evaluation / "manifest.json")
    frames = meta["frames"]
    if not frames:
        return
    label_path = opts.evaluation / "labels.npz"
    verify(label_path, meta["labels_sha256"])
    with np.load(label_path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in ("ultrasound", "anatomical_labels", "target_geometry_mask", "target_visibility_mask",
                                     "target_uncertainty_mask", "proximal_occluder_mask", "first_bone_mask",
                                     "raw_simulator_labels", "qualifying_echo_mask")}
    summarize_control_anatomy(frames, arrays, opts.output)
    plot_geometry_echo(frames, rows, opts.output)
    positives = [i for i, f in enumerate(frames) if f["visibility"] in POSITIVE]
    positives.sort(key=lambda i: (frames[i].get("positive_orientation_neighborhood", 999),
                                  frames[i].get("positive_pose_group", 999), i))
    for start in range(0, len(positives), 16):
        contact_sheet(frames, arrays, positives[start:start + 16], opts.output / f"all_positive_{start // 16 + 1:02d}.png")
    positive_planes = {}
    for i in positives:
        frame = frames[i]
        positive_planes.setdefault(frame.get("positive_orientation_neighborhood"), frame)
    if opts.surface:
        plot_planes(list(positive_planes.values()), opts.surface, core, uncertainty,
                    opts.output / "executed_positive_planes.png", "Executed positive planes and evaluator-only anatomy", 5)
    by_visibility = {}
    by_purpose = {}
    for i, f in enumerate(frames):
        by_visibility.setdefault(f["visibility"], i)
        if f["purpose"] != "geometry_target":
            by_purpose.setdefault(f["purpose"], i)
    examples = list(dict.fromkeys([*by_visibility.values(), *by_purpose.values()]))
    for start in range(0, len(examples), 4):
        view_rows = [{**r, "session": r["session_id"], "phase": r["executed_plane_family"]} for r in frames]
        make_page(examples[start:start + 4], view_rows, arrays, opts.output / f"evidence_{start // 4 + 1}.png",
                  "Executed pilot evidence and difficult controls", meta["pixel_spacing_mm"])
    if opts.capture:
        movie(opts.capture, opts.output, frames, arrays)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("survey", "schedule", "reference", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("surface", "evaluation", "capture"):
        cli.add_argument(f"--{name}", type=Path)
    run(cli.parse_args())
