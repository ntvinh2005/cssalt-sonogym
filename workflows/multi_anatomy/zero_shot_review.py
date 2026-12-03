"""Render real capture data, provisional anatomy and sealed model evidence."""

import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
import numpy as np
import pyvista as pv

from workflows.mbb_direct_sonographic.prepare import read_json, write_json
from workflows.mbb_direct_target_learning.label_pilot import POSITIVE
from .zero_shot_prepare import CASES

ORANGE = "#f5853d"
CYAN = "#55d0e7"
GREEN = "#77db77"
PURPLE = "#e251d0"


def fov_depth(core, profiles):
    depth, horizontal = [], []
    for r in profiles:
        if not r.get("core_samples_in_plane"):
            continue
        plane = np.asarray(r["plane_corners_ras_mm"])
        width, height = plane[1] - plane[0], plane[3] - plane[0]
        width /= np.linalg.norm(width)
        height /= np.linalg.norm(height)
        delta = core - plane[0]
        projected = delta[np.abs(delta @ np.cross(width, height)) <= .75]
        depth.extend((projected @ height).tolist())
        horizontal.extend((projected @ width).tolist())
    d, x = np.asarray(depth), np.asarray(horizontal)
    return {
        "scope": "nominal section samples from reduced-pose survey plane corners",
        "depth_samples": len(d), "valid_depth_mm": [-.25, 99.75],
        "minimum_depth_mm": float(d.min()) if len(d) else None,
        "median_depth_mm": float(np.median(d)) if len(d) else None,
        "maximum_depth_mm": float(d.max()) if len(d) else None,
        "past_depth_limit": int((d >= 99.75).sum()), "outside_lateral_extent": int(((x < -.25) | (x >= 74.75)).sum()),
    }


def anatomy(case, package, core, envelope, profiles, rows, out, *, model=True):
    source = read_json(package / "annotation/manifest.json")
    image = nib.load(source["native_ct"])
    voxel = nib.affines.apply_affine(np.linalg.inv(image.affine), core)
    middle = np.rint(np.median(voxel, axis=0)).astype(int)
    low = np.maximum(0, middle - [16, 0, 13])
    high = np.minimum(image.shape, middle + [17, 1, 15])
    slab = (slice(low[0], high[0]), middle[1], slice(low[2], high[2]))
    fig = plt.figure(figsize=(16, 5.3), layout="constrained")
    ax = fig.add_subplot(131)
    ct = np.asarray(image.dataobj[slab]).T
    mm = image.header.get_zooms()[0]
    extent = [(low[0]-.5)*mm, (high[0]-.5)*mm, (low[2]-.5)*mm, (high[2]-.5)*mm]
    ax.imshow(ct, cmap="gray", origin="lower", extent=extent, vmin=-160, vmax=950)
    for level, color in (("L4", CYAN), ("L5", ORANGE)):
        mask = np.asarray(nib.load(source["native_masks"][level]).dataobj[slab]).T > 0
        if mask.any() and not mask.all():
            ax.contour(mask, levels=[.5], colors=[color], origin="lower", extent=extent, linewidths=.7)
    rim_v = nib.affines.apply_affine(np.linalg.inv(image.affine), envelope)
    for pts, color, size in ((rim_v, "#eadc77", 4), (voxel, GREEN, 22)):
        picked = pts[np.abs(pts[:, 1] - middle[1]) <= .5]
        ax.scatter(mm*picked[:, 0], mm*picked[:, 2], s=size, c=color)
    ax.set(title=f"Native CT, coronal j={middle[1]}", xlabel="R voxel axis (mm)", ylabel="S voxel axis (mm)")
    pos = np.median(core, axis=0)
    nii = nib.load(package / "combined_label_map.nii.gz")
    vtk = pv.read(package / "vertebrae_L5.stl")
    cloud = nib.affines.apply_affine(nii.affine, vtk.points[::3]) - pos
    fig.suptitle(f"{case} | offline anatomy and planes | green: provisional bone region")
    for index, actual in ((132, False), (133, True)):
        ax = fig.add_subplot(index, projection="3d")
        ax.scatter(*cloud.T, s=1.1, c="#879294", alpha=.33)
        ax.scatter(*(core - pos).T, c=GREEN, s=20, alpha=.95)
        if actual:
            choices = sorted(rows, key=lambda r: (r["image_supported_core_columns"],
                                                   r["confidence"] if model else 0), reverse=True)[:3]
            key = "executed_plane_corners_ras_mm"
            selected = [r for r in rows if r["direct_candidate"]] if model else []
            if selected:
                regions = []
                for row in selected:
                    archive = Path(row["inference_archive"]).with_name("candidates.json")
                    candidate = model_candidates(archive)[row["inference_archive_index"]]
                    pixels = np.asarray(candidate["candidate_pixels"])
                    corners = np.asarray(row[key])
                    regions.append(corners[0] + pixels[:, :1] * (corners[3] - corners[0]) / 199
                                   + pixels[:, 1:] * (corners[1] - corners[0]) / 149)
                points = np.concatenate(regions) - pos
                ax.scatter(*points.T, c=PURPLE, s=8, label="size-eligible M1 region pixels")
                ax.legend(loc="upper left", fontsize=7)
            title = "Achieved image planes and M1 regions" if model else "Achieved image planes"
        else:
            in_plane = [r for r in profiles if r.get("core_samples_in_plane")]
            choices = []
            for name in ("longitudinal", "near_transverse", "oblique"):
                same = [r for r in in_plane if r["family"] == name]
                if same:
                    choices.append(max(same, key=lambda r: r["score"]))
            key = "plane_corners_ras_mm"
            title = "Nominal survey image planes"
        for p, color in zip(choices, (ORANGE, CYAN, "#c6a2ed")):
            plane = np.asarray(p[key]) - pos
            ax.add_collection3d(Poly3DCollection([plane], alpha=.19, facecolor=color, edgecolor=color))
        ax.set(title=title, xlabel="R (mm)", ylabel="A (mm)", zlabel="S (mm)",
               xlim=(-45, 45), ylim=(-45, 75), zlim=(-52, 52))
        ax.set_box_aspect((90, 120, 104))
        ax.view_init(19, -61)
    fig.savefig(out / f"{case}-geometry.png", dpi=155)
    plt.close(fig)


def motion(case, rows, root, out):
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    schedule = read_json(root / "primary_manifest.json")
    plan = np.array([p["command"][:2] for p in schedule["waypoints"]]) * 1.5
    ax.scatter(*plan.T, marker="x", color="#b6b4b1", s=17, label="frozen commands")
    for session in sorted({r["dataset_session_id"] for r in rows}):
        chosen = [r for r in rows if r["dataset_session_id"] == session]
        executed = np.array([r["executed_reduced_command"][:2] for r in chosen]) * 1.5
        line, = ax.plot(*executed.T, "o--", ms=3, lw=.8, label=f"{session} sampled poses")
        positive = [r["visibility"] in POSITIVE for r in chosen]
        ax.scatter(*executed[positive].T, color=line.get_color(), edgecolor="#183512", s=42, linewidth=.8)
    ax.set(title=f"{case} | commanded and achieved waypoints", xlabel="Reduced x (mm)", ylabel="Reduced z (mm)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=7)
    fig.savefig(out / f"{case}-trajectory.png", dpi=165)
    plt.close(fig)


@lru_cache(maxsize=10)
def array(path, key):
    with np.load(path, allow_pickle=False) as data:
        return data[key]


@lru_cache(maxsize=8)
def model_candidates(path):
    return read_json(path)


def get_frame(row):
    idx = row["label_archive_index"]
    image = np.load(row["public_bmode_path"], allow_pickle=False)
    heat = array(row["inference_archive"], "heatmaps")[row["inference_archive_index"]]
    target = array(row["label_archive"], "target_visibility_mask")[idx]
    geometry = array(row["label_archive"], "target_geometry_mask")[idx]
    return image, heat, target, geometry


def bmode(ax, image, scale=True):
    v1, v2 = np.percentile(image, [3, 99])
    ax.imshow(image, cmap="gray", vmin=v1, vmax=v2)
    if scale:
        bottom = image.shape[0] - 13
        ax.plot((8, 28), (bottom, bottom), color="white", lw=1.5)
        ax.text(8, bottom - 4, "10 mm", color="white", fontsize=6)
    ax.axis("off")


def figures_for_examples(case, rows, out):
    groups = [
        [r for r in rows if r["visibility"] in POSITIVE and r["direct_candidate"]
         and r["distance_3d_core_mm"] <= 2],
        [r for r in rows if r["visibility"] in POSITIVE and r["direct_candidate"]
         and r["distance_3d_core_mm"] > 2],
        [r for r in rows if r["visibility"] in POSITIVE and not r["model_detected"]],
        [r for r in rows if r["visibility"] in ("TARGET_OUT_OF_PLANE", "TARGET_OUT_OF_FOV") and r["model_detected"]],
        [r for r in rows if r["difficult_supervised_negative"] and not r["model_detected"]],
        [r for r in rows if r["visibility"] in ("TARGET_OCCLUDED", "VISIBILITY_UNCERTAIN")],
    ]
    names = ("Positive within 2 mm", "Displaced positive detection", "Miss",
             "False detection", "Difficult negative", "Diagnostic evidence")
    chosen = [(max(g, key=lambda r: r["confidence"]), name) for g, name in zip(groups, names) if g]
    if not chosen and rows:
        chosen = [(max(rows, key=lambda r: r["confidence"]), "Highest frozen M1 confidence")]
    if chosen:
        fig, axes = plt.subplots(len(chosen), 3, figsize=(9, 3.15*len(chosen)), squeeze=False, layout="constrained")
        for (row, name), (raw, pred, label) in zip(chosen, axes, strict=True):
            image, heat, visible, projected = get_frame(row)
            for ax in (raw, pred, label):
                bmode(ax, image)
            raw.set_title(f"{name}\n{row['dataset_session_id']} / {row['frame_sequence']}", fontsize=9)
            hm = np.ma.masked_less(heat, .15)
            pred.imshow(hm, cmap="magma", vmin=0, vmax=1, alpha=.67)
            pred.scatter(row["row_col"][1], row["row_col"][0], color=PURPLE, marker="+", s=33)
            pred.set_title(f"M1 only  {row['confidence']:.3f}\nsize {row['candidate_extent_mm']:.1f} mm", fontsize=9)
            for m, c in ((projected, CYAN), (visible, GREEN)):
                rr, cc = np.where(m)
                label.scatter(cc, rr, c=c, s=8)
            label.set_title(row["visibility"].removeprefix("TARGET_").replace("_", " ").lower()
                            + "\ncyan projection · green echo", fontsize=9)
        fig.savefig(out / f"{case}-examples.png", dpi=165)
        plt.close(fig)
    positives = [r for r in rows if r["visibility"] in POSITIVE]
    if positives:
        columns = min(len(positives), 8)
        fig, axes = plt.subplots(int(np.ceil(len(positives) / columns)), columns, squeeze=False,
                                 figsize=(columns*2.1, 2.4*np.ceil(len(positives) / columns)), layout="constrained")
        for ax, row in zip(axes.flat, positives):
            image, _, visible, _ = get_frame(row)
            bmode(ax, image)
            rr, cc = np.where(visible)
            ax.scatter(cc, rr, s=5, c=GREEN)
            ax.set_title(f"{row['seed'] % 1000}:{row['frame_sequence']} / {row['confidence']:.2f}", fontsize=7)
        for axis in list(axes.flat)[len(positives):]:
            axis.set_axis_off()
        fig.suptitle(f"{case} | all {len(positives)} supported frames | session suffix : frame / confidence")
        fig.savefig(out / f"{case}-positive-contact.png", dpi=150)
        plt.close(fig)


def video(case, rows, out, *, model=True):
    panels = [(r, Path(r["capture_directory"]) / "camera" / f"{r['frame_sequence']:03d}.jpg") for r in rows]
    available = [(r, p) for r, p in panels if p.is_file()]
    if not available:
        return {"status": "NO_CAMERA_FRAMES"}
    path = str(out / f"{case}-actual-capture.mp4")
    size = (1040, 540)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 5, size)
    if not writer.isOpened():
        raise ValueError("Could not encode actual acquisition video")
    try:
        for r, camera in available:
            rgb = cv2.imread(str(camera))
            if rgb is None:
                raise ValueError(f"Could not decode {camera}")
            image = np.load(r["public_bmode_path"], allow_pickle=False)
            a, b = np.percentile(image, [3, 99])
            y = np.uint8(np.clip((image - a) / max(b-a, 1e-8), 0, 1) * 255)
            width = round(400 * y.shape[1] / y.shape[0])
            dimensions = (width, 400)
            raw = cv2.resize(cv2.cvtColor(y, cv2.COLOR_GRAY2BGR), dimensions)
            canvas = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            canvas[44:514, :690] = cv2.resize(rgb, (690, 470))
            if model:
                heat = array(r["inference_archive"], "heatmaps")[r["inference_archive_index"]]
                hot = cv2.resize(cv2.applyColorMap(np.uint8(255*heat), cv2.COLORMAP_MAGMA), dimensions)
                depth = cv2.resize(heat.astype(np.float32), dimensions)
                raw = np.where(depth[..., None] >= .25, cv2.addWeighted(raw, .55, hot, .45, 0), raw)
                label = f"M1 {r['confidence']:.3f}   {'size-eligible' if r['direct_candidate'] else 'abstain'}"
            else:
                label = f"{image.shape[0] * .5:g} mm native B-mode"
            canvas[80:480, 715:715+width] = raw
            cv2.putText(canvas, f"{case}   frame {r['frame_sequence']}   {label}",
                        (14, 28), cv2.FONT_HERSHEY_SIMPLEX, .68, (245, 245, 245), 1, cv2.LINE_AA)
            writer.write(canvas)
    finally:
        writer.release()
    reader = cv2.VideoCapture(path)
    count = 0
    try:
        while reader.read()[0]:
            count += 1
    finally:
        reader.release()
    if count != len(available):
        raise ValueError("Decoded video count differs from the source camera ledger")
    return {"status": "VERIFIED", "decoded_frames": count, "matched_camera_frames": len(available),
            "eligible_unique_frames": len(panels), "video": path}


def comparison(args, cohorts, out):
    history = args.training / "evaluation_verified/prospective_labels/labels.npz"
    with np.load(history, allow_pickle=False) as a:
        n = int(a["target_visibility_mask"].sum(axis=(1, 2)).argmax())
        old = a["ultrasound"][n]
    fig, axes = plt.subplots(1, 4, figsize=(11, 4), layout="constrained")
    bmode(axes[0], old)
    axes[0].set_title("s0010 · historic supported", fontsize=9)
    for ax, (case, rows) in zip(axes[1:], cohorts.items(), strict=True):
        if not rows:
            ax.set_axis_off()
            ax.set_title(f"{case} · no capture")
            continue
        row = max(rows, key=lambda r: (r["visibility"] in POSITIVE, r["image_supported_core_columns"], r["confidence"]))
        image, _, _, _ = get_frame(row)
        bmode(ax, image)
        ax.set_title(f"{case} · {row['visibility'].removeprefix('TARGET_').replace('_', ' ').lower()}", fontsize=9)
    fig.suptitle("Recorded B-mode, common 10 mm scale")
    fig.savefig(out / "four-anatomies.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "packages", "training"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    results = args.results or args.study
    out = results / "figures"
    out.mkdir(exist_ok=True)
    cohorts, details = {}, {}
    for case in CASES:
        root = args.study / case
        if not (root / "survey.json").exists():
            cohorts[case] = []
            continue
        profiles = read_json(root / "survey.json")
        with np.load(root / "reference.npz", allow_pickle=False) as data:
            core, envelope = data["annotation_core"], data["annotation_uncertainty_region"]
        rows = [r for r in read_json(results / case / "scored_frames.json") if not r["duplicate_image_hash"]
                ] if (results / case / "scored_frames.json").exists() else []
        cohorts[case] = rows
        anatomy(case, args.packages / case, core, envelope, profiles, rows, out)
        motion(case, rows, root, out)
        figures_for_examples(case, rows, out)
        details[case] = {"nominal_depth": fov_depth(core, profiles), "video": video(case, rows, out)}
    comparison(args, cohorts, out)
    write_json(results / "visual_verification.json", details)


if __name__ == "__main__":
    main()
