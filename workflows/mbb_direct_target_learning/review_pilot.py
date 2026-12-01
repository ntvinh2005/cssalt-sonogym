"""Plot the archived B-mode, geometry and echo evidence used in the frozen pilot."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from workflows.mbb_direct_sonographic.prepare import read_json, verify


COLORS = {
    "TP": "#55c3ff", "SAP": "#e391ff", "Other bone": "#bbc1c9", "Core footprint": "#ffc743",
    "Uncertainty": "#efad70", "Echo-supported core": "#49eda4", "Proximal bone": "#ff6b78",
}


def points(axis, pixel_mask, name, marker="o", size=8, alpha=.9, hollow=False):
    row, col = np.nonzero(pixel_mask)
    color = COLORS[name]
    if hollow:
        axis.scatter(col, row, facecolors="none", edgecolors=color, marker=marker, s=size, alpha=alpha, linewidths=.65)
    else:
        axis.scatter(col, row, c=color, marker=marker, s=size, alpha=alpha, linewidths=.9)


def draw_bmode(axis, image, bounds, scale_px):
    low, high = np.percentile(image, [5, 99.5])
    axis.imshow(image, vmin=low, vmax=high, cmap="gray", interpolation="nearest", origin="upper")
    left, right, top, bottom = bounds
    axis.set(xlim=(left, right), ylim=(bottom, top))
    axis.set_xticks([])
    axis.set_yticks([])
    y = bottom - 4
    axis.plot([left + 3, left + 3 + scale_px], [y, y], color="white", lw=1.5)
    axis.text(left + 3, y - 2, "5 mm", color="white", fontsize=7, weight="bold")


def make_page(indices, frames, arrays, destination, title, pixel_mm):
    fig, axes = plt.subplots(len(indices), 3, figsize=(10.8, 2.85 * len(indices) + 1.1),
                             layout="constrained", squeeze=False)
    for i, (index, axes_row) in enumerate(zip(indices, axes)):
        image = arrays["ultrasound"][index]
        geometry = arrays["target_geometry_mask"][index]
        uncertainty = arrays["target_uncertainty_mask"][index]
        raw, context, detail = axes_row
        height, width = image.shape
        all_pixels = (-.5, width - .5, -.5, height - .5)
        roi = geometry | arrays["proximal_occluder_mask"][index] | arrays["target_visibility_mask"][index]
        if not roi.any():
            roi = np.isin(arrays["anatomical_labels"][index], [1, 2])
        rr, cc = np.nonzero(roi)
        if len(rr):
            margin = round(6. / pixel_mm)
            bounds = (max(-.5, cc.min() - margin), min(width - .5, cc.max() + margin),
                      max(-.5, rr.min() - margin), min(height - .5, rr.max() + margin))
        else:
            bounds = all_pixels
        for axis, limit in zip(axes_row, (all_pixels, all_pixels, bounds)):
            draw_bmode(axis, image, limit, round(5. / pixel_mm))
        label = arrays["anatomical_labels"][index]
        for number, name in enumerate(("TP", "SAP", "Other bone"), start=1):
            points(context, label == number, name, marker=".", size=10 if number < 3 else 4)
        points(context, uncertainty & ~geometry, "Uncertainty", marker=".", size=4, alpha=.55)
        points(context, geometry, "Core footprint", marker="s", size=6, alpha=.75)
        points(detail, geometry, "Core footprint", marker="s", size=20, alpha=.85, hollow=True)
        points(detail, arrays["proximal_occluder_mask"][index], "Proximal bone", marker="x", size=25)
        points(detail, arrays["target_visibility_mask"][index], "Echo-supported core", marker="+", size=42)
        record = frames[index]
        observed, total = (record[key] for key in ("image_supported_core_columns", "geometric_core_columns"))
        raw.set_title(f"{record['session']} · frame {record['frame_sequence']:03d}\n{record['phase']} · original B-mode",
                      fontsize=9, loc="left")
        context.set_title(record["visibility"].replace("_", " ").title(), fontsize=9)
        detail.set_title(f"{observed}/{total} core columns with matching echoes", fontsize=9)
        if i == 0:
            context.set_xlabel("Offline semantic and anatomical projections")
            detail.set_xlabel("Same-ray evidence")
    handles = [Line2D([0], [0], color=value, marker="o", linestyle="none", label=key) for key, value in COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle(title, fontsize=13, weight="bold")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def review(pilot, destination):
    manifest = read_json(pilot / "manifest.json")
    frame_data = manifest["frames"]
    verify(pilot / "labels.npz", manifest["labels_sha256"])
    destination.mkdir(parents=True, exist_ok=False)
    with np.load(pilot / "labels.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in (
            "ultrasound", "anatomical_labels", "target_geometry_mask", "target_visibility_mask",
            "target_uncertainty_mask", "proximal_occluder_mask",
        )}
    in_plane = [i for i, r in enumerate(frame_data) if r["geometric_core_columns"]]
    remaining = [i for i in range(len(frame_data)) if i not in in_plane]
    categories = (
        lambda r: min(r["tp_interface_pixels"], r["sap_interface_pixels"]),
        lambda r: r["tp_interface_pixels"] if not r["sap_interface_pixels"] else -1,
        lambda r: r["sap_interface_pixels"] if not r["tp_interface_pixels"] else -1,
        lambda r: r["other_bone_interface_pixels"] if r["tp_interface_pixels"] + r["sap_interface_pixels"] == 0 else -1,
    )
    difficult = []
    for rank in categories:
        if remaining:
            selected = max(remaining, key=lambda i: rank(frame_data[i]))
            if rank(frame_data[selected]) > 0:
                difficult.append(selected)
                remaining.remove(selected)
    for first in range(0, len(in_plane), 4):
        make_page(in_plane[first:first + 4], frame_data, arrays, destination / f"intersections_{first // 4 + 1:02d}.png",
                  "Pilot frames intersecting the provisional L5 cortical patch", manifest["pixel_spacing_mm"])
    if difficult:
        make_page(difficult, frame_data, arrays, destination / "difficult_out_of_plane.png",
                  "Nearby visible anatomy in out-of-plane frames", manifest["pixel_spacing_mm"])
    for i in in_plane + difficult:
        r = frame_data[i]
        image = arrays["ultrasound"][i]
        plt.imsave(destination / f"Bmode_{r['session']}_{r['frame_sequence']:03d}.png",
                   image, cmap="gray", vmin=np.percentile(image, 5), vmax=np.percentile(image, 99.5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    review(**vars(parser.parse_args()))
