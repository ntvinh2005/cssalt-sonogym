"""Show independently sealed anatomy alongside the old diagnostic midpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np

from workflows.mbb_direct_sonographic.prepare import read_json, verify
from workflows.mbb_observed_surface.audit import exposed_faces
from two_stage_navigation.sonoanatomy_labels import right_level_masks
from .annotation_gate import sealed_annotation

COLORS = {"TP": "#14b789", "SAP": "#639af4", "a": "#ee8b35", "b": "#9167d9", "old": "#c12745",
          "consensus": "#ece45a"}
AXES = ("Right (mm)", "Anterior (mm)", "Superior (mm)")


def scatter_cloud(ax, points, color, size, alpha=1., marker="o"):
    if len(points):
        ax.scatter(*points.T, c=color, s=size, alpha=alpha, marker=marker, depthshade=False, linewidths=.25)


def anatomy_figure(a_dir, b_dir, agreement, config_path, ct, segmentation, predictions, old_proxy, output, reference=None):
    config = read_json(config_path)
    verify(ct, config["ct_sha256"])
    verify(segmentation, config["label_map_sha256"])
    saved = read_json(agreement / "annotation_agreement.json")
    verify(config_path, saved["config_sha256"])
    ann = [sealed_annotation(d, config) for d in (a_dir, b_dir)]
    if [item[3] for item in ann] != [r["seal_sha256"] for r in saved["sources"]]:
        raise ValueError("annotator files changed after agreement audit")
    ct_img, bone_img, semantic_img = (nib.load(path) for path in (ct, segmentation, predictions))
    if any(img.shape != bone_img.shape or not np.allclose(img.affine, bone_img.affine)
           for img in (ct_img, semantic_img)):
        raise ValueError("CT and mask overlays require the exact original common grid")
    gray = np.asarray(ct_img.dataobj)
    volume = np.asarray(bone_img.dataobj)
    labeled = np.asarray(semantic_img.dataobj)
    affine = bone_img.affine
    l5 = volume == config["bone_label"]
    masks = right_level_masks(labeled, volume, affine, "L5")
    centers, _ = exposed_faces(l5)
    xyz = nib.affines.apply_affine(affine, centers)
    world = {name: nib.affines.apply_affine(affine, np.argwhere(masks[name.lower()])) for name in ("TP", "SAP")}
    with np.load(old_proxy, allow_pickle=False) as artifact:
        midpoint = np.asarray(artifact["points_ras_mm"], dtype=float)
    patches = [(name, item[1], item[2]) for name, item in zip(("a", "b"), ann)]
    consensus = agreement / "candidate_consensus.npz" if reference is None else reference / "reference.npz"
    if reference is not None:
        metadata = read_json(reference / "reference.json")
        verify(consensus, metadata["reference_sha256"])
        verify(agreement / "annotation_agreement.json", metadata["annotation_agreement_sha256"])
    if consensus.exists():
        with np.load(consensus, allow_pickle=False) as volume_data:
            patches.append(("consensus", volume_data["annotation_core"], volume_data["annotation_uncertainty_region"]))
    candidate_locations = [patch for _, core, uncertainty in patches for patch in (core, uncertainty) if len(patch)]
    center_mm = np.median(np.concatenate(candidate_locations) if candidate_locations else midpoint, axis=0)
    size_mm = np.ptp(xyz, axis=0)
    fig = plt.figure(figsize=(13.6, 10), layout="constrained")
    for i, (view, elevation, azimuth) in enumerate((("Posterior", 1, -90), ("Superior", 89, -90),
                                                 ("Right lateral", 1, 0)), 1):
        ax = fig.add_subplot(2, 3, i, projection="3d")
        scatter_cloud(ax, xyz[::2], "#aaaaaa", 1.5, .12)
        for name, points in world.items():
            scatter_cloud(ax, points, COLORS[name], 2.1, .35)
        for name, core, region in patches:
            scatter_cloud(ax, region, COLORS[name], 6, .15 if name == "consensus" else .35, "x")
            scatter_cloud(ax, core, COLORS[name], 9 if name == "consensus" else 16, .90)
        scatter_cloud(ax, midpoint, COLORS["old"], 17, .9, "D")
        ax.set(xlabel="R", ylabel="A", zlabel="S", title=view)
        ax.set_box_aspect(tuple(size_mm))
        ax.view_init(elevation, azimuth)
        ax.tick_params(labelsize=6)
    diag = np.diag(affine)[:3]
    dims = np.asarray(bone_img.shape)
    corners = nib.affines.apply_affine(affine, np.array([[0, 0, 0], dims - 1]))
    indices = np.round(nib.affines.apply_affine(np.linalg.inv(affine), center_mm)).astype(int)
    for i, (normal, name) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal")), 4):
        ax = fig.add_subplot(2, 3, i)
        a, b = [axis for axis in range(3) if axis != normal]
        exposure = gray.take(indices[normal], axis=normal).T
        x0, x1 = corners[:, a]
        y0, y1 = corners[:, b]
        extent = (x0 - abs(diag[a]) / 2, x1 + abs(diag[a]) / 2, y0 - abs(diag[b]) / 2, y1 + abs(diag[b]) / 2)
        ax.imshow(exposure, cmap="gray", origin="lower", extent=extent, vmin=-250, vmax=1000,
                  interpolation="nearest")
        for category in ("tp", "sap"):
            level = masks[category].take(indices[normal], axis=normal).T
            if level.any():
                ax.contour(level, origin="lower", extent=extent, levels=[.5],
                           colors=[COLORS[category.upper()]], linewidths=.9)
        thin = np.array([indices[normal] * diag[normal] + affine[normal, 3]])
        for color, marker, points in [(COLORS[h], "x", uncertainty) for h, _, uncertainty in patches] + [
            (COLORS[h], "o", core) for h, core, _ in patches
        ] + [(COLORS["old"], "D", midpoint)]:
            section = np.abs(points[:, normal] - thin) <= abs(diag[normal]) / 2
            ax.scatter(points[section, a], points[section, b], c=color, s=14 if marker == "o" else 9, marker=marker)
        ax.set(xlim=(center_mm[a] - 20, center_mm[a] + 20), ylim=(center_mm[b] - 18, center_mm[b] + 18),
               xlabel=AXES[a], ylabel=AXES[b], title=f"{name} · {thin[0]:.1f} mm")
        x, y = center_mm[a] - 18, center_mm[b] - 16
        ax.plot([x, x + 10], [y, y], color="white", lw=2)
        ax.text(x, y + .8, "10 mm", color="white", fontsize=7)
    keys = [("TP", "Existing TP proposal"), ("SAP", "Existing SAP proposal"),
            ("a", "Agent A"), ("b", "Agent B"), ("old", "Historical diagnostic midpoint")]
    if consensus.exists():
        keys.append(("consensus", "Frozen shared cortical patch" if reference else "One-voxel overlap for audit"))
    handles = [Line2D([0], [0], label=label, marker="o", linestyle="none", color=COLORS[k]) for k, label in keys]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(keys), fontsize=8)
    title = "Independent L5 bony annotations · dots mark core, crosses mark uncertainty"
    caption = "Provisional simulator bone reference" if reference else "Distance-tolerant agreement audit"
    fig.suptitle(title + "\n" + caption, fontsize=13, weight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("a-dir", "b-dir", "agreement", "config-path", "ct", "segmentation", "predictions", "old-proxy", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    anatomy_figure(**vars(cli.parse_args()))
