import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import trimesh
from matplotlib.collections import PolyCollection
from scipy.ndimage import find_objects

ROOT = Path(os.environ["SONOGYM_PACKAGES"])
CASES = ("s0629", "s1371")
OUTPUT = Path(__file__).resolve().parent


def read_data(case):
    manifest_path = ROOT / case / "annotation" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    ct = nib.load(manifest["native_ct"])
    masks = [nib.load(manifest["native_masks"][label]) for label in ("L4", "L5")]
    assert nib.aff2axcodes(ct.affine) == ("R", "A", "S")
    for mask in masks:
        assert mask.shape == ct.shape and np.allclose(mask.affine, ct.affine)
    assert np.allclose(ct.header.get_zooms()[:3], 1.5)
    arrays = [np.asarray(mask.dataobj) != 0 for mask in masks]
    bounds = [find_objects(array.astype(np.uint8))[0] for array in arrays]
    return ct, arrays, bounds, manifest_path


def load_mesh(case, level):
    return trimesh.load_mesh(ROOT / case / f"vertebrae_{level}.stl", process=False)


def montage(case, ctdata, masks, slice_indices, coords, output, overlay=False, points=None):
    axis, x_axis, y_axis, x_min, x_max, y_min, y_max = coords
    columns = 4 if len(slice_indices) > 10 else 3
    rows = int(np.ceil(len(slice_indices) / columns))
    fig, axs = plt.subplots(rows, columns, figsize=(columns * 4.05, rows * 3.65), squeeze=False)
    x_rev = x_axis == 0
    fig.suptitle(f"{case}  •  {('Sagittal i', 'Coronal j', 'Axial k')[axis]}  •  0-based native indices")
    plt.subplots_adjust(left=.065, right=.98, bottom=.065, top=.934, hspace=.35, wspace=.25)
    for ax, index in zip(axs.flat, slice_indices):
        loc = [slice(None)] * 3
        loc[axis] = index
        loc[x_axis] = slice(x_min, x_max + 1)
        loc[y_axis] = slice(y_min, y_max + 1)
        loc = tuple(loc)
        ax.imshow(ctdata[loc].T, extent=(x_min-.5, x_max+.5, y_min-.5, y_max+.5), origin="lower",
                  vmin=-150, vmax=700, cmap="gray", interpolation="nearest", aspect="equal")
        if overlay:
            for mask, color in zip(masks, ("#ff9e38", "#72ffc9")):
                if mask[loc].any():
                    ax.contour(np.arange(x_min, x_max + 1), np.arange(y_min, y_max + 1), mask[loc].T,
                               levels=[.5], colors=[color], linewidths=.68, alpha=.9)
        if points:
            for xyz, color in points:
                near = np.abs(xyz[:, axis] - index) <= .5
                selected = xyz[near]
                ax.scatter(selected[:, x_axis], selected[:, y_axis], s=7, facecolors="none", linewidths=.6,
                           edgecolors=color)
        ax.set_xlim(x_max+.5, x_min-.5) if x_rev else ax.set_xlim(x_min-.5, x_max+.5)
        ax.set_ylim(y_min-.5, y_max+.5)
        interval = 5 if x_max-x_min > 38 else 3
        ax.set_xticks(np.arange(x_min + (-x_min % interval), x_max+1, interval))
        ax.set_yticks(np.arange(y_min + (-y_min % interval), y_max+1, interval))
        ax.tick_params(labelsize=8)
        ax.set_title(f"{'ijk'[axis]} = {index}", fontsize=10)
        ax.set_xlabel(("i ← R", "j → A", "k → S")[x_axis], fontsize=8, labelpad=0)
        ax.set_ylabel(("i → R", "j → A", "k → S")[y_axis], fontsize=8,labelpad=0)
    for ax in list(axs.flat)[len(slice_indices):]:
        ax.set_axis_off()
    fig.savefig(output, dpi=132)
    plt.close(fig)


def meshes(case, ct, output, points=None):
    fig, axs = plt.subplots(2, 3, figsize=(13.2, 8.4), layout="constrained")
    axes = [
        ("posterior", (0, -1, 0), (0, 0, 1), (1, 0, 0)),
        ("posterior-superior", (0, -.7, .7), (0, .7, .7), (1, 0, 0)),
        ("superior", (0, 0, 1), (0, 1, 0), (1, 0, 0)),
        ("right posterior oblique", (.65, -.65, .4), (-.15, .15, .95), (.7, .7, 0)),
        ("right", (1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ("right anterior oblique", (.65, .65, .4), (-.15, -.15, .95), (-.7, .7, 0)),
    ]
    mesh = load_mesh(case, "L5")
    if points:
        mesh.merge_vertices()
        components = mesh.split(only_watertight=False)
        mesh = max(components, key=lambda component: len(component.faces))
    mesh.apply_transform(ct.affine)
    whole = mesh.triangles
    for ax, (name, normal, up, right) in zip(axs.flat, axes):
        normal = np.asarray(normal) / np.linalg.norm(normal)
        up = np.asarray(up) / np.linalg.norm(up)
        right = np.asarray(right) / np.linalg.norm(right)
        view = np.asarray([right, up]).T
        center = whole.reshape(-1, 3).mean(axis=0)
        tris = whole - center
        layers = (tris @ normal).mean(axis=1)
        order = np.argsort(layers)
        projected = tris @ view
        lighting = np.clip(np.abs(mesh.face_normals @ normal), 0, 1)
        color = (.24 + .66 * lighting)[:, None] * np.array([1., .93, .81])
        poly = PolyCollection(projected[order], facecolors=color[order], edgecolors="face",
                              linewidths=.16, rasterized=True)
        ax.add_collection(poly)
        if points:
            for xyz, color in points:
                ras = nib.affines.apply_affine(ct.affine, xyz)
                coord = (ras - center) @ view
                ax.scatter(*coord.T, s=5, c=color, linewidths=0, zorder=5)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_title(name)
        ax.set_axis_off()
    label = "principal L5 mesh component, projected points" if points else "whole L5 mask-derived mesh"
    fig.suptitle(f"{case} • {label} • patient right shown on the right in frontal views")
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main():
    mode, case, *args = sys.argv[1:]
    assert case in CASES
    case_dir = OUTPUT / case
    case_dir.mkdir(exist_ok=True)
    ct, masks, bounds, mp = read_data(case)
    print(case, ct.shape, ct.affine.tolist(), [(tuple((s.start, s.stop) for s in b)) for b in bounds])
    if mode == "info":
        for level in ("L4", "L5"):
            mesh = load_mesh(case, level)
            print(level, len(mesh.faces), mesh.bounds)
        return
    if mode == "mesh":
        meshes(case, ct, case_dir / "l5_mesh.png")
        return
    ctdata = np.asarray(ct.dataobj)
    if mode == "coronal":
        b = bounds[1]
        x_min = int((b[0].start+b[0].stop)/2)-6
        x_max = b[0].stop+3
        y_min = b[2].start+4
        y_max = max(b[2].stop, bounds[0][2].start+11)+2
        start = b[1].start+3
        for part, indices in enumerate((range(start+6, start+18), range(start+18,start+30))):
            coords = (1, 0, 2, x_min, x_max, y_min, y_max)
            name = case_dir / f"coronal{part+1}.png"
            montage(case, ctdata, masks, indices, coords, name, overlay=True)
        return
    axis, first, last, x_min, x_max, y_min, y_max = map(int, args)
    (x_axis, y_axis) = [a for a in range(3) if a != axis]
    coords = (axis, x_axis, y_axis, x_min, x_max, y_min, y_max)
    for overlay in (True,):
        suffix = "_mask" if overlay else ""
        name = case_dir / f"{'sagittal coronal axial'.split()[axis]}_{first}_{last}{suffix}.png"
        montage(case, ctdata, masks, range(first, last+1), coords, name, overlay)


if __name__ == "__main__":
    main()
