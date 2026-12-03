from pathlib import Path
import argparse
import json
import os
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ["SONOGYM_PACKAGES"])
CASES = ("s0629", "s1371")
AXIS = {"sagittal": (0, 1, 2), "coronal": (1, 0, 2), "axial": (2, 0, 1)}
LABELS = {
    "sagittal": ("j → anterior", "k → superior"),
    "coronal": ("i → patient right", "k → superior"),
    "axial": ("i → patient right", "j → anterior"),
}


def load_case(case):
    manifest = SOURCE / case / "annotation" / "manifest.json"
    data = json.loads(manifest.read_text())
    ct_image = nib.load(data["native_ct"])
    ct = np.asanyarray(ct_image.dataobj)
    assert nib.aff2axcodes(ct_image.affine) == ("R", "A", "S")
    assert np.allclose(ct_image.affine[:3, :3], np.eye(3) * 1.5)
    masks = []
    for level in ("L4", "L5"):
        image = nib.load(data["native_masks"][level])
        assert image.shape == ct.shape
        assert np.allclose(image.affine, ct_image.affine)
        masks.append(np.asanyarray(image.dataobj).astype(bool))
    return ct_image, ct, masks


def largest_component(mask):
    ijk = np.array(np.where(mask))
    lower, upper = ijk.min(axis=1), ijk.max(axis=1)
    bounds = tuple(slice(lo, hi + 1) for lo, hi in zip(lower, upper))
    labels, _ = ndimage.label(mask[bounds])
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    main = np.array(np.where(labels == sizes.argmax())).T + lower
    return main, sorted(sizes[sizes > 0], reverse=True)


def draw(case, plane, indices, limits, ct, masks, name, patch=None):
    axis, horizontal, vertical = AXIS[plane]
    x, y = limits
    columns = min(5, len(indices))
    rows = (len(indices) + columns - 1) // columns
    fig, axs = plt.subplots(
        rows, columns, figsize=(3.65 * columns, 3.5 * rows + 0.45), squeeze=False
    )
    fig.suptitle(
        f"{case}  |  {plane}  |  zero-based native indices, 1.5 mm isotropic  |  "
        "L4 violet · L5 cyan" + (" · core yellow · uncertainty magenta" if patch else "")
        + f"\n{LABELS[plane][0]} · {LABELS[plane][1]}",
        fontsize=14,
    )
    for ax, index in zip(axs.flat, indices):
        slc = [None] * 3
        slc[axis] = index
        slc[horizontal] = slice(x[0], x[1] + 1)
        slc[vertical] = slice(y[0], y[1] + 1)
        slc = tuple(slc)
        ax.imshow(
            ct[slc].T, vmax=850, vmin=-160, cmap="gray", origin="lower",
            interpolation="nearest", extent=(x[0] - .5, x[1] + .5, y[0] - .5, y[1] + .5)
        )
        for mask, color in zip(masks, ("#e1a2fa", "#7eeaef")):
            ax.contour(
                np.arange(x[0], x[1] + 1), np.arange(y[0], y[1] + 1), mask[slc].T,
                levels=(0.5,), linewidths=0.55, colors=(color,), alpha=.85,
            )
        if patch:
            for points, color, size in zip(patch, ("#ffee3a", "#ff5cb8"), (9, 7)):
                on_slice = points[np.abs(points[:, axis] - index) <= .5]
                ax.scatter(on_slice[:, horizontal], on_slice[:, vertical], s=size,
                           c=color, alpha=.8, edgecolors="none")
        ax.set_title(f"{'ijk'[axis]} = {index}", fontsize=10)
        ax.set_xlim(*x)
        ax.set_ylim(*y)
        ax.tick_params(labelsize=7, length=2, pad=1)
        step = 4 if max(x[1]-x[0], y[1]-y[0]) <= 30 else 10
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.grid(alpha=.17, linewidth=.5)
    for ax in list(axs.flat)[len(indices):]:
        ax.axis("off")
    fig.tight_layout(pad=1.1, h_pad=1.4, rect=(0, 0, 1, .94))
    fig.subplots_adjust(hspace=.24)
    fig.savefig(ROOT / case / f"{name}_{plane}.png", dpi=105)
    plt.close(fig)


def overview(case):
    _, ct, masks = load_case(case)
    l5, counts = largest_component(masks[1])
    low = l5.min(axis=0)
    high = l5.max(axis=0)
    body_center = np.median(l5[l5[:, 1] > np.median(l5[:, 1]), 0]).astype(int)
    print(case, low.tolist(), high.tolist(), body_center, [int(x) for x in counts[:10]], flush=True)
    draw(
        case, "sagittal", [body_center - 2, body_center, body_center + 3, body_center + 7,
                           body_center + 10, body_center + 13, body_center + 16,
                           body_center + 19, body_center + 22, body_center + 25],
        ((low[1] - 10, high[1] + 9), (low[2] - 18, high[2] + 26)),
        ct, masks, "context",
    )
    draw(
        case, "axial", list(range(high[2] - 20, high[2] + 4, 2)),
        ((body_center - 18, high[0] + 7), (low[1] - 4, high[1] + 1)),
        ct, masks, "context",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="*", choices=CASES)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--proposal", action="store_true")
    args = parser.parse_args()
    for case in args.case:
        (ROOT / case).mkdir(exist_ok=True)
        if args.detail:
            _, ct, masks = load_case(case)
            data = json.loads((ROOT / case / "views.json").read_text())
            patch = None
            if args.proposal:
                with np.load(ROOT / case / "annotation.npz") as npz:
                    patch = (npz["annotation_core_ijk"], npz["annotation_uncertainty_region_ijk"])
            for plane, params in data.items():
                draw(case, plane, params["indices"], params["limits"], ct, masks,
                     "proposal" if patch else "detail", patch)
        else:
            overview(case)


if __name__ == "__main__":
    main()
