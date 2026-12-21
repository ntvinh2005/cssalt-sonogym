"""Show V34 and C1 level assignments and their fixed-bin changes separately."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from archives import arrays, score, sealed, verified_arrays


def visualize(shared, reference_dir, output, case):
    source = sealed(shared / "sonogym-v34" / "repair" / "actor_seal.json")
    data, _ = verified_arrays(Path(source["maps"][case]).with_suffix(".npz"))
    reference, _ = verified_arrays(reference_dir / f"{case}.npz", "reference_sha256")
    prediction = arrays(output / "actor" / f"{case}.npz")
    np.testing.assert_array_equal(prediction["vertex"], data["vertex"])
    index = reference["E0_fixed_index"]
    baseline = prediction["V34"]
    proposed = prediction["longitudinal_incumbent_fallback"]
    _, _, old_correct = score(data, baseline, index, reference)
    _, _, new_correct = score(data, proposed, index, reference)
    geometry = data["xyz_mm"]
    cloud = data["part"] < 3
    domain = reference["part"] < 3
    center = np.median(geometry[cloud, 1])

    cmap = ListedColormap(["#959ba5", "#57346b", "#275f9f", "#19837d", "#eb9a41", "#af3a41"])
    fig, panels = plt.subplots(1, 3, figsize=(13, 5.4), sharex=True, sharey=True, layout="constrained")
    labels = [baseline, proposed]
    notes = ["V34 measured points", "C1 measured points with fallback"]
    for panel, level, note in zip(panels[:2], labels, notes, strict=True):
        artist = panel.scatter(geometry[cloud, 1] - center, -geometry[cloud, 0], c=level[cloud], s=4,
                               cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 6.0, 1), len(cmap.colors)),
                               linewidths=0, alpha=.8)
        panel.set_title(note)
    fixed = reference["xyz"]
    categories = (
        ("Preserved", old_correct & new_correct, "#64850c"),
        ("Recovered", ~old_correct & new_correct, "#087e9a"),
        ("Damaged", old_correct & ~new_correct, "#ba2636"),
        ("Both incorrect", ~old_correct & ~new_correct, "#bdc3ca"),
    )
    for label, selection, color in reversed(categories):
        mask = domain & selection
        panels[2].scatter(fixed[mask, 1] - center, -fixed[mask, 0], s=8, linewidths=0, c=color,
                          label=f"{label} ({mask.sum()})", alpha=.84)
    panels[2].set_title("Fixed lumbar reference bins")
    panels[2].legend(loc="upper left", markerscale=1.6, fontsize=8)
    panels[0].set_ylabel("Cranial coordinate (mm)")
    for panel in panels:
        panel.set_xlabel("Lateral position about measured center (mm)")
        panel.set_aspect("equal")
    fig.suptitle(f"{case.upper()} anatomical numbering failure", fontsize=15, fontweight="semibold")
    colorbar = fig.colorbar(artist, ax=panels[:2], orientation="horizontal", ticks=range(6),
                            shrink=.8, aspect=32, pad=.08)
    colorbar.set_ticklabels(["Unresolved", "L1", "L2", "L3", "L4", "L5"])
    fig.savefig(output / f"{case}_measured_and_fixed_bins.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case", required=True)
    args = parser.parse_args()
    visualize(args.shared, args.reference, args.output, args.case)
